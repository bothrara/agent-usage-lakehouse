"""Simulate raw product events from an AI writing assistant, with the faults real client logs have.

The simulator knows what truly happened, so it also writes the correct answer for every metric. That is what lets
`evaluate.py` say how wrong a pipeline is instead of only checking that it runs.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DAY = 86_400_000
T0 = int(pd.Timestamp("2026-09-07", tz="UTC").timestamp() * 1000)  # a Monday
CAPS = np.array(["grammar", "rewrite", "tone", "reply_draft", "summarize"])
SURFACES = np.array(["browser", "docs", "mail", "desktop"])
AGENTS = np.array(["researcher", "scheduler", "ticket_filer", "custom"])
PRICE_IN, PRICE_OUT = 1.0e-6, 5.0e-6  # dollars per token, used by the simulator and the pipeline
KEEP_MS = 60_000                      # an accepted suggestion that is undone within a minute was not kept


def _ids(prefix: str, n: int) -> np.ndarray:
    return np.char.add(prefix, np.char.zfill(np.arange(n).astype(str), 8))


def clean_events(users: int, days: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """What really happened: events with true times and true people."""
    accounts = max(users // 25, 2)
    u = pd.DataFrame({"user": np.arange(users)})
    u["account"] = np.minimum(rng.zipf(1.6, users) - 1, accounts - 1)
    u["internal"] = u.account == accounts - 1
    u["start"] = rng.integers(0, days - 3, users)
    u["accept_p"] = rng.beta(3, 4, users)
    base, decay = rng.beta(2, 4, users), rng.exponential(25, users) + 4
    u["devices"] = 1 + (rng.random(users) < 0.3)

    d = np.arange(days)[None, :]
    age = d - u.start.values[:, None]
    weekday = np.where(np.arange(days) % 7 < 5, 1.0, 0.45)[None, :]
    active = (age == 0) | ((age > 0) & (rng.random((users, days)) < base[:, None] * np.exp(-age / decay[:, None]) * weekday + 0.03))
    ui, di = np.nonzero(active & (age >= 0))
    k = 1 + rng.poisson(0.7, len(ui))
    s = pd.DataFrame({"user": np.repeat(ui, k), "day": np.repeat(di, k)})
    s["session"] = np.arange(len(s))
    s["t"] = T0 + s.day * DAY + rng.integers(7 * 3600, 24 * 3600, len(s)) * 1000
    second = (u.devices.values[s.user] == 2) & (s.day.values > u.start.values[s.user]) & (rng.random(len(s)) < 0.4)
    s["device"] = s.user * 2 + second
    s["surface"] = SURFACES[rng.integers(0, 4, len(s))]

    # sign-in: most people sign in at once, some later, some with a single device never
    dev = s.sort_values("t").groupby("device").agg(user=("user", "first"), sessions=("t", list)).reset_index()
    r = rng.random(len(dev))
    late = np.array([ts[min(int(q * 9), len(ts) - 1)] for ts, q in zip(dev.sessions, rng.random(len(dev)))])
    first = np.array([ts[0] for ts in dev.sessions])
    never = (r > 0.92) & (u.devices.values[dev.user] == 1)
    dev["sign_in"] = np.where(never, -1, np.where(r < 0.7, first + 2_000, late + 2_000))
    dev["skew"] = np.where(rng.random(len(dev)) < 0.05, rng.integers(-30, 30, len(dev)) * 3_600_000, 0)

    def rows(name, base_df, t, **props):
        return pd.DataFrame({"event_name": name, "device": base_df.device.values, "user": base_df.user.values,
                             "surface": base_df.surface.values, "true_ts": np.asarray(t), **props})

    out = [rows("app_open", s, s.t)]
    n = rng.geometric(1 / 6, len(s))
    g = s.loc[s.index.repeat(n)]
    pos = np.arange(len(g)) - np.repeat(np.cumsum(n) - n, n)
    shown_t = g.t.values + 5_000 + pos * 45_000 + rng.integers(0, 20_000, len(g))
    sid, cap = _ids("s", len(g)), CAPS[rng.integers(0, 5, len(g))]
    out.append(rows("suggestion_shown", g, shown_t, item_id=sid, label=cap, latency_ms=rng.lognormal(6, .5, len(g)).round()))
    acc = rng.random(len(g)) < u.accept_p.values[g.user]
    acc_t = shown_t[acc] + rng.integers(800, 9_000, acc.sum())
    out.append(rows("suggestion_accepted", g[acc], acc_t, item_id=sid[acc], label=cap[acc]))
    undo = rng.random(acc.sum()) < 0.14
    undo_t = acc_t[undo] + rng.integers(1_000, 90_000, undo.sum())
    out.append(rows("suggestion_undone", g[acc][undo], undo_t, item_id=sid[acc][undo], label=cap[acc][undo]))

    a = s[rng.random(len(s)) < 0.3]
    rid, ag = _ids("r", len(a)), AGENTS[rng.integers(0, 4, len(a))]
    out.append(rows("agent_run_started", a, a.t + 20_000, item_id=rid, label=ag))
    fin = rng.random(len(a)) < 0.97  # the rest crash and never report back
    dur = rng.lognormal(9, .8, fin.sum()).round()
    out.append(rows("agent_run_finished", a[fin], a.t[fin] + 20_000 + dur, item_id=rid[fin], label=ag[fin], latency_ms=dur,
                    status=np.where(rng.random(fin.sum()) < 0.88, "ok", "error"),
                    tokens_in=rng.lognormal(8.5, .7, fin.sum()).astype(int), tokens_out=rng.lognormal(6.5, .7, fin.sum()).astype(int)))
    si = dev[dev.sign_in > 0].assign(surface="browser")
    out.append(rows("sign_in", si, si.sign_in))
    ev = pd.concat(out, ignore_index=True)
    ev["true_ts"] = ev.true_ts.astype("int64")
    ev["event_id"] = _ids("e", len(ev))
    ev["bot"] = False
    return ev, u, dev


def bots(n: int, days: int, rng) -> pd.DataFrame:
    """Scripted clients: hundreds of suggestions a day, one per second."""
    m = 900
    day = np.repeat(rng.integers(0, days, n), m)
    t = T0 + day * DAY + np.tile(np.arange(m) * 1_000, n) + np.repeat(rng.integers(0, 80_000, n) * 1000, m)
    return pd.DataFrame({"event_name": "suggestion_shown", "device": 10**8 + np.repeat(np.arange(n), m), "user": -1,
                         "surface": "browser", "true_ts": t, "item_id": _ids("b", n * m), "label": "grammar",
                         "latency_ms": 300.0, "event_id": _ids("eb", n * m), "bot": True})


def truth(ev: pd.DataFrame, u: pd.DataFrame, dev: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The correct metrics, computed from what really happened."""
    con = duckdb.connect()
    signed = set(dev.device[dev.sign_in > 0])
    e = ev[~ev.bot & ~u.internal.reindex(ev.user, fill_value=False).values].copy()
    is_signed = e.device.isin(signed)
    e["person"] = np.where(is_signed, "u" + e.user.astype(str), "d" + e.device.astype(str))
    e["day"] = (e.true_ts - T0) // DAY
    con.register("e", e)
    out = dict(
        daily=con.sql("""select day, count(distinct person) active_people,
            count(*) filter (event_name='suggestion_shown') shown from e group by 1 order by 1""").df(),
        kept=con.sql(f"""select s.day, count(*) kept from e s join e a on a.item_id=s.item_id and a.event_name='suggestion_accepted'
            left join e x on x.item_id=s.item_id and x.event_name='suggestion_undone' and x.true_ts-a.true_ts <= {KEEP_MS}
            where s.event_name='suggestion_shown' and x.item_id is null group by 1 order by 1""").df(),
        agent=con.sql(f"""select day, sum(tokens_in*{PRICE_IN}+tokens_out*{PRICE_OUT}) cost,
            count(*) filter (status='ok') ok from e where event_name='agent_run_finished' group by 1 order by 1""").df(),
        activation=con.sql(f"""with f as (select person, min(true_ts) t0 from e group by 1),
            k as (select s.person, s.true_ts from e s join e a on a.item_id=s.item_id and a.event_name='suggestion_accepted'
              left join e x on x.item_id=s.item_id and x.event_name='suggestion_undone' and x.true_ts-a.true_ts <= {KEEP_MS}
              where s.event_name='suggestion_shown' and x.item_id is null)
            select f.person, count(k.person) filter (k.true_ts < f.t0 + 7*{DAY}) >= 3 activated from f left join k using(person) group by 1""").df(),
        retention=con.sql(f"""with f as (select person, min(day)//7 w from e group by 1), a as (select distinct person, day//7 w from e)
            select f.w cohort_week, a.w - f.w week_n, count(*) people from f join a using(person) group by 1,2 order by 1,2""").df())
    return out


def dirty(ev: pd.DataFrame, dev: pd.DataFrame, days: int, rng) -> pd.DataFrame:
    """What the servers receive."""
    info = dev.set_index("device")
    skew = info["skew"].reindex(ev.device).fillna(0).astype("int64").values
    sign_in = info.sign_in.reindex(ev.device).fillna(-1).astype("int64").values
    n = len(ev)
    delay = rng.exponential(4_000, n).astype("int64") + 200
    offline = rng.random(n) < 0.03
    delay[offline] = (rng.exponential(1.2, offline.sum()) * DAY).clip(0, 5 * DAY).astype("int64")
    known = (sign_in > 0) & (ev.true_ts.values >= sign_in)
    r = pd.DataFrame({
        "event_id": ev.event_id, "event_name": ev.event_name, "device_id": "d" + ev.device.astype(str),
        "user_id": pd.Series("u" + ev.user.astype(str)).where(known),
        "surface": ev.surface, "client_ts": ev.true_ts + skew, "sent_ts": ev.true_ts + delay - 150 + skew,
        "received_ts": ev.true_ts + delay, "item_id": ev.item_id, "label": ev.label, "latency_ms": ev.latency_ms,
        "status": ev.status, "tokens_in": ev.tokens_in, "tokens_out": ev.tokens_out})
    r["v2"] = r.received_ts.values >= T0 + int(days * 0.6) * DAY  # an app release renames fields and changes units
    dup = r[rng.random(n) < 0.04].copy()                          # client retries
    lag = (rng.exponential(0.3, len(dup)) * DAY).astype("int64") + 1_000
    dup["received_ts"] += lag
    dup["sent_ts"] += lag
    return pd.concat([r, dup], ignore_index=True)


def write(out: Path, users: int, days: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    shutil.rmtree(out, ignore_errors=True)
    (out / "landing").mkdir(parents=True)
    (out / "truth").mkdir()
    ev, u, dev = clean_events(users, days, rng)
    ev = pd.concat([ev, bots(max(users // 400, 2), days, rng)], ignore_index=True)
    for name, t in truth(ev, u, dev).items():
        t.to_parquet(out / "truth" / f"{name}.parquet")
    pd.DataFrame({"user_id": "u" + u.user.astype(str), "account_id": "a" + u.account.astype(str),
                  "is_internal": u.internal}).to_parquet(out / "users.parquet")
    raw = dirty(ev, dev, days, rng)
    con = duckdb.connect()
    con.register("raw", raw)
    v1 = """{event_id:event_id, event_name:event_name, device_id:device_id, user_id:user_id, surface:surface, client_ts:client_ts,
        sent_ts:sent_ts, received_ts:received_ts, props:{suggestion_id: case when event_name like 'sugg%' then item_id end,
        run_id: case when event_name like 'agent%' then item_id end, label:label, latency_ms:latency_ms, status:status,
        tokens_in:tokens_in::bigint, tokens_out:tokens_out::bigint}}"""
    v2 = """{event_id:event_id, event_name:event_name, device_id:device_id, user_id:user_id, surface:surface, client_ts:client_ts,
        sent_ts:sent_ts, received_ts:received_ts, schema_version:2, props:{item:{id:item_id, label:label}, latency_s:latency_ms/1000,
        status:status, usage:{input_tokens:tokens_in::bigint, output_tokens:tokens_out::bigint}}}"""
    con.sql(f"""copy (select case when hash(event_id, received_ts) % 1000 = 0 then left(j, 60) else j end line, d received_date from (
        select case when v2 then to_json({v2}) else to_json({v1}) end::varchar j, event_id, received_ts,
        strftime(make_timestamp(received_ts*1000), '%Y-%m-%d') d from raw)) to '{out}/landing'
        (format csv, header false, quote '', escape '', delimiter '\x01', compression gzip, partition_by (received_date), file_extension 'json.gz')""")
    meta = dict(users=users, days=days, seed=seed, true_events=len(ev), raw_rows=len(raw))
    (out / "meta.json").write_text(json.dumps(meta))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    p.add_argument("--users", type=int, default=30_000)
    p.add_argument("--days", type=int, default=56)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    print(write(Path(a.out), a.users, a.days, a.seed))
