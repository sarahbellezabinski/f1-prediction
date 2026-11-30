"""Step 8: driver swaps - put any driver in any car and simulate.

Because the simulator takes car pace from the team (constructor) and every
driver skill (quali / race pace, tyres, attack, defence, wet, race craft,
crash rate) from the driver, a swap is just an edited entry list:
  swap A B      A and B exchange seats (every race both are entered)
  put A B       A takes B's seat; B sits out (A may be a driver not on the
                current grid, e.g. a reserve or a retired driver with data)
Car / driver uncertainty is drawn once per simulated season (sim.ParamDraws)
and shared by every race and by both line-ups, plus a small per-driver
season-form term (sim.SEASON_FORM_SD); only race-day form is new each race.
(Independent draws per race made season totals far too narrow.)
The swapped and the real line-ups are simulated with the same context,
seed and conditions, BEFORE qualifying (qualifying is simulated too, since a
different driver qualifies the car differently), so the difference is the
effect of the swap alone - not luck, and not the real result.

Context: one fit on all data up to the last completed race ("what we know
now"), so past races use the model's best estimate of each car at that
round. Raw simulator output (no pooling with the grid baseline: the
baseline knows nothing about who drives the car). Rain = 1 for races that
were wet, climatology for upcoming races. Sprints are not simulated (points
are Grand Prix points only).

usage:
  python -m f1model.swap 2026 swap VER NOR                  whole season
  python -m f1model.swap 2026 put ALO RUS --rounds 20-23    selected rounds
  python -m f1model.swap 2026 swap HAM LEC swap VER ANT     several at once
"""
import pickle
import sys

import numpy as np
import pandas as pd

from f1model import backtest as B
from f1model import pace as P
from f1model import sim as SIM
from f1model.db import CACHE_DIR, connect


def full_context(con):
    """Context fitted on everything up to the last completed race (cached)."""
    last = con.execute("""SELECT season, round FROM results WHERE session_type='race'
        ORDER BY season DESC, round DESC LIMIT 1""").fetchone()
    p = CACHE_DIR / f"ctx_full_{last[0]}_{last[1]:02d}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    ctx = SIM.build_context(con, tuple(last))
    p.parent.mkdir(exist_ok=True)
    pickle.dump(ctx, open(p, "wb"))
    return ctx


def apply_swaps(e: pd.DataFrame, ops):
    """ops: list of ('swap'|'put', driver_a, driver_b). Returns edited entries."""
    e = e.copy()
    for op, a, b in ops:
        ia, ib = e.index[e.driver_id == a], e.index[e.driver_id == b]
        if len(ib) == 0:
            continue                                  # B not in this race
        if op == "swap":
            if len(ia) == 0:
                continue
            ta, tb = e.at[ia[0], "constructor_id"], e.at[ib[0], "constructor_id"]
            e.at[ia[0], "constructor_id"], e.at[ib[0], "constructor_id"] = tb, ta
        else:                                         # put: A takes B's seat
            if len(ia):
                e = e.drop(ia)
            e.at[ib[0], "driver_id"] = a
    return e.reset_index(drop=True)


def simulate_rounds(con, ctx, season, rounds, ops, n_sims=10000):
    """Per round, simulate real and swapped line-ups with identical seeds.
    Returns {scenario: {round: (drivers, teams, pos[n_sims, N])}}."""
    wet = P.wet_sessions(con)
    races = pd.read_sql_query("SELECT season, round, circuit_id FROM races", con)
    done = {r for (r,) in con.execute("SELECT DISTINCT round FROM results WHERE season=? AND "
                                      "session_type='race'", (season,))}
    out = {"real": {}, "swap": {}}
    entries = {}
    for r in rounds:
        e = SIM.entries_for(con, season, r)[["driver_id", "constructor_id"]]
        entries[r] = {"real": e, "swap": apply_swaps(e, ops)}
    # car / driver uncertainty drawn once per simulated season and shared by all
    # races and by both line-ups (independent draws per race made seasons too narrow)
    rows_all = pd.concat([ent.assign(season=season, round=r) for r, d in entries.items()
                          for ent in d.values()], ignore_index=True)
    draws = (SIM.ParamDraws(ctx.fr, rows_all, n_sims, seed=season),
             SIM.ParamDraws(ctx.fq, rows_all, n_sims, seed=season + 1))
    for r in rounds:
        rain = (1.0 if (season, r, "R") in wet else 0.0) if r in done else \
            B.wet_rate(con, races, season, r)
        for name, ent in entries[r].items():
            rs = SIM.race_setup(con, ctx, season, r, ent, grid=None, rain_prob=rain)
            pos = SIM.simulate(ctx, rs, n_sims=n_sims, seed=season * 100 + r, return_raw=True,
                               draws=draws)[0]
            out[name][r] = (list(ent.driver_id), list(ent.constructor_id), pos)
    return out


def season_table(sims, focus):
    """Per driver (and scenario): expected points, wins, podiums, average
    finish, season-points percentiles, P(most points among simulated races)."""
    rows = []
    for scen, per_round in sims.items():
        drivers = sorted({d for ds, _, _ in per_round.values() for d in ds})
        n = next(iter(per_round.values()))[2].shape[0]
        pts = pd.DataFrame(0.0, index=range(n), columns=drivers)
        wins = pd.Series(0.0, index=drivers); pods = wins.copy(); fin = wins.copy(); starts = wins.copy()
        team = {}
        for r, (ds, ts, pos) in per_round.items():
            P_ = SIM.POINTS[pos - 1]
            for i, d in enumerate(ds):
                pts[d] += P_[:, i]
                wins[d] += (pos[:, i] == 1).mean()
                pods[d] += (pos[:, i] <= 3).mean()
                fin[d] += pos[:, i].mean()
                starts[d] += 1
                team.setdefault(d, set()).add(ts[i])
        champ = pts.values.argmax(axis=1)
        for j, d in enumerate(drivers):
            rows.append(dict(scenario=scen, driver_id=d, team="/".join(sorted(team[d])),
                             races=int(starts[d]), exp_points=pts[d].mean(),
                             p10=np.percentile(pts[d], 10), p90=np.percentile(pts[d], 90),
                             wins=wins[d], podiums=pods[d], avg_finish=fin[d] / max(starts[d], 1),
                             p_most_points=(champ == j).mean()))
    t = pd.DataFrame(rows)
    return t[t.driver_id.isin(focus)].sort_values(["driver_id", "scenario"])


def position_dist(sims, driver):
    """Share of races-simulations finishing in each position, real vs swap."""
    out = {}
    for scen, per_round in sims.items():
        counts = np.zeros(25)
        for ds, _, pos in per_round.values():
            if driver in ds:
                counts[:pos.shape[1]] += np.bincount(pos[:, ds.index(driver)] - 1,
                                                     minlength=pos.shape[1])[:pos.shape[1]]
        out[scen] = counts / counts.sum() if counts.sum() else counts
    return pd.DataFrame(out, index=range(1, 26))


def parse_ops(con, season, rnd, args):
    from f1model.odds import driver_lookup, resolve
    look = driver_lookup(con, season, rnd)
    allnames = pd.read_sql_query("SELECT driver_id, code, family_name FROM drivers", con)
    ops = []
    i = 0
    while i < len(args):
        if args[i] in ("swap", "put"):
            names = []
            for x in args[i + 1:i + 3]:
                try:
                    names.append(resolve(look, x))
                except KeyError:          # not on the grid: search every driver
                    k = x.lower()
                    m = allnames[(allnames.driver_id == k) | (allnames.code.str.lower() == k) |
                                 (allnames.family_name.str.lower() == k)]
                    if len(m) != 1:
                        raise
                    names.append(m.driver_id.iloc[0])
            ops.append((args[i], names[0], names[1]))
            i += 3
        else:
            i += 1
    return ops


def main(a):
    con = connect()
    season = int(a[0])
    all_rounds = [r for (r,) in con.execute("SELECT round FROM races WHERE season=? ORDER BY round",
                                            (season,))]
    rounds = all_rounds
    if "--rounds" in a:
        lo, _, hi = a[a.index("--rounds") + 1].partition("-")
        rounds = [r for r in all_rounds if int(lo) <= r <= int(hi or lo)]
    n = int(a[a.index("--sims") + 1]) if "--sims" in a else 10000
    ops = parse_ops(con, season, rounds[-1], a[1:])
    if not ops:
        print(__doc__)
        return
    ctx = full_context(con)
    sims = simulate_rounds(con, ctx, season, rounds, ops, n_sims=n)
    focus = {d for _, x, y in ops for d in (x, y)}
    # teammates affected by the swap
    for ds, ts, _ in list(sims["swap"].values())[:1]:
        teams = {ts[ds.index(d)] for d in focus if d in ds}
        focus |= {d for d, t in zip(ds, ts) if t in teams}
    print(f"{season} rounds {rounds[0]}-{rounds[-1]} ({len(rounds)} GPs, sprints excluded), "
          f"{n} sims each; swaps: " + "; ".join(f"{o} {x} {y}" for o, x, y in ops))
    print("real = simulated with the real line-up (same seeds), swap = with the swap\n")
    t = season_table(sims, focus)
    print(t.round(2).to_string(index=False))
    for d in sorted({x for _, x, _ in ops}):
        pdist = position_dist(sims, d)
        pdist = pdist[(pdist > 0.001).any(axis=1)]
        print(f"\n{d}: finishing-position distribution (share of race simulations)")
        print((100 * pdist).round(1).T.to_string())
    return sims, t


if __name__ == "__main__":
    main(sys.argv[1:])
