"""Step 6: walk-forward backtest.

For every race with a cached walk-forward context (scripts.build_contexts:
fitted on data up to the previous race only) simulate the race
  before qualifying (grid simulated from the quali model) and
  after qualifying (actual grid + quali surprise),
and score the probabilities against the real result.

Baselines (also walk-forward, from races before the one predicted):
  grid      P(finish position | grid slot), empirical 2018+ counts with
            add-one smoothing, made consistent across the field (every
            driver's distribution sums to 1 and every position is taken
            once) by Sinkhorn balancing. = "finish in grid order" with
            historically realistic noise.
  lastrace  the same table applied to the previous race's finishing order
            (a pre-qualifying baseline).

Rain: circuit wet-race rate from earlier races, shrunk to the overall rate
(a leakage-free climatology; archived Open-Meteo "forecasts" are near-same-
day analyses, so they would leak).

Entry list = the race's actual starters (small leak for pre-qualifying:
DNS / late replacements are known).

usage: python -m f1model.backtest [n_sims] [SEASON ...] [--baselines-only]   -> table backtest_preds
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from f1model import pace as P
from f1model import sim as SIM
from f1model.db import connect
from scripts.build_contexts import OUT, load

POINTS_POS = 10
# Final forecast = simulator pooled with a baseline. The simulator's tails are
# too thin (outsiders score points / podiums 2-3x more often than it says).
#  lin: (1-w) sim + w base
#  geo: sim^(1-w) * base^w, then ^a (a > 1 sharpens), Sinkhorn-balanced per race.
# Linear pooling lifted the tails but also took too much from the favourite
# (P(win) 0.59 vs won 0.70); geometric + slight sharpening keeps more on the
# favourite. Picked on 2023-24, checked out-of-sample on 2025-26.
BLEND = {"post": ("model_post", "base_grid", "geo", 0.30, 1.1),
         "pre": ("model_pre", "base_lastrace", "lin", 0.10, 1.0)}


def pool(M, Bm, how, w, a=1.0):
    """Combine simulator (M) and baseline (Bm) N x N position distributions."""
    if how == "lin":
        X = (1 - w) * M + w * Bm
        return sinkhorn(X ** a) if a != 1 else X
    X = np.exp((1 - w) * np.log(M + 1e-5) + w * np.log(Bm + 1e-5)) ** a
    return sinkhorn(X)


def results(con):
    return pd.read_sql_query("""SELECT season, round, driver_id, constructor_id, grid,
        position, position_order, status FROM results WHERE session_type='race'
        AND status <> 'Did not start'""", con)


def wet_rate(con, races, season, rnd, prior_n=4.0):
    wet = P.wet_sessions(con)
    prev = races[(races.season < season) | ((races.season == season) & (races["round"] < rnd))]
    prev = prev.assign(w=[(s, r, "R") in wet for s, r in zip(prev.season, prev["round"])])
    overall = prev.w.mean()
    cid = races[(races.season == season) & (races["round"] == rnd)].circuit_id.iloc[0]
    c = prev[prev.circuit_id == cid].w
    return float((c.sum() + prior_n * overall) / (len(c) + prior_n))


def grid_table(res, season, rnd, n=24):
    """counts[g-1, p-1] of finishing position p from grid slot g, races before."""
    prev = res[(res.season < season) | ((res.season == season) & (res["round"] < rnd))]
    g = prev.grid.where(prev.grid > 0, n).clip(1, n).astype(int)
    p = prev.position_order.clip(1, n).astype(int)
    m = np.ones((n, n))                                    # add-one smoothing
    np.add.at(m, (g.values - 1, p.values - 1), 1)
    return m / m.sum(axis=1, keepdims=True)


def sinkhorn(M, iters=200):
    M = M.copy()
    for _ in range(iters):
        M /= M.sum(axis=1, keepdims=True)
        M /= M.sum(axis=0, keepdims=True)
    return M / M.sum(axis=1, keepdims=True)


def baseline_dist(table, slots):
    """N x N position distribution for drivers starting from `slots`."""
    N = len(slots)
    s = np.clip(np.asarray(slots, int), 1, table.shape[0]) - 1
    M = table[s][:, :N] + 1e-9            # (2026 has 22 cars: table covers 24)
    return sinkhorn(M)


def summary_from_dist(dist):
    return dict(p_win=dist[:, 0], p_pod=dist[:, :3].sum(1), p_pts=dist[:, :POINTS_POS].sum(1))


def run(con, seasons=None, n_sims=10000, sims=True):
    res = results(con)
    races = pd.read_sql_query("SELECT season, round, circuit_id FROM races", con)
    todo = []
    for p in sorted(OUT.glob("*.pkl")):
        s, r = map(int, p.stem.split("_"))
        if seasons and s not in seasons:
            continue
        if ((res.season == s) & (res["round"] == r)).any():
            todo.append((s, r))
    con.execute("""CREATE TABLE IF NOT EXISTS backtest_preds (
        season INT, round INT, model TEXT, driver_id TEXT, grid INT, finish INT,
        classified INT, p_win REAL, p_pod REAL, p_pts REAL, rain_prob REAL, dist TEXT,
        PRIMARY KEY (season, round, model, driver_id))""")
    for s, r in todo:
        t0 = time.time()
        ctx = load(s, r)
        e = SIM.entries_for(con, s, r)
        rr = res[(res.season == s) & (res["round"] == r)].set_index("driver_id").reindex(e.driver_id)
        rain = wet_rate(con, races, s, r)
        out = {}
        for mode, grid in (("pre", None), ("post", e.grid.values)) if sims else ():
            rs = SIM.race_setup(con, ctx, s, r, e, grid=grid, rain_prob=rain)
            pos, alive = SIM.simulate(ctx, rs, n_sims=n_sims, seed=s * 100 + r, return_raw=True)[:2]
            N = pos.shape[1]
            out[f"model_{mode}"] = np.stack([(pos == k).mean(0) for k in range(1, N + 1)], 1)
        tab = grid_table(res, s, r)
        out["base_grid"] = baseline_dist(tab, e.grid.values)
        prev = res[(res.season < s) | ((res.season == s) & (res["round"] < r))]
        last = prev[["season", "round"]].drop_duplicates().iloc[-1]
        lr = prev[(prev.season == last.season) & (prev["round"] == last["round"])]
        lr_pos = e.driver_id.map(lr.set_index("driver_id").position_order).fillna(len(e))
        out["base_lastrace"] = baseline_dist(tab, lr_pos.rank(method="first").values)
        rows = []
        for name, dist in out.items():
            sm = summary_from_dist(dist)
            for i, d in enumerate(e.driver_id):
                rows.append((s, r, name, d, int(e.grid.iloc[i]), int(rr.position_order.iloc[i]),
                             int(pd.notna(rr.position.iloc[i])), float(sm["p_win"][i]),
                             float(sm["p_pod"][i]), float(sm["p_pts"][i]), rain,
                             json.dumps(np.round(dist[i], 5).tolist())))
        con.executemany("INSERT OR REPLACE INTO backtest_preds VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        con.commit()
        print(f"{s} R{r:02d}  rain {rain:.2f}  {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ scoring
def load_preds(con):
    """Stored predictions plus the blended final_pre / final_post forecasts."""
    d = pd.read_sql_query("SELECT * FROM backtest_preds", con)
    d["dist"] = d.dist.map(lambda x: np.array(json.loads(x)))
    extra = []
    for mode, (m, b, how, w, a) in BLEND.items():
        for _, g in d[d.model.isin([m, b])].groupby(["season", "round"]):
            gm = g[g.model == m].sort_values("driver_id")
            gb = g[g.model == b].set_index("driver_id").reindex(gm.driver_id)
            if gm.empty or gb.dist.isna().any():
                continue
            X = pool(np.stack(gm.dist.values), np.stack(gb.dist.values), how, w, a)
            t = gm.copy()
            t["dist"] = list(X)
            t["p_win"], t["p_pod"], t["p_pts"] = X[:, 0], X[:, :3].sum(1), X[:, :POINTS_POS].sum(1)
            t["model"] = f"final_{mode}"
            extra.append(t)
    return pd.concat([d] + extra, ignore_index=True)


def score(d):
    """Per model: win log loss (multiclass over the field), Brier and log loss
    for podium / points (binary per driver), position log loss, exp-pos RMSE."""
    eps = 1e-4
    out = []
    for m, g in d.groupby("model"):
        races = g.groupby(["season", "round"])
        win_ll = races.apply(lambda x: -np.log(max(x.loc[x.finish == 1, "p_win"].sum(), eps))).mean()
        row = dict(model=m, races=races.ngroups, win_ll=win_ll)
        for ev, k in (("win", 1), ("pod", 3), ("pts", POINTS_POS)):
            y = (g.finish <= k).astype(float)
            p = g[f"p_{ev}"].clip(eps, 1 - eps)
            row[f"{ev}_brier"] = np.mean((p - y) ** 2)
            if ev != "win":
                row[f"{ev}_ll"] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        pp = [dist[min(f, len(dist)) - 1] for dist, f in zip(g.dist, g.finish)]
        row["pos_ll"] = -np.mean(np.log(np.maximum(pp, eps)))
        ep = np.array([(dist * np.arange(1, len(dist) + 1)).sum() for dist in g.dist])
        row["pos_rmse"] = np.sqrt(np.mean((ep - g.finish) ** 2))
        out.append(row)
    return pd.DataFrame(out).set_index("model")


def calibration(d, model, ev, bins=(0, .02, .05, .1, .2, .35, .5, .7, .9, 1.0001)):
    k = {"win": 1, "pod": 3, "pts": POINTS_POS}[ev]
    g = d[d.model == model]
    b = pd.cut(g[f"p_{ev}"], bins, right=False)
    t = g.assign(y=(g.finish <= k).astype(float)).groupby(b, observed=True).agg(
        n=("y", "size"), pred=(f"p_{ev}", "mean"), obs=("y", "mean"))
    return t


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a[0]) if a else 10000
    run(connect(), [int(x) for x in a[1:] if x.isdigit()] or None, n_sims=n,
        sims="--baselines-only" not in a)
