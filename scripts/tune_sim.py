"""Tune simulator constants on walk-forward contexts (no leakage).

For each race with a cached context (scripts.build_contexts), simulate after
qualifying under several settings and score against the real result:
  win LL   = -log P(actual winner)
  pod Br   = Brier score of P(podium) over all drivers
  pos LL   = mean -log P(actual finishing position) over classified finishers
  pole win = mean simulated P(win) of the pole-sitter (real share printed too)

usage: python -m scripts.tune_sim NAME=VALUE[,NAME=VALUE] ...   (sim module constants)
       e.g.  python -m scripts.tune_sim --seasons=2023,2024 base QUALI_BETA=0.6 QUALI_BETA=1.0
"""
import sys

import numpy as np
import pandas as pd

from f1model import sim as SIM
from f1model.db import connect
from scripts.build_contexts import OUT, load


def races_with_ctx(con, dry_only=True, seasons=None):
    wet = SIM.P.wet_sessions(con)
    out = []
    for p in sorted(OUT.glob("*.pkl")):
        s, r = map(int, p.stem.split("_"))
        if (dry_only and (s, r, "R") in wet) or (seasons and s not in seasons):
            continue
        out.append((s, r))
    return out


def score(con, races, n_sims=2000, ctxs=None):
    rows = []
    for s, r in races:
        ctx = ctxs[(s, r)] if ctxs else load(s, r)
        e = SIM.entries_for(con, s, r)
        if e.grid.isna().any():
            continue
        rs = SIM.race_setup(con, ctx, s, r, e, grid=e.grid.values)
        pos = SIM.simulate(ctx, rs, n_sims=n_sims, seed=1, return_raw=True)[0]
        res = pd.read_sql_query("""SELECT driver_id, position, position_order, grid FROM results
            WHERE season=? AND round=? AND session_type='race'""", con, params=(s, r)).set_index("driver_id")
        res = res.reindex(rs.drivers)
        N = len(rs.drivers)
        dist = np.stack([(pos == k).mean(0) for k in range(1, N + 1)], 1)   # driver x position
        win = int(np.flatnonzero(res.position_order.values == 1)[0])
        pod = res.position_order.values <= 3
        fin = res.position.notna().values
        pidx = res.position_order.values.astype(int) - 1
        pos_ll = -np.log(np.maximum(dist[np.arange(N), np.clip(pidx, 0, N - 1)], 1e-3))[fin].mean()
        pole = np.flatnonzero(np.asarray(rs.grid) == 1)
        rows.append(dict(season=s, round=r,
                         win_ll=-np.log(max(dist[win, 0], 1e-3)),
                         pod_brier=np.mean((dist[:, :3].sum(1) - pod) ** 2),
                         pos_ll=pos_ll,
                         pole_win_sim=dist[pole[0], 0] if len(pole) else np.nan,
                         fav_p=dist[:, 0].max(), fav_won=float(dist[:, 0].argmax() == win),
                         pole_win_real=float(len(pole) and win == pole[0])))
    return pd.DataFrame(rows)


def apply(setting):
    old = {}
    if setting != "base":
        for kv in setting.split(","):
            k, v = kv.split("=")
            old[k] = getattr(SIM, k)
            setattr(SIM, k, float(v))
    return old


def main(settings):
    con = connect()
    seasons = [int(x) for a in settings if a.startswith("--seasons=") for x in a[10:].split(",")]
    settings = [a for a in settings if not a.startswith("--")]
    races = races_with_ctx(con, seasons=seasons or None)
    ctxs = {x: load(*x) for x in races}
    print(f"{len(races)} dry races with walk-forward contexts")
    for st in settings or ["base"]:
        old = apply(st)
        d = score(con, races, ctxs=ctxs)
        for k, v in old.items():
            setattr(SIM, k, v)
        m = d.mean(numeric_only=True)
        print(f"{st:40s} win LL {m.win_ll:.3f}  pod Br {m.pod_brier:.4f}  pos LL {m.pos_ll:.3f}  "
              f"pole win sim {m.pole_win_sim:.3f} real {m.pole_win_real:.3f}  "
              f"fav P {m.fav_p:.3f} won {m.fav_won:.3f}  (n={len(d)})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
