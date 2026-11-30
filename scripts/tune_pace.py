"""One-step-ahead check of Step 3 pace-model settings (as used to tune
HYPER_Q / HYPER_R): for every 3rd race 2023-26, fit on races before it,
predict each driver's pace there, RMSE of the race-demeaned error (%).
Also reports the teammate-gap RMSE (error in the driver difference within
a team, which isolates the driver part from the car part).

usage: python -m scripts.tune_pace race|quali NAME=VAL[,NAME=VAL] ...
       e.g. python -m scripts.tune_pace race base tau_half=0.15
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from f1model import pace as P
from f1model.db import connect


def evaluate(obs, meta, hyper, targets):
    err, tm = [], []
    for s, r in targets:
        train = obs[(obs.season < s) | ((obs.season == s) & (obs["round"] < r))]
        test = obs[(obs.season == s) & (obs["round"] == r)]
        if test.empty:
            continue
        f = P.fit_trimmed(train, meta, hyper)
        pr = P.predict(f, test[["season", "round", "driver_id", "constructor_id"]])
        e = test.y.values - pr.pred.values
        if "group" in test:             # quali: demean per segment
            e = e - pd.Series(e).groupby(test.group.values).transform("mean").values
        else:
            e = e - e.mean()
        e = pd.Series(e, index=test.index)
        keep = e.abs() < 2.0                                   # crashes / aborted laps
        err += list(e[keep])
        t = test.assign(e=e)[keep]
        t["team"] = t.constructor_id.map(P.lineage)
        for _, g in t.groupby(["team"] + (["group"] if "group" in t else [])):
            if len(g) == 2:
                tm.append(g.e.iloc[0] - g.e.iloc[1])
    return np.sqrt(np.mean(np.square(err))), np.sqrt(np.mean(np.square(tm))) / np.sqrt(2), len(err)


def main(a):
    con = connect()
    kind = a[0]
    meta = P.race_meta(con)
    obs = P.build_race_obs(con) if kind == "race" else P.build_quali_obs(con)
    base = P.HYPER_R if kind == "race" else P.HYPER_Q
    races = obs[obs.season >= 2023][["season", "round"]].drop_duplicates().sort_values(["season", "round"])
    targets = [tuple(x) for x in races.values[::3]]
    print(f"{kind}: {len(targets)} target races")
    for st in a[1:] or ["base"]:
        h = base
        if st != "base":
            h = replace(base, **{k: float(v) for k, v in (kv.split("=") for kv in st.split(","))})
        rmse, tm, n = evaluate(obs, meta, h, targets)
        print(f"{st:30s} RMSE {rmse:.4f}  teammate-gap RMSE {tm:.4f}  (n={n})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
