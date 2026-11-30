"""Compare tyre-management measures (Step 4 skill) on two tests.

  reliability  split races into two halves (3 random splits), fit each half,
               correlate the drivers' estimates (population drivers),
               Spearman-Brown to full data. Higher = more stable skill.
  predictive   walk-forward: at every 2nd cached context, fit on data up to
               that race, then regress teammate finishing differences on
               teammate skill differences (z-scored within the context):
               single-skill R^2, and the NNLS weight next to the other skills.

Variants: race stints only (current), race + practice long runs, practice only.

usage: python -m scripts.tune_tyres
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from f1model import cards as C
from f1model import skills as S
from f1model.db import connect
from scripts.build_contexts import OUT, load

SK = ["quali_pace", "race_pace", "tyre_mgmt", "attack", "defence", "wet", "racecraft"]


def reliability(obs, pop, splits=3):
    out = []
    rounds = obs[["season", "round"]].drop_duplicates().values
    for k in range(splits):
        rng = np.random.default_rng(k)
        half = {tuple(x) for x in rounds[rng.random(len(rounds)) < 0.5]}
        m = np.array([(s, r) in half for s, r in zip(obs.season, obs["round"])])
        a = S.tyre_fit(obs[m]).set_index("driver_id").est
        b = S.tyre_fit(obs[~m]).set_index("driver_id").est
        common = [d for d in pop if d in a.index and d in b.index]
        r = np.corrcoef(a[common], b[common])[0, 1]
        out.append(2 * r / (1 + r))
    return float(np.mean(out))


def predictive(con, obs, pop, every=2):
    res = pd.read_sql_query("""SELECT season, round, driver_id, constructor_id, position_order
        FROM results WHERE session_type='race' AND status <> 'Did not start'""", con)
    rows = []
    for p in sorted(OUT.glob("*.pkl"))[::every]:
        s, r = map(int, p.stem.split("_"))
        ctx = load(s, r)
        until = ctx.until
        o = obs[(obs.season < until[0]) | ((obs.season == until[0]) & (obs["round"] <= until[1]))]
        sk = C._ctx_skills(ctx)
        sk["tyre_mgmt"] = dict(zip(*S.tyre_fit(o)[["driver_id", "est"]].values.T))
        z = pd.DataFrame(sk)
        z = z.loc[z.index.isin(pop)]
        z = (z - z.mean()) / z.std()
        g = res[(res.season == s) & (res["round"] == r) & res.driver_id.isin(z.index)]
        for _, t in g.groupby("constructor_id"):
            if len(t) != 2:
                continue
            a, b = t.iloc[0], t.iloc[1]
            rows.append((b.position_order - a.position_order,
                         *(z.loc[a.driver_id] - z.loc[b.driver_id]).fillna(0)[SK].values))
    A = np.array(rows)
    y, X = A[:, 0], A[:, 1:]
    j = SK.index("tyre_mgmt")
    c, _ = nnls(X[:, [j]], y)
    single = 1 - np.sum((y - X[:, j] * c[0]) ** 2) / np.sum(y ** 2)
    coef, _ = nnls(X, y)
    full = 1 - np.sum((y - X @ coef) ** 2) / np.sum(y ** 2)
    return single, coef[j] / coef.sum(), full, len(y)


def main():
    con = connect()
    pop = C.population(con)
    import sys
    if "--weights" in sys.argv:
        variants = {f"race x{w} + practice": S.tyre_obs(con, practice=True, race_weight=w)
                    for w in (0.5, 0.25, 0.1)}
    else:
        variants = {"race stints (current)": S.tyre_obs(con, practice=False),
                    "race + practice long runs": S.tyre_obs(con, practice=True)}
        variants["practice long runs only"] = S.tyre_obs(con, practice=True, race=False)
    print(f"{'variant':30s} {'stints':>7s} {'reliab.':>8s} {'R2 alone':>9s} {'weight':>7s} {'R2 all':>7s}")
    for name, obs in variants.items():
        rel = reliability(obs, pop)
        single, w, full, n = predictive(con, obs, pop)
        print(f"{name:30s} {len(obs):7d} {rel:8.2f} {single:9.4f} {w:7.2f} {full:7.4f}  (pairs {n})", flush=True)


if __name__ == "__main__":
    main()
