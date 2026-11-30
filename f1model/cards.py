"""Step 4: driver cards (50-99 ratings) from the skill estimates.

Rating: percentile of the driver's estimate among the rating population
(drivers with >= MIN_STARTS race starts in 2022-2026), mapped linearly so
the best = 99 and the worst = 50. The range shown is the rating of
est - 1 sd .. est + 1 sd against the same population.

Confidence = reliability, the share of the rating that is signal:
rel = 1 - sd^2 / true_var, with true_var = var(estimates) + mean(sd^2) over
the population (shrunk estimates understate the true spread). High >= 0.6,
Medium 0.3-0.6, Low < 0.3.

Overall: weighted sum of standardized skills. Weights (PROVISIONAL until
the Step 6 backtest) = non-negative least squares of teammate finishing-
position difference on teammate skill differences, races 2022-2026. This
is in-sample, so it describes rather than validates.

Usage: python -m f1model.cards
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from f1model.db import connect
from f1model.skills import all_skills

MIN_STARTS = 10
# awareness is estimated in skills.py (used by the simulator for incident
# rates) but is not shown on the card: mostly Low confidence (crash vs
# mechanical DNF unknown from 2023) -- removed at the user's request.
SKILLS = ["quali_pace", "race_pace", "tyre_mgmt", "attack", "defence", "wet",
          "racecraft"]
LABELS = {"quali_pace": "Quali", "race_pace": "Race pace", "tyre_mgmt": "Tyres",
          "attack": "Attack", "defence": "Defence", "wet": "Wet",
          "awareness": "Awareness", "racecraft": "Race craft", "overall": "OVERALL"}


def population(con):
    return set(pd.read_sql_query("""SELECT driver_id FROM results
        WHERE session_type='race' AND season >= 2022 GROUP BY 1 HAVING COUNT(*) >= ?""",
                                 con, params=(MIN_STARTS,)).driver_id)


def to_rating(values, pop_values):
    """Percentile of each value within pop_values -> 50..99 (interpolated)."""
    srt = np.sort(np.asarray(pop_values))
    pos = np.interp(values, srt, np.arange(len(srt)))      # 0 .. n-1
    return 50 + 49 * pos / (len(srt) - 1)


def confidence(rel):
    return np.where(rel >= 0.6, "High", np.where(rel >= 0.3, "Medium", "Low"))


def overall_weights(con, z: pd.DataFrame):
    res = pd.read_sql_query("""SELECT season, round, driver_id, constructor_id, position_order
        FROM results WHERE session_type='race' AND season >= 2022""", con)
    res = res[res.driver_id.isin(z.index)]
    rows = []
    for _, g in res.groupby(["season", "round", "constructor_id"]):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append((b.position_order - a.position_order,
                     *(z.loc[a.driver_id] - z.loc[b.driver_id]).values))
    arr = np.array(rows)
    y, X = arr[:, 0], arr[:, 1:]
    coef, _ = nnls(X, y)
    r2 = 1 - np.sum((y - X @ coef) ** 2) / np.sum(y ** 2)
    w = coef / coef.sum() if coef.sum() > 0 else np.full(len(coef), 1 / len(coef))
    return pd.Series(w, index=z.columns), pd.Series(coef, index=z.columns), r2, len(y)


def build_cards(con, skills: dict):
    pop = population(con)
    est = pd.DataFrame({k: skills[k].set_index("driver_id").est for k in SKILLS})
    sd = pd.DataFrame({k: skills[k].set_index("driver_id").sd for k in SKILLS})
    n = pd.DataFrame({k: skills[k].set_index("driver_id").n for k in SKILLS})
    est_pop = est.loc[est.index.isin(pop)]
    mu, spread = est_pop.mean(), est_pop.std()
    # drivers missing a skill (e.g. never raced in the wet) get the population
    # average with prior-level uncertainty
    for k in SKILLS:
        miss = est[k].isna()
        est.loc[miss, k] = mu[k]
        sd.loc[miss, k] = spread[k] * 1.0
        n.loc[miss, k] = 0
    z = (est - mu) / spread
    w, raw_coef, r2, n_pairs = overall_weights(con, z.loc[z.index.isin(pop)])
    est["overall"] = (z * w).sum(axis=1)
    sd["overall"] = np.sqrt(((sd / spread) ** 2 * w ** 2).sum(axis=1))
    rows = []
    for k in SKILLS + ["overall"]:
        pv = est.loc[est.index.isin(pop), k]
        true_var = pv.var() + (sd.loc[sd.index.isin(pop), k] ** 2).mean()
        rel = 1 - sd[k] ** 2 / true_var
        r = to_rating(est[k], pv)
        lo = to_rating(est[k] - sd[k], pv)
        hi = to_rating(est[k] + sd[k], pv)
        rows.append(pd.DataFrame({
            "driver_id": est.index, "skill": k, "est": est[k].values, "sd": sd[k].values,
            "n": n[k].values if k in n else np.nan, "rating": np.round(r).astype(int),
            "lo": np.round(lo).astype(int), "hi": np.round(hi).astype(int),
            "reliability": rel.values.round(2), "confidence": confidence(rel.values),
            "in_population": est.index.isin(pop)}))
    cards = pd.concat(rows, ignore_index=True)
    meta = dict(weights=w, raw_coef=raw_coef, r2=r2, n_pairs=n_pairs, pop_size=len(pop))
    return cards, meta


def main():
    con = connect()
    skills = all_skills(con)
    cards, meta = build_cards(con, skills)
    cards.to_sql("driver_cards", con, if_exists="replace", index=False)
    pd.DataFrame({"skill": meta["weights"].index, "weight": meta["weights"].values,
                  "raw_coef": meta["raw_coef"].values}).to_sql(
        "driver_card_weights", con, if_exists="replace", index=False)
    print(f"population: {meta['pop_size']} drivers; overall weights from {meta['n_pairs']} "
          f"teammate pairs (R^2 {meta['r2']:.3f}):")
    print("  " + ", ".join(f"{LABELS[k]} {v:.2f}" for k, v in meta["weights"].items()))
    return cards, meta


if __name__ == "__main__":
    main()
