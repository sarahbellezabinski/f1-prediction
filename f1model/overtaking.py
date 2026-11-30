"""Step 2b: per-circuit overtaking difficulty from race/sprint lap data.

Opportunity: at the end of lap L-1 car A is directly behind car D (adjacent
positions) and within 1.0 s at the timing line. Pass: A is ahead of D at the
end of lap L. Excluded: lap 1 (start chaos is a separate race-craft skill),
laps L-1/L with SC, VSC or red flag (track status 4/5/6/7), either car
pitting in or out on lap L-1 or L, and cars that retire on lap L.

Adjusted difficulty: L2-regularised logistic regression
    pass ~ circuit + season + session(race/sprint) + gap + pace delta + tyre-age delta
The L2 penalty shrinks circuits with few opportunities toward the average.
Each circuit is scored as the predicted pass probability in a standard
situation (0.6 s behind, 0.2% faster, same tyre age, 2025 race). A
difficulty score of 0-100 is the circuit's percentile (100 = hardest).

Tables written: overtaking_opportunities, overtaking_difficulty
Usage: python -m f1model.overtaking
"""
import numpy as np
import pandas as pd

from f1model.db import connect

MAX_GAP = 1.0
BAD_STATUS = set("4567")
STANDARD = dict(gap=0.6, pace_delta=0.2, tyre_delta=0.0, season=2025, session="R")


def load_laps(con, min_season: int = 2022):
    return pd.read_sql_query("""
        SELECT l.season, l.round, l.session, r.circuit_id, l.driver_code, l.driver_id, l.lap,
               l.position, l.lap_end_time, l.lap_time, l.tyre_life, l.s1, l.s2,
               l.pit_in_time IS NOT NULL AS pit_in, l.pit_out_time IS NOT NULL AS pit_out,
               l.track_status
        FROM ti_laps l JOIN races r USING (season, round)
        WHERE l.session IN ('R','S') AND l.driver_code IS NOT NULL
          AND l.season >= ?""", con, params=(min_season,))   # difficulty: current car era only


def race_pace(g):
    """Median clean lap per driver (green, no pit, lap>1, within 107%)."""
    ok = (g.lap > 1) & ~g.pit_in.astype(bool) & ~g.pit_out.astype(bool) \
        & g.green & g.lap_time.notna()
    c = g[ok]
    c = c[c.lap_time < 1.07 * c.lap_time.median()]
    return c.groupby("driver_code").lap_time.median()


def opportunities(laps):
    laps = laps.copy()
    laps["green"] = laps.track_status.fillna("1").map(lambda s: not (set(s) & BAD_STATUS))
    laps["pit"] = laps.pit_in.astype(bool) | laps.pit_out.astype(bool)
    out = []
    for (season, rnd, sess), g in laps.groupby(["season", "round", "session"]):
        pace = race_pace(g)
        idx = g.drop_duplicates(["lap", "driver_code"]).set_index(["lap", "driver_code"])
        by_lap = {}
        for L, d in g.groupby("lap"):
            d = d.dropna(subset=["position"]).set_index("position")
            # a few laps record two cars in the same position: skip those cars
            by_lap[L] = d[~d.index.duplicated(keep=False)]
        for L in sorted(by_lap):
            prev = by_lap.get(L - 1)
            if L < 2 or prev is None:
                continue
            cur = by_lap[L]
            for p in prev.index:
                if p - 1 not in prev.index:
                    continue
                a, d = prev.loc[p], prev.loc[p - 1]
                gap = a.lap_end_time - d.lap_end_time
                if not (0 < gap <= MAX_GAP):
                    continue
                if not (a.green and d.green) or a.pit or d.pit:
                    continue
                try:
                    aL, dL = idx.loc[(L, a.driver_code)], idx.loc[(L, d.driver_code)]
                except KeyError:
                    continue
                if pd.isna(aL.position) or pd.isna(dL.position):
                    continue            # retirement on lap L
                if not (aL.green and dL.green) or aL.pit or dL.pit:
                    continue
                pa, pd_ = pace.get(a.driver_code), pace.get(d.driver_code)
                out.append(dict(
                    season=season, round=rnd, session=sess, circuit_id=g.circuit_id.iloc[0],
                    lap=L, attacker=a.driver_code, defender=d.driver_code,
                    attacker_id=a.driver_id, defender_id=d.driver_id, gap=gap,
                    pace_delta=(pd_ - pa) / pd_ * 100 if pa and pd_ else np.nan,
                    tyre_delta=(d.tyre_life - a.tyre_life)
                    if pd.notna(a.tyre_life) and pd.notna(d.tyre_life) else np.nan,
                    passed=int(aL.position < dL.position)))
    return pd.DataFrame(out)


def sector_opportunities(laps):
    """Battles checked at all three timing lines per lap (sector 1, sector 2,
    finish line) instead of only the finish line: ~3x the opportunities.
    Crossing time of sector line k on lap L: previous lap end + s1 (+ s2);
    finish line = lap end time. At checkpoint c a car directly behind another
    (same lap count, consecutive crossing times) within MAX_GAP is an
    opportunity; it is a pass if it crosses checkpoint c+1 first. Same
    exclusions as opportunities(): SC/VSC/red, pit in/out on either lap
    involved, lap 1 (checkpoints before the end of lap 1), retirements."""
    laps = laps.copy()
    laps["green"] = laps.track_status.fillna("1").map(lambda s: not (set(s) & BAD_STATUS))
    laps["pit"] = laps.pit_in.astype(bool) | laps.pit_out.astype(bool)
    out = []
    for (season, rnd, sess), g in laps.groupby(["season", "round", "session"]):
        g = g.dropna(subset=["driver_code"]).drop_duplicates(["driver_code", "lap"])
        g = g.sort_values(["driver_code", "lap"])
        pace = race_pace(g)
        start = g.groupby("driver_code").lap_end_time.shift(1)
        cps = []
        for k, t in ((1, start + g.s1), (2, start + g.s1 + g.s2), (3, g.lap_end_time)):
            cps.append(pd.DataFrame({"driver_code": g.driver_code, "driver_id": g.driver_id,
                                     "lap": g.lap, "c": 3 * (g.lap - 1) + k, "sector": k,
                                     "t": t, "ok": g.green & ~g.pit & g.position.notna(),
                                     "tyre": g.tyre_life}))
        cp = pd.concat(cps).dropna(subset=["t"])
        cp = cp[cp.c >= 3].sort_values(["c", "t"])
        # car directly ahead at the same checkpoint
        ahead = cp.groupby("c").shift(1)
        cp["d_code"], cp["d_id"], cp["d_t"] = ahead.driver_code, ahead.driver_id, ahead.t
        cp["d_ok"], cp["d_tyre"] = ahead.ok, ahead.tyre
        cp["gap"] = cp.t - cp.d_t
        opp = cp[(cp.gap > 0) & (cp.gap <= MAX_GAP) & cp.ok & cp.d_ok.fillna(False).astype(bool)]
        # crossing times / status at the next checkpoint
        nxt = cp.set_index(["driver_code", "c"])[["t", "ok"]]
        ka = pd.MultiIndex.from_arrays([opp.driver_code, opp.c + 1])
        kd = pd.MultiIndex.from_arrays([opp.d_code, opp.c + 1])
        ta, oka = nxt.t.reindex(ka).values, nxt.ok.reindex(ka).values
        td, okd = nxt.t.reindex(kd).values, nxt.ok.reindex(kd).values
        keep = ~np.isnan(ta) & ~np.isnan(td) & (oka == True) & (okd == True)  # noqa: E712
        opp = opp[keep]
        pa = opp.driver_code.map(pace)
        pdd = opp.d_code.map(pace)
        out.append(pd.DataFrame({
            "season": season, "round": rnd, "session": sess,
            "circuit_id": g.circuit_id.iloc[0], "sector": opp.sector.values, "lap": opp.lap.values,
            "attacker": opp.driver_code.values, "defender": opp.d_code.values,
            "attacker_id": opp.driver_id.values, "defender_id": opp.d_id.values,
            "gap": opp.gap.values, "pace_delta": ((pdd - pa) / pdd * 100).values,
            "tyre_delta": (opp.d_tyre - opp.tyre).values,
            "passed": (ta[keep] < td[keep]).astype(int)}))
    return pd.concat(out, ignore_index=True)


def design(df, circuits, seasons):
    cols = {f"c_{c}": (df.circuit_id == c).astype(float) for c in circuits}
    cols.update({f"s_{s}": (df.season == s).astype(float) for s in seasons[1:]})
    cols["sprint"] = (df.session == "S").astype(float)
    cols["gap"] = df.gap
    cols["pace_delta"] = df.pace_delta.clip(-3, 3)
    cols["tyre_delta"] = df.tyre_delta.clip(-30, 30) / 10
    return pd.DataFrame(cols, index=df.index)


def fit(opp):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    df = opp.copy()
    df["pace_delta"] = df.pace_delta.fillna(0)
    df["tyre_delta"] = df.tyre_delta.fillna(0)
    circuits = sorted(df.circuit_id.unique())
    seasons = sorted(df.season.unique())
    X, y = design(df, circuits, seasons), df.passed
    groups = df.season.astype(str) + "-" + df["round"].astype(str)
    cv = {}
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        m = LogisticRegression(C=C, max_iter=2000)
        cv[C] = -cross_val_score(m, X, y, groups=groups, cv=GroupKFold(5),
                                 scoring="neg_log_loss").mean()
    C = min(cv, key=cv.get)
    model = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    return model, circuits, seasons, cv, C, X.columns


def score_circuits(model, circuits, seasons, cols, opp):
    rows = []
    for c in circuits:
        std = pd.DataFrame([dict(circuit_id=c, **STANDARD)])
        p = model.predict_proba(design(std, circuits, seasons)[cols])[0, 1]
        sub = opp[opp.circuit_id == c]
        rows.append(dict(circuit_id=c, races=sub.groupby(["season", "round"]).ngroups,
                         opportunities=len(sub), passes=int(sub.passed.sum()),
                         raw_pass_rate=sub.passed.mean(), adj_pass_prob=p))
    out = pd.DataFrame(rows)
    out["difficulty"] = (out.adj_pass_prob.rank(ascending=False, pct=True) * 100).round(0)
    return out.sort_values("adj_pass_prob")


def main():
    con = connect()
    laps = load_laps(con)
    opp = opportunities(laps)
    opp.to_sql("overtaking_opportunities", con, if_exists="replace", index=False)
    print(f"opportunities: {len(opp):,}  passes: {opp.passed.sum():,} "
          f"({opp.passed.mean():.1%})  races+sprints: {opp.groupby(['season','round','session']).ngroups}")
    model, circuits, seasons, cv, C, cols = fit(opp)
    print("CV log loss by C:", {k: round(v, 4) for k, v in cv.items()}, "-> C =", C)
    coef = dict(zip(cols, model.coef_[0]))
    print("covariates (log-odds):", {k: round(coef[k], 3) for k in
                                     ["gap", "pace_delta", "tyre_delta", "sprint"]},
          "| season vs 2022:", {k: round(v, 2) for k, v in coef.items() if k.startswith("s_")})
    res = score_circuits(model, circuits, seasons, cols, opp)
    res.to_sql("overtaking_difficulty", con, if_exists="replace", index=False)
    return opp, res


if __name__ == "__main__":
    main()
