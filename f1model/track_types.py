"""Step 2a: circuit features from qualifying telemetry, then track-type clusters.

Per dry qualifying session we take the fastest valid lap of the top N
drivers, pull its telemetry from the TracingInsights archive, and compute
layout features on a 5 m distance grid. Features are averaged per circuit
over 2022-2025 (one regulation era). Circuits only raced in 2026 are mapped
onto the 2022-25 scale with a per-feature linear fit on circuits raced in
both 2025 and 2026 (2026 cars are slower / deploy energy differently).

Tables written:
  track_lap_features  one row per telemetry lap
  track_features      one row per circuit (+ track_type, cluster label)

Usage: python -m f1model.track_types
"""
import json
import subprocess

import numpy as np
import pandas as pd

from f1model.db import ROOT, connect

EXT = ROOT / "external"
TOP_N = 5
FULL_THROTTLE = 98.0
GRID_M = 5.0
SLOW, FAST = 130.0, 200.0          # km/h corner-speed bands

FEATURES = ["avg_speed", "full_throttle_share", "longest_flat_m",
            "slow_per_km", "medium_per_km", "fast_per_km",
            "mean_corner_speed", "brake_share"]


# ---------------------------------------------------------------- lap choice
def dry_quali_laps(con) -> pd.DataFrame:
    """Fastest valid lap of the top-N drivers in every dry qualifying."""
    laps = pd.read_sql_query("""
        SELECT l.season, l.round, s.event_folder, r.circuit_id, l.driver_code,
               l.lap, l.lap_time
        FROM ti_laps l
        JOIN ti_sessions s USING (season, round, session)
        JOIN races r USING (season, round)
        WHERE l.session='Q' AND l.lap_time IS NOT NULL
          AND COALESCE(l.deleted,0)=0 AND l.driver_code IS NOT NULL""", con)
    wet = pd.read_sql_query("""
        SELECT season, round FROM ti_laps WHERE session='Q'
        GROUP BY 1,2
        HAVING AVG(compound IN ('INTERMEDIATE','WET')) > 0.05
            OR AVG(COALESCE(rainfall,0)) > 0.05""", con)
    wet_keys = set(map(tuple, wet.values))
    laps = laps[[k not in wet_keys for k in zip(laps["season"], laps["round"])]]
    best = laps.sort_values("lap_time").groupby(["season", "round", "driver_code"]).head(1)
    best["rank"] = best.groupby(["season", "round"]).lap_time.rank(method="first")
    best = best[best["rank"] <= TOP_N]
    # pre-2022 sessions are used only to place circuits not raced since 2022
    # (mapped via circuits raced in both eras); see circuit_features()
    return best.reset_index(drop=True), sorted(wet_keys)


def tel_path(row) -> str:
    return f"{row.event_folder}/Qualifying/{row.driver_code}/{int(row.lap)}_tel.json"


def fetch_telemetry(sel: pd.DataFrame):
    """Add the needed *_tel.json files to each season's sparse checkout."""
    for season, g in sel.groupby("season"):
        repo = EXT / f"ti{season}"
        missing = [p for p in map(tel_path, g.itertuples()) if not (repo / p).exists()]
        if not missing:
            continue
        # sparse-checkout patterns: escape glob specials, anchor at root
        pats = "\n".join("/" + p.replace("[", r"\[").replace("*", r"\*")
                         .replace("?", r"\?") for p in missing)
        subprocess.run(["git", "sparse-checkout", "add", "--stdin"], cwd=repo,
                       input=pats.encode(), check=True)
        print(f"  {season}: fetched {len(missing)} telemetry laps", flush=True)


# ----------------------------------------------------------------- features
def lap_features(path, lap_time, corner_d) -> dict | None:
    t = json.load(open(path))["tel"]
    df = pd.DataFrame({k: t[k] for k in ("distance", "speed", "throttle", "brake")})
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[df.distance.diff().fillna(1) > 0]          # strictly increasing
    if len(df) < 200:
        return None
    length = df.distance.iloc[-1]
    grid = np.arange(0, length, GRID_M)
    spd = np.interp(grid, df.distance, df.speed)
    thr = np.interp(grid, df.distance, df.throttle)
    brk = np.interp(grid, df.distance, df.brake.astype(float)) > 0.5

    flat = thr >= FULL_THROTTLE
    # longest flat-out run, bridging dips shorter than 20 m
    runs, cur, gap = [], 0.0, 0.0
    for f in flat:
        if f:
            cur += GRID_M + gap; gap = 0.0
        else:
            gap += GRID_M
            if gap > 20:
                runs.append(cur); cur = 0.0; gap = 0.0
    runs.append(cur)

    # corners: official corner markers (corners.json). Min speed in a window
    # around each marker (half-way to its neighbours, at most +-80 m).
    # Corners where the driver never lifts below 95% throttle are flat kinks,
    # not counted as corners.
    corner_d = np.sort(np.asarray(corner_d, dtype=float))
    cs, n_flat = [], 0
    for i, d in enumerate(corner_d):
        lo = max(d - 80, (d + corner_d[i - 1]) / 2 if i else d - 80)
        hi = min(d + 80, (d + corner_d[i + 1]) / 2 if i + 1 < len(corner_d) else d + 80)
        m = (grid >= lo) & (grid <= hi)
        if not m.any():
            continue
        if thr[m].min() >= 95:
            n_flat += 1
        else:
            cs.append(spd[m].min())
    cs = np.array(cs)
    km = length / 1000
    return dict(lap_length_m=length, avg_speed=length / lap_time * 3.6,
                max_speed=float(np.percentile(spd, 99.5)),
                full_throttle_share=float(flat.mean()),
                longest_flat_m=float(max(runs)), brake_share=float(brk.mean()),
                n_corners=len(cs), n_flat_kinks=n_flat,
                slow_per_km=float((cs < SLOW).sum() / km),
                medium_per_km=float(((cs >= SLOW) & (cs < FAST)).sum() / km),
                fast_per_km=float((cs >= FAST).sum() / km),
                mean_corner_speed=float(cs.mean()) if len(cs) else np.nan)


def detect_corners_xy(path, min_turn_deg=18, win_m=40, sep_m=40):
    """Fallback corner markers from the driven line when corners.json is
    empty (new 2026 circuits Madring, Sepang): peaks in heading change over
    +-40 m. Validated on 2024-25 circuits with official markers: per-km
    slow/medium/fast counts correlate 0.98/0.89/0.89, mean corner speed 0.94."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks
    t = json.load(open(path))["tel"]
    df = pd.DataFrame({k: t[k] for k in ("distance", "x", "y")})
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[df.distance.diff().fillna(1) > 0]
    g = np.arange(0, df.distance.iloc[-1], GRID_M)
    x = uniform_filter1d(np.interp(g, df.distance, df.x), 5)
    y = uniform_filter1d(np.interp(g, df.distance, df.y), 5)
    h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    w = int(win_m / GRID_M)
    turn = np.degrees(np.abs(np.roll(h, -w) - np.roll(h, w)))
    turn[:w] = 0
    turn[-w:] = 0
    pk, _ = find_peaks(turn, height=min_turn_deg, distance=int(sep_m / GRID_M))
    return g[pk]


def build_lap_features(con, sel):
    corners = {(s, r): json.loads(j)["Distance"] for s, r, j in con.execute(
        "SELECT season, round, json FROM ti_corners_raw WHERE session='Q'")}
    rows = []
    for r in sel.itertuples():
        p = EXT / f"ti{r.season}" / tel_path(r)
        if not p.exists():
            continue
        cd, src = corners.get((r.season, r.round)), "official"
        if not cd:
            cd, src = detect_corners_xy(p), "detected_xy"
        f = lap_features(p, r.lap_time, cd)
        if f:
            rows.append(dict(season=r.season, round=r.round, circuit_id=r.circuit_id,
                             driver_code=r.driver_code, lap=r.lap, corner_source=src, **f))
    lf = pd.DataFrame(rows)
    # drop telemetry glitches: lap length >3% off the session median
    med = lf.groupby(["season", "round"]).lap_length_m.transform("median")
    bad = (lf.lap_length_m / med - 1).abs() > 0.03
    print(f"  telemetry laps: {len(lf)} usable, {bad.sum()} dropped (bad distance trace)")
    lf = lf[~bad]
    lf.to_sql("track_lap_features", con, if_exists="replace", index=False)
    return lf


def circuit_features(lf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = FEATURES + ["lap_length_m", "max_speed", "n_corners", "n_flat_kinks"]
    sess = lf.groupby(["season", "round", "circuit_id"])[cols].median().reset_index()
    era = sess[(sess.season >= 2022) & (sess.season <= 2025)]
    pre = era.groupby("circuit_id")[cols].mean()
    pre["n_sessions"] = era.groupby("circuit_id").size()
    s26 = sess[sess.season == 2026].groupby("circuit_id")[cols].mean()
    s25 = sess[sess.season == 2025].groupby("circuit_id")[cols].mean()
    both = s25.index.intersection(s26.index)

    # era mapping 2026 -> 2022-25 scale, per feature, and a consistency check
    consistency = []
    only26 = s26.index.difference(pre.index)
    mapped = pd.DataFrame(index=only26, columns=cols, dtype=float)
    for c in cols:
        x, y = s26.loc[both, c], s25.loc[both, c]
        a, b = np.polyfit(x, y, 1)
        consistency.append(dict(feature=c, corr_2025_vs_2026=np.corrcoef(x, y)[0, 1],
                                mean_2025=y.mean(), mean_2026=x.mean()))
        mapped[c] = a * s26.loc[only26, c] + b
    mapped["n_sessions"] = 0
    out = pd.concat([pre.assign(source="2022-25"), mapped.assign(source="2026 mapped")])

    # circuits only raced before 2022: map their latest season onto the
    # 2022-25 scale using circuits shared by that season and 2022-25
    for season in sorted(sess.season[sess.season < 2022].unique(), reverse=True):
        ss = sess[sess.season == season].groupby("circuit_id")[cols].mean()
        new = ss.index.difference(out.index)
        common = ss.index.intersection(pre.index)
        if len(new) == 0 or len(common) < 5:
            continue
        m = pd.DataFrame(index=new, columns=cols, dtype=float)
        for c in cols:
            a, b = np.polyfit(ss.loc[common, c], pre.loc[common, c], 1)
            m[c] = a * ss.loc[new, c] + b
        m["n_sessions"] = 0
        out = pd.concat([out, m.assign(source=f"{season} mapped")])
    return out, pd.DataFrame(consistency)


# --------------------------------------------------------------- clustering
def cluster(tf: pd.DataFrame, k_range=range(4, 7)):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    X = tf[FEATURES].astype(float)
    Z = ((X - X.mean()) / X.std()).values
    scores, labels = {}, {}
    for k in k_range:
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
        scores[k] = silhouette_score(Z, lab)
        labels[k] = lab
    return scores, labels, Z


K = 5   # chosen in Step 2 review: best silhouette among 4-6, interpretable
# clusters are named by an anchor circuit so names survive re-runs
TYPE_ANCHORS = {"monaco": "slow_twisty", "baku": "street_straights",
                "monza": "high_speed", "catalunya": "medium_speed",
                "americas": "mixed"}


def name_clusters(tf, lab):
    names = {}
    for anchor, name in TYPE_ANCHORS.items():
        if anchor in tf.index:
            names[lab[tf.index.get_loc(anchor)]] = name
    return [names.get(c, f"type_{c}") for c in lab]


def main():
    con = connect()
    sel, wet = dry_quali_laps(con)
    print(f"dry qualifying sessions used: {sel.groupby(['season', 'round']).ngroups}; "
          f"wet sessions skipped: {len(wet)}")
    fetch_telemetry(sel)
    lf = build_lap_features(con, sel)
    tf, cons = circuit_features(lf)
    print("\n2025 vs 2026 per-feature consistency (same circuits):")
    print(cons.round(3).to_string(index=False))
    # cluster circuits of the current era (2022+); older-only circuits are
    # assigned to the nearest cluster centre afterwards
    cur = tf[~tf.source.str.match(r"20(1|20|21)")]
    old = tf.drop(cur.index)
    scores, labels, _ = cluster(cur)
    print("\nsilhouette by k:", {k: round(v, 3) for k, v in scores.items()}, f"-> using k={K}")
    cur = cur.assign(track_type=name_clusters(cur, labels[K]))
    X = cur[FEATURES].astype(float)
    mu, sd = X.mean(), X.std()
    cent = ((X - mu) / sd).groupby(cur.track_type).mean()
    if len(old):
        Zo = (old[FEATURES].astype(float) - mu) / sd
        d = ((Zo.values[:, None, :] - cent.values[None, :, :]) ** 2).sum(-1)
        old = old.assign(track_type=cent.index[d.argmin(1)])
    tf = pd.concat([cur, old])
    tf.index.name = "circuit_id"
    tf.reset_index().to_sql("track_features", con, if_exists="replace", index=False)
    for t, g in tf.groupby("track_type"):
        print(f"  {t:17s} {', '.join(sorted(g.index))}")
    return tf


if __name__ == "__main__":
    main()
