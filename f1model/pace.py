"""Step 3: core pace model, car strength vs driver skill.

Units: y = 100 * ln(lap time), so differences are ~% gaps (lower = faster).
Car and driver effects are therefore "% slower"; we flip the sign when
reporting so that higher = faster.

Observations
  quali: every official Q1/Q2/Q3 time (Jolpica). Each (race, segment) has its
         own fixed effect, which absorbs track evolution between segments.
         Wet qualifying sessions and times >107% of the segment best are
         dropped, then one round of 3-sigma residual trimming.
  race:  stage 1, per race/sprint: regress clean-lap times on driver dummies
         + lap number (fuel burn) + compound + compound x tyre age. The
         driver dummies are the fuel/tyre corrected race pace. Clean lap =
         lap >= 2, green both this and previous lap, no pit in/out, >= 2 s
         behind the car ahead at the start of the lap, dry tyres, within 105%
         of the race's median clean lap. Needs >= 5 clean laps.

Model (Gaussian, solved as MAP with full posterior covariance)
  y = race/segment effect + car[team, season, round] + car_type[team, season, type]
      + driver[driver, season] + noise
  car:      random walk over rounds within a season (sd TAU_DRIFT per race);
            first race of a season ~ N(previous season's last value, SD_CARRY),
            SD_CARRY is very wide in 2026 (regulation reset); new teams ~ N(0, SD_NEW).
  car_type: N(0, TAU_TYPE) per team-season-track type (shrinks to 0).
  driver:   first season ~ N(0, TAU_DRIVER); then random walk across
            seasons with sd TAU_DRIVER_STEP (skill carries over into 2026).
  noise:    quali: SIGMA_Q per observation; race: sqrt(SIGMA_DAY^2 + se^2) where
            se is the stage-1 standard error of the driver's race pace.

No leakage: build_*_obs(con, until=(season, round)) only uses races up to
and including that round; fit() only sees what it is given.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1model.db import connect

# Drivers whose first season in our data is >= this are treated as young
# (2022 entrants may be veterans returning; data starts in 2022).
YOUNG_FROM = 2023

# Team lineage across renames (constructor_id -> lineage key)
LINEAGE = {"toro_rosso": "rb", "alphatauri": "rb", "rb": "rb",
           "alfa": "sauber", "sauber": "sauber", "audi": "sauber",
           "force_india": "aston_martin", "racing_point": "aston_martin",
           "renault": "alpine"}


def lineage(cid: str) -> str:
    return LINEAGE.get(cid, cid)


@dataclass
class Hyper:
    tau_drift: float = 0.08        # % per race, car development within season
    sd_carry: float = 0.35         # % car change over a normal winter
    sd_carry_reset: float = 1.5    # % car change into 2026 (regulation reset)
    sd_new: float = 1.0            # % prior for a brand-new team
    tau_type: float = 0.20         # % team-season track-type deviation
    tau_driver: float = 0.40       # % spread of driver skill
    tau_driver_step: float = 0.10  # % driver change per season
    sigma: float = 0.25            # % observation noise (quali) / day form (race)
    young_step: float | None = None  # % per-season step for a driver's 2nd/3rd season (None = same as veterans)
    tau_half: float | None = None    # % prior sd of a driver's 2nd-half-of-season change (None = off)
    tau_circ: float | None = None    # % prior sd of a team's car at one circuit, per regulation era (None = off)
    tau_dcirc: float | None = None   # % prior sd of a driver's affinity for one circuit (None = off)
    reset_seasons: tuple = (2022, 2026)   # regulation resets: wide car carry-over


# Tuned by one-step-ahead prediction (fit on races before r, predict r) over
# every 3rd race 2023-26, coordinate search; see CLAUDE.md Step 3 notes.
# Track-specific terms (scripts/tune_pace.py, one-step-ahead): team x circuit x era
# 0.1 helps quali (RMSE 0.3813 -> 0.3778) and race (0.4790 -> 0.4766); driver x
# circuit 0.1 helps race (-> 0.4725 with both) but hurts quali, so race only.
HYPER_Q = Hyper(tau_drift=0.08, sd_carry=0.20, tau_type=0.05, tau_driver_step=0.05, tau_circ=0.10)
HYPER_R = Hyper(tau_drift=0.04, sd_carry=0.35, tau_type=0.05, tau_driver_step=0.20,
                tau_circ=0.10, tau_dcirc=0.10)


# ------------------------------------------------------------------ helpers
def half_round(meta: pd.DataFrame, season: int) -> int:
    """Last round of the first half of a season (schedule known in advance)."""
    return int(meta[meta.season == season]["round"].max()) // 2


def era(season, h) -> int:
    """Regulation era index: seasons from each reset season on share an era."""
    return sum(season >= r for r in sorted(h.reset_seasons))


def circuit_ids(f, team, driver_id, season, rnd):
    """Indices of the track-specific terms for this race's circuit (team x
    circuit x era, driver x circuit) and the variance of the missing ones."""
    h = f.hyper
    ids, v_team, v_drv = [], 0.0, 0.0
    if h.tau_circ is None and h.tau_dcirc is None:
        return ids, v_team, v_drv
    m = f.meta
    c = m[(m.season == season) & (m["round"] == rnd)].circuit_id
    c = c.iloc[0] if len(c) else None
    if h.tau_circ is not None:
        k = ("circ", team, era(season, h), c)
        if k in f.index:
            ids.append(f.index[k])
        else:
            v_team += h.tau_circ ** 2
    if h.tau_dcirc is not None:
        k = ("dcirc", driver_id, c)
        if k in f.index:
            ids.append(f.index[k])
        else:
            v_drv += h.tau_dcirc ** 2
    return ids, v_team, v_drv


def driver_ids(f, driver_id, season, rnd):
    """Parameter indices making up a driver's skill at (season, rnd), plus the
    number of whole seasons since the last estimate (for the step variance)."""
    ds = [k[2] for k in f.index if k[0] == "drv" and k[1] == driver_id and k[2] <= season]
    if not ds:
        return [], None
    last = max(ds)
    ids = [f.index[("drv", driver_id, last)]]
    hk = ("dh", driver_id, last)
    if hk in f.index and (last < season or rnd > half_round(f.meta, season)):
        ids.append(f.index[hk])
    return ids, season - last


def _upto(df, until):
    if until is None:
        return df
    s, r = until
    return df[(df.season < s) | ((df.season == s) & (df["round"] <= r))]


def race_meta(con) -> pd.DataFrame:
    m = pd.read_sql_query("""SELECT r.season, r.round, r.circuit_id, r.race_name, r.date,
                                    COALESCE(t.track_type,'unknown') track_type
                             FROM races r LEFT JOIN track_features t USING(circuit_id)""", con)
    return m


def wet_sessions_of(con, season, rnd) -> set:
    """Wet session names of one event (same rule as wet_sessions)."""
    w = pd.read_sql_query("""
        SELECT session FROM ti_laps WHERE season=? AND round=?
        GROUP BY 1
        HAVING AVG(compound IN ('INTERMEDIATE','WET')) > 0.05
            OR AVG(COALESCE(rainfall,0)) > 0.05""", con, params=(season, rnd))
    return set(w.session)


def wet_sessions(con) -> set:
    w = pd.read_sql_query("""
        SELECT season, round, session FROM ti_laps
        GROUP BY 1,2,3
        HAVING AVG(compound IN ('INTERMEDIATE','WET')) > 0.05
            OR AVG(COALESCE(rainfall,0)) > 0.05""", con)
    return set(map(tuple, w.values))


# ------------------------------------------------------------ observations
def build_quali_obs(con, until=None) -> pd.DataFrame:
    q = pd.read_sql_query("SELECT season, round, driver_id, constructor_id, q1_ms, q2_ms, q3_ms "
                          "FROM qualifying", con)
    q = _upto(q, until)
    wet = wet_sessions(con)
    q = q[[(s, r, "Q") not in wet for s, r in zip(q["season"], q["round"])]]
    long = q.melt(id_vars=["season", "round", "driver_id", "constructor_id"],
                  value_vars=["q1_ms", "q2_ms", "q3_ms"], var_name="segment",
                  value_name="ms").dropna(subset=["ms"])
    long["segment"] = long.segment.str[:2].str.upper()
    long["y"] = 100 * np.log(long.ms / 1000)
    best = long.groupby(["season", "round", "segment"]).y.transform("min")
    long = long[long.y - best <= 100 * np.log(1.07)]
    long["group"] = long.season.astype(str) + "-" + long["round"].astype(str) + "-" + long.segment
    long["var"] = np.nan          # filled from Hyper.sigma in fit()
    long["kind"] = "quali"
    return long[["season", "round", "group", "driver_id", "constructor_id", "y", "var", "kind"]]


# Fuel burn + track evolution, %/lap (negative = later laps faster). Estimated
# by estimate_fuel(): median over full races where it is identifiable (pit
# stops break the lap/tyre-age collinearity). In sprints nobody pits, so tyre
# age moves in lock-step with lap number and the two cannot be separated.
FUEL_PER_LAP = -0.060   # from estimate_fuel(): median of 99 races 2022-26


def clean_race_laps(laps: pd.DataFrame, fuel: float | None = FUEL_PER_LAP,
                    min_gap: float = 2.0) -> pd.DataFrame | None:
    """Clean-air, green-flag, no-pit, dry-tyre laps of one race/sprint, with
    y = 100*ln(lap time) fuel-corrected. Shared by Step 3 (race pace) and
    Step 4 (tyre management). Returns None if too few laps."""
    laps = laps.sort_values(["driver_id", "lap"])
    if len(laps) < 50:
        return None
    # gap to car ahead at the start of this lap = end of previous lap
    end = laps.pivot_table(index="lap", columns="driver_id", values="lap_end_time")
    pos = laps.pivot_table(index="lap", columns="driver_id", values="position")
    gap_rows = []
    for L in pos.index:
        p = pos.loc[L].dropna().sort_values()
        e = end.loc[L, p.index]
        g = e.diff()                                   # time behind car directly ahead
        gap_rows += [(L + 1, d, g[d]) for d in p.index]
    gaps = pd.DataFrame(gap_rows, columns=["lap", "driver_id", "gap_ahead"])
    laps = laps.merge(gaps, on=["lap", "driver_id"], how="left")
    laps["green"] = laps.track_status.fillna("") == "1"
    laps["prev_green"] = laps.groupby("driver_id").green.shift(1).fillna(False).astype(bool)
    ok = ((laps.lap >= 2) & laps.green & laps.prev_green & ~laps.pit
          & laps.lap_time.notna() & laps.compound.isin(["SOFT", "MEDIUM", "HARD"])
          & (laps.gap_ahead.isna() | (laps.gap_ahead >= min_gap)) & laps.tyre_life.notna())
    c = laps[ok].copy()
    if len(c) < 50:
        return None
    c = c[c.lap_time < 1.05 * c.lap_time.median()]
    # a compound run by only 1-2 drivers is collinear with those drivers
    users = c.groupby("compound").driver_id.nunique()
    c = c[c.compound.isin(users[users >= 3].index)]
    c["y"] = 100 * np.log(c.lap_time)
    if fuel is not None:
        c["y"] = c.y - fuel * c.lap          # remove fuel burn / track evolution
    return c


def stage1_race(laps: pd.DataFrame, fuel: float | None = FUEL_PER_LAP) -> pd.DataFrame:
    """Fuel/tyre corrected race pace per driver for one race or sprint.
    fuel=None estimates the fuel slope (used only by estimate_fuel)."""
    c = clean_race_laps(laps, fuel)
    if c is None:
        return pd.DataFrame()
    n = c.groupby("driver_id").size()
    c = c[c.driver_id.isin(n[n >= 5].index)]
    if c.driver_id.nunique() < 6:
        return pd.DataFrame()
    drivers = sorted(c.driver_id.unique())
    comps = sorted(c.compound.unique())
    X = [pd.get_dummies(c.driver_id).reindex(columns=drivers, fill_value=0).astype(float).values]
    if fuel is None:
        X.append(c[["lap"]].values.astype(float))
    for k in comps[1:]:
        X.append((c.compound == k).values[:, None].astype(float))
    for k in comps:
        X.append(((c.compound == k) * c.tyre_life).values[:, None].astype(float))
    X = np.hstack(X)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return pd.DataFrame()                # not identifiable: skip this race
    beta, *_ = np.linalg.lstsq(X, c.y.values, rcond=None)
    resid = c.y.values - X @ beta
    dof = max(len(c) - X.shape[1], 1)
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    nd = len(drivers)
    # inflate se: residuals within a driver's stint are autocorrelated
    se = np.sqrt(np.diag(cov)[:nd]) * 2.0
    deg = dict(zip(comps, beta[-len(comps):]))
    return pd.DataFrame({"driver_id": drivers, "y": beta[:nd], "se": se,
                         "n_laps": n.reindex(drivers).values,
                         "fuel_per_lap": beta[nd] if fuel is None else fuel,
                         "deg_soft": deg.get("SOFT"), "deg_medium": deg.get("MEDIUM"),
                         "deg_hard": deg.get("HARD"), "lap_sd": np.sqrt(s2)})


def _race_laps(con):
    return pd.read_sql_query("""
        SELECT season, round, session, driver_id, lap, lap_time, position, lap_end_time,
               compound, tyre_life, stint, track_status,
               (pit_in_time IS NOT NULL OR pit_out_time IS NOT NULL) AS pit
        FROM ti_laps WHERE session IN ('R','S') AND driver_id IS NOT NULL""", con
    ).assign(pit=lambda d: d.pit.astype(bool))


def estimate_fuel(con) -> float:
    laps = _race_laps(con)
    vals = []
    for _, g in laps[laps.session == "R"].groupby(["season", "round"]):
        st = stage1_race(g, fuel=None)
        if not st.empty:
            vals.append(st.fuel_per_lap.iloc[0])
    return float(np.median(vals)), len(vals)


def build_race_obs(con, until=None) -> pd.DataFrame:
    laps = _upto(_race_laps(con), until)
    teams = pd.read_sql_query("SELECT season, round, session_type, driver_id, constructor_id "
                              "FROM results", con)
    teams["session"] = teams.session_type.map({"race": "R", "sprint": "S"})
    out = []
    for (s, r, sess), g in laps.groupby(["season", "round", "session"]):
        st = stage1_race(g)
        if st.empty:
            continue
        st["season"], st["round"], st["session"] = s, r, sess
        out.append(st)
    obs = pd.concat(out, ignore_index=True)
    obs = obs.merge(teams[["season", "round", "session", "driver_id", "constructor_id"]],
                    on=["season", "round", "session", "driver_id"], how="left")
    obs = obs.dropna(subset=["constructor_id"])
    obs["group"] = obs.season.astype(str) + "-" + obs["round"].astype(str) + "-" + obs.session
    obs["var"] = obs.se ** 2      # day-form variance added in fit()
    obs["kind"] = "race"
    return obs


# --------------------------------------------------------------------- model
@dataclass
class Fit:
    hyper: Hyper
    obs: pd.DataFrame
    index: dict
    mean: np.ndarray
    cov: np.ndarray
    meta: pd.DataFrame
    resid_sd: float = 0.0
    extras: dict = field(default_factory=dict)

    def car(self) -> pd.DataFrame:
        rows = [(k[1], k[2], k[3], self.mean[i], np.sqrt(self.cov[i, i]))
                for k, i in self.index.items() if k[0] == "car"]
        return pd.DataFrame(rows, columns=["team", "season", "round", "est", "sd"])

    def car_type(self) -> pd.DataFrame:
        rows = [(k[1], k[2], k[3], self.mean[i], np.sqrt(self.cov[i, i]))
                for k, i in self.index.items() if k[0] == "type"]
        return pd.DataFrame(rows, columns=["team", "season", "track_type", "est", "sd"])

    def driver(self) -> pd.DataFrame:
        """Driver skill per season: the end-of-season level (incl. the
        second-half change when tau_half is on)."""
        rows = []
        for k, i in self.index.items():
            if k[0] == "drv":
                ids = [i] + ([self.index[("dh",) + k[1:]]] if ("dh",) + k[1:] in self.index else [])
                rows.append((k[1], k[2], self.mean[ids].sum(),
                             np.sqrt(self.cov[np.ix_(ids, ids)].sum())))
        return pd.DataFrame(rows, columns=["driver_id", "season", "est", "sd"])


def fit(obs: pd.DataFrame, meta: pd.DataFrame, h: Hyper = Hyper()) -> Fit:
    obs = obs.copy()
    obs["team"] = obs.constructor_id.map(lineage)
    obs = obs.merge(meta[["season", "round", "track_type", "circuit_id"]], on=["season", "round"], how="left")
    rounds = meta.set_index(["season", "round"]).sort_index()

    # ---- variable index
    idx = {}
    def var(key):
        if key not in idx:
            idx[key] = len(idx)
        return idx[key]
    for g in obs.group.unique():
        var(("grp", g))
    team_seasons = obs.groupby(["team", "season"])["round"].agg(["min", "max"])
    for (t, s), mm in team_seasons.iterrows():
        season_rounds = [r for (ss, r) in rounds.index if ss == s and mm["min"] <= r <= mm["max"]]
        for r in season_rounds:
            var(("car", t, s, r))
    for (t, s, k) in obs[["team", "season", "track_type"]].drop_duplicates().itertuples(index=False):
        var(("type", t, s, k))
    for (d, s) in obs[["driver_id", "season"]].drop_duplicates().itertuples(index=False):
        var(("drv", d, s))
    if h.tau_half is not None:
        halves = {s: half_round(meta, s) for s in obs.season.unique()}
        obs["second"] = [r > halves[s] for s, r in zip(obs.season, obs["round"])]
        for (d, s) in obs.loc[obs.second, ["driver_id", "season"]].drop_duplicates().itertuples(index=False):
            var(("dh", d, s))
    else:
        obs["second"] = False
    if h.tau_circ is not None:
        obs["era"] = [era(x, h) for x in obs.season]
        for (t, e, c) in obs[["team", "era", "circuit_id"]].drop_duplicates().itertuples(index=False):
            var(("circ", t, e, c))
    if h.tau_dcirc is not None:
        for (d, c) in obs[["driver_id", "circuit_id"]].drop_duplicates().itertuples(index=False):
            var(("dcirc", d, c))
    n = len(idx)

    # ---- prior precision
    P = np.zeros((n, n))
    def rw(i, j, sd):            # (x_i - x_j)^2 / sd^2
        w = 1 / sd ** 2
        P[i, i] += w; P[j, j] += w; P[i, j] -= w; P[j, i] -= w
    def point(i, sd):
        P[i, i] += 1 / sd ** 2
    for k, i in idx.items():
        if k[0] == "grp":
            point(i, 100.0)                          # ~flat
    for (t, s), mm in team_seasons.iterrows():
        rs = sorted(r for (kk, tt, ss, r) in [k for k in idx if k[0] == "car"]
                    if tt == t and ss == s)
        for a, b in zip(rs[:-1], rs[1:]):
            rw(idx[("car", t, s, b)], idx[("car", t, s, a)], h.tau_drift * np.sqrt(b - a))
        first = idx[("car", t, s, rs[0])]
        prev = [k for k in idx if k[0] == "car" and k[1] == t and k[2] == s - 1]
        if prev:
            last = max(prev, key=lambda k: k[3])
            rw(first, idx[last], h.sd_carry_reset if s in h.reset_seasons else h.sd_carry)
        else:
            point(first, h.sd_new)
    for k, i in idx.items():
        if k[0] == "type":
            point(i, h.tau_type)
    for k, i in idx.items():
        if k[0] == "drv":
            prev = ("drv", k[1], k[2] - 1)
            earlier = [kk for kk in idx if kk[0] == "drv" and kk[1] == k[1] and kk[2] < k[2]]
            if earlier:
                last = max(earlier, key=lambda kk: kk[2])
                first = min(kk[2] for kk in earlier)
                young = (h.young_step is not None and first >= YOUNG_FROM
                         and k[2] - first <= 2)
                step = h.young_step if young else h.tau_driver_step
                lh = ("dh",) + last[1:]
                if lh in idx:          # continue from last season's end-of-season level
                    v = np.zeros(n); v[i] = 1; v[idx[last]] = -1; v[idx[lh]] = -1
                    P += np.outer(v, v) / (step * np.sqrt(k[2] - last[2])) ** 2
                else:
                    rw(i, idx[last], step * np.sqrt(k[2] - last[2]))
            else:
                point(i, h.tau_driver)
        elif k[0] == "dh":
            point(i, h.tau_half)
        elif k[0] == "circ":
            point(i, h.tau_circ)
        elif k[0] == "dcirc":
            point(i, h.tau_dcirc)

    # ---- design
    m = len(obs)
    rows = np.repeat(np.arange(m), 4)
    cols = np.empty(4 * m, dtype=int)
    for j, o in enumerate(obs.itertuples(index=False)):
        cols[4 * j:4 * j + 4] = (idx[("grp", o.group)], idx[("car", o.team, o.season, o.round)],
                                 idx[("type", o.team, o.season, o.track_type)],
                                 idx[("drv", o.driver_id, o.season)])
    X = np.zeros((m, n))
    X[rows, cols] = 1.0
    for j, o in enumerate(obs.itertuples(index=False)):
        if o.second:
            X[j, idx[("dh", o.driver_id, o.season)]] = 1.0
        if h.tau_circ is not None:
            X[j, idx[("circ", o.team, o.era, o.circuit_id)]] = 1.0
        if h.tau_dcirc is not None:
            X[j, idx[("dcirc", o.driver_id, o.circuit_id)]] = 1.0
    v = obs["var"].fillna(0).values + h.sigma ** 2
    W = 1 / v
    A = P + (X * W[:, None]).T @ X
    b = (X * W[:, None]).T @ obs.y.values
    cov = np.linalg.inv(A)
    mean = cov @ b
    resid = obs.y.values - X @ mean
    f = Fit(h, obs.assign(resid=resid, fitted=X @ mean), idx, mean, cov, meta,
            resid_sd=float(np.std(resid)))
    return f


def fit_trimmed(obs, meta, h=Hyper(), k=3.0) -> Fit:
    """Fit, drop |resid| > k*sd (crashes, traffic, mistakes), refit."""
    f = fit(obs, meta, h)
    keep = np.abs(f.obs.resid.values) <= k * f.resid_sd
    f2 = fit(obs[keep], meta, h)
    f2.extras["trimmed"] = int((~keep).sum())
    return f2


# ------------------------------------------------------------------ reports
TEAM_NAMES = {"red_bull": "Red Bull", "ferrari": "Ferrari", "mercedes": "Mercedes",
              "mclaren": "McLaren", "alpine": "Alpine/Renault",
              "aston_martin": "Aston Martin/Racing Point", "williams": "Williams",
              "haas": "Haas", "rb": "RB/AlphaTauri/Toro Rosso",
              "sauber": "Sauber/Alfa/Audi", "cadillac": "Cadillac"}


def car_table(f: Fit, season: int, rnd: int | None = None) -> pd.DataFrame:
    """Car pace relative to field average at that round; + = faster (%)."""
    c = f.car()
    c = c[c.season == season]
    rnd = rnd or c["round"].max()
    c = c[c["round"] == rnd].copy()
    c["pace"] = -(c.est - c.est.mean())
    return c.sort_values("pace", ascending=False)


def driver_table(f: Fit, season: int, min_obs: int = 5) -> pd.DataFrame:
    d = f.driver()
    d = d[d.season == season].copy()
    nobs = f.obs[f.obs.season == season].groupby("driver_id").size()
    d["n_obs"] = d.driver_id.map(nobs).fillna(0).astype(int)
    d = d[d.n_obs >= min_obs]
    d["skill"] = -(d.est - d.est.mean())
    return d.sort_values("skill", ascending=False)


# --------------------------------------------------------------- prediction
def field_car_ids(f: Fit, season: int, rnd: int, car_keys: dict = None) -> list:
    """Parameter indices of every current team's latest car state up to
    (season, rnd). A brand-new team's car is predicted as the average of these
    (the overall car level is not pinned to 0 in the fit - it drifts with the
    event effects - so 0 is NOT an average car; in 2026 it was ~4.8% faster
    than the field and made the new Cadillac favourite before it had data)."""
    if car_keys is None:
        car_keys = {}
        for k in f.index:
            if k[0] == "car":
                car_keys.setdefault(k[1], []).append(k)
    ids = []
    for team, ks in car_keys.items():
        ks = [k for k in ks if (k[2], k[3]) <= (season, rnd)]
        if ks:
            last = max(ks, key=lambda k: (k[2], k[3]))
            if last[2] >= season - 1:
                ids.append(f.index[last])
    return ids


def predict(f: Fit, rows: pd.DataFrame) -> pd.DataFrame:
    """Predict pace (relative, % - lower = faster) and its sd for upcoming
    (season, round, driver_id, constructor_id) rows, using only what the fit
    knows. Random-walk logic: a car's latest known state carries forward
    (plus drift/carry variance); unknown type effects are 0; a driver's
    latest season carries forward. The race/segment effect is unknown, so
    only differences between drivers at the same event are meaningful."""
    h = f.hyper
    car_keys = {}
    for k in f.index:
        if k[0] == "car":
            car_keys.setdefault(k[1], []).append(k)
    drv_keys = {}
    for k in f.index:
        if k[0] == "drv":
            drv_keys.setdefault(k[1], []).append(k)
    meta = f.meta.set_index(["season", "round"])
    out = []
    for r in rows.itertuples(index=False):
        team = lineage(r.constructor_id)
        ttype = meta.track_type.get((r.season, r.round), "unknown")
        mean, var, ids = 0.0, 0.0, []
        ks = [k for k in car_keys.get(team, []) if (k[2], k[3]) <= (r.season, r.round)]
        if ks:
            last = max(ks, key=lambda k: (k[2], k[3]))
            ids.append(f.index[last])
            if last[2] == r.season:
                var += h.tau_drift ** 2 * max(r.round - last[3], 0)
            else:
                var += (h.sd_carry_reset if r.season in h.reset_seasons else h.sd_carry) ** 2
        else:
            var += h.sd_new ** 2
            fid = field_car_ids(f, r.season, r.round, car_keys)
            mean += float(np.mean(f.mean[fid])) if fid else 0.0
        tk = ("type", team, r.season, ttype)
        if tk in f.index:
            ids.append(f.index[tk])
        else:
            var += h.tau_type ** 2
        cids, cv_t, cv_d = circuit_ids(f, team, r.driver_id, r.season, r.round)
        ids += cids
        var += cv_t + cv_d
        ds = [k for k in drv_keys.get(r.driver_id, []) if k[2] <= r.season]
        if ds:
            last = max(ds, key=lambda k: k[2])
            ids += driver_ids(f, r.driver_id, r.season, r.round)[0]
            first = min(k[2] for k in drv_keys[r.driver_id])
            young = (h.young_step is not None and first >= YOUNG_FROM
                     and r.season - first <= 2)
            var += (h.young_step if young else h.tau_driver_step) ** 2 * (r.season - last[2])
        else:
            var += h.tau_driver ** 2
        ids = np.array(ids, dtype=int)
        mean += f.mean[ids].sum() if len(ids) else 0.0
        var += f.cov[np.ix_(ids, ids)].sum() if len(ids) else 0.0
        out.append((mean, np.sqrt(var)))
    res = rows.copy()
    res["pred"], res["pred_sd"] = zip(*out) if out else ([], [])
    return res


# --------------------------------------------------------------------- main
def fit_all(con, until=None):
    meta = race_meta(con)
    fq = fit_trimmed(build_quali_obs(con, until), meta, HYPER_Q)
    fr = fit_trimmed(build_race_obs(con, until), meta, HYPER_R)
    return fq, fr


def save_tables(con, fq: Fit, fr: Fit):
    cars, types, drivers = [], [], []
    for kind, f in (("quali", fq), ("race", fr)):
        c = f.car()
        c["pace"] = -(c.est - c.groupby(["season", "round"]).est.transform("mean"))
        cars.append(c.assign(kind=kind))
        types.append(f.car_type().assign(kind=kind, pace=lambda d: -d.est))
        d = f.driver()
        nobs = f.obs.groupby(["driver_id", "season"]).size().rename("n_obs").reset_index()
        d = d.merge(nobs, on=["driver_id", "season"], how="left")
        d["skill"] = -(d.est - d.groupby("season").est.transform("mean"))
        drivers.append(d.assign(kind=kind))
    pd.concat(cars).to_sql("car_strength", con, if_exists="replace", index=False)
    pd.concat(types).to_sql("car_type_effect", con, if_exists="replace", index=False)
    pd.concat(drivers).to_sql("driver_pace", con, if_exists="replace", index=False)


def main():
    con = connect()
    fq, fr = fit_all(con)
    for kind, f in (("quali", fq), ("race", fr)):
        print(f"{kind}: {len(f.obs)} obs, {len(f.index)} parameters, residual sd "
              f"{f.resid_sd:.3f}%, trimmed {f.extras['trimmed']} outliers")
    save_tables(con, fq, fr)
    return fq, fr


if __name__ == "__main__":
    main()
