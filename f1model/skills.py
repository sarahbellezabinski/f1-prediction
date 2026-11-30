"""Step 4: per-driver skill estimates (before conversion to 50-99 ratings).

Every function returns one row per driver with
    est       higher = better (units differ per skill)
    sd        posterior standard deviation of est
    prior_sd  sd of the shrinkage prior (used for the confidence label)
    n         amount of evidence (races, stints, opportunities, ...)
Skills are relative to the car: either via teammate comparisons or via an
explicit team-season (car) term. Shrinkage comes from Gaussian / logistic /
gamma priors so small samples stay near average. Evidence is weighted by
recency: weight 0.5 ** ((ref_season - season) / HALF_LIFE).

`until=(season, round)` restricts every skill to data up to that race so
the backtest (Step 6) can rebuild cards without leakage.
"""
import re

import numpy as np
import pandas as pd

from f1model import pace as P
from f1model.db import connect

HALF_LIFE = 2.0     # seasons


def _upto(df, until):
    return P._upto(df, until)


def decay(season, ref):
    return 0.5 ** ((ref - np.asarray(season)) / HALF_LIFE)


def gauss_effects(df, y, var, fe=(), re=None, num=(), weight=None):
    """Weighted Gaussian linear model y ~ FE (flat) + RE (N(0, tau^2)) + numeric.
    Returns {re_col: DataFrame(level, mean, sd)}, coefficients of numerics."""
    re = re or {}
    blocks, names, prec = [], [], []
    for col in fe:
        d = pd.get_dummies(df[col].astype(str), prefix=col, prefix_sep="=")
        blocks.append(d.values.astype(float)); names += list(d.columns)
        prec += [1e-6] * d.shape[1]
    for col in num:
        blocks.append(df[[col]].values.astype(float)); names.append(col); prec.append(1e-6)
    for col, tau in re.items():
        d = pd.get_dummies(df[col].astype(str), prefix=col, prefix_sep="=")
        blocks.append(d.values.astype(float)); names += list(d.columns)
        prec += [1 / tau ** 2] * d.shape[1]
    X = np.hstack(blocks)
    w = (np.ones(len(df)) if weight is None else np.asarray(weight)) / np.asarray(var)
    A = (X * w[:, None]).T @ X + np.diag(prec)
    cov = np.linalg.inv(A)
    beta = cov @ ((X * w[:, None]).T @ np.asarray(y))
    sd = np.sqrt(np.diag(cov))
    out = {}
    for col in re:
        ix = [i for i, n in enumerate(names) if n.startswith(col + "=")]
        out[col] = pd.DataFrame({"level": [names[i].split("=", 1)[1] for i in ix],
                                 "mean": beta[ix], "sd": sd[ix]})
    coefs = {n: beta[i] for i, n in enumerate(names) if n in num}
    resid = np.asarray(y) - X @ beta
    return out, coefs, resid


def _teams(con):
    t = pd.read_sql_query("SELECT season, round, session_type, driver_id, constructor_id "
                          "FROM results", con)
    t["session"] = t.session_type.map({"race": "R", "sprint": "S"})
    t["team"] = t.constructor_id.map(P.lineage)
    return t


# ------------------------------------------------------------ pace (Step 3)
def pace_skill(con, kind):
    """Driver pace from the Step 3 model: latest season estimate."""
    d = pd.read_sql_query("SELECT * FROM driver_pace WHERE kind=?", con, params=(kind,))
    n = d.groupby("driver_id").n_obs.sum()
    d = d.sort_values("season").groupby("driver_id").tail(1)
    hyper = P.HYPER_Q if kind == "quali" else P.HYPER_R
    return pd.DataFrame({"driver_id": d.driver_id, "est": d.skill, "sd": d.sd,
                         "prior_sd": hyper.tau_driver, "n": d.driver_id.map(n).values,
                         "last_season": d.season})


# ---------------------------------------------------------- tyre management
TYRE_PRACTICE = False      # simulator default: race stints only (cached contexts use this)
TYRE_RACE_WEIGHT = 1.0
# Driver card: practice long runs + race stints at 1/10 weight (scripts/tune_tyres.py,
# walk-forward 2023-26): split-half reliability 0.68 -> 0.80, predictive R^2 alone
# 0.023 -> 0.027. Practice-only predicted best (0.050) but reliability 0.56 and its
# edge over this mix was not conclusive (bootstrap P 0.81).
CARD_TYRE = dict(practice=True, race_weight=0.1)


def _stint_slopes(c, min_laps, min_span):
    rows = []
    for (drv, stint, comp), st in c.groupby(["driver_id", "stint", "compound"]):
        if len(st) < min_laps or st.tyre_life.max() - st.tyre_life.min() < min_span:
            continue
        x = st.tyre_life.values - st.tyre_life.mean()
        b = (x @ (st.y.values - st.y.mean())) / (x @ x)
        res = st.y.values - st.y.mean() - b * x
        se = np.sqrt(res @ res / (len(st) - 2) / (x @ x)) * 1.5   # autocorrelation
        rows.append((drv, comp, b, se, len(st)))
    return rows


def practice_long_runs(con, until=None, min_laps=6):
    """Long runs from FP1-3: dry-compound stints of consecutive push laps
    (within 107% of the stint median, no pit in/out, not deleted),
    y = 100*ln(lap time) fuel-corrected by laps run in the stint."""
    l = _upto(pd.read_sql_query("""SELECT season, round, session, driver_id, lap, lap_time,
            compound, tyre_life, stint, track_status, COALESCE(deleted,0) deleted,
            (pit_in_time IS NOT NULL OR pit_out_time IS NOT NULL) pit
        FROM ti_laps WHERE session IN ('FP1','FP2','FP3') AND driver_id IS NOT NULL
          AND lap_time IS NOT NULL AND compound IN ('SOFT','MEDIUM','HARD')""", con), until)
    wet = P.wet_sessions(con)
    l = l[[(s_, r_, x) not in wet for s_, r_, x in zip(l.season, l["round"], l.session)]]
    l = l[(l.pit == 0) & (l.deleted == 0) & (l.track_status.fillna("1") == "1") & l.tyre_life.notna()]
    med = l.groupby(["season", "round", "session", "driver_id", "stint"]).lap_time.transform("median")
    l = l[l.lap_time < 1.07 * med]
    n = l.groupby(["season", "round", "session", "driver_id", "stint"]).lap.transform("size")
    l = l[n >= min_laps].sort_values(["season", "round", "session", "driver_id", "lap"]).copy()
    l["k"] = l.groupby(["season", "round", "session", "driver_id", "stint"]).cumcount()
    l["y"] = 100 * np.log(l.lap_time) - P.FUEL_PER_LAP * l.k
    return l


def tyre_obs(con, until=None, min_laps=8, min_span=6, practice=None, race=True, race_weight=None):
    """Per-stint degradation slopes (%/lap of tyre age) with their noise."""
    practice = TYRE_PRACTICE if practice is None else practice
    teams = _teams(con)
    rows = []
    if race:
        laps = _upto(P._race_laps(con), until)
        laps = laps[laps.session == "R"]
        for (s, r), g in laps.groupby(["season", "round"]):
            c = P.clean_race_laps(g, min_gap=1.5)
            if c is None:
                continue
            rows += [(s, r, "R", *x) for x in _stint_slopes(c, min_laps, min_span)]
    if practice:
        fp = practice_long_runs(con, until)
        for (s, r, sess), g in fp.groupby(["season", "round", "session"]):
            rows += [(s, r, sess, *x) for x in _stint_slopes(g, 6, 5)]
    obs = pd.DataFrame(rows, columns=["season", "round", "session", "driver_id", "compound", "slope", "se", "n"])
    tm = teams[teams.session == "R"][["season", "round", "driver_id", "team"]]
    obs = obs.merge(tm, on=["season", "round", "driver_id"], how="left").dropna(subset=["team"])
    obs["grp"] = (obs.season.astype(str) + "-" + obs["round"].astype(str) + "-" + obs.session
                  + "-" + obs.compound)
    obs["car"] = obs.team + "-" + obs.season.astype(str)
    obs = obs[obs.slope.abs() < 0.5].copy()                # broken stints
    rw = TYRE_RACE_WEIGHT if race_weight is None else race_weight
    if rw != 1.0:                                          # race stints count less (traffic, strategy)
        obs.loc[obs.session == "R", "se"] = obs.loc[obs.session == "R", "se"] / np.sqrt(rw)
    return obs


def tyre_fit(obs, tau_d=0.015, tau_c=0.03):
    ref = obs.season.max()
    s0 = 0.03
    for _ in range(2):                                     # estimate extra noise s0
        eff, _, resid = gauss_effects(obs, obs.slope, obs.se ** 2 + s0 ** 2, fe=["grp"],
                                      re={"car": tau_c, "driver_id": tau_d},
                                      weight=decay(obs.season, ref))
        s0 = float(np.sqrt(max(np.var(resid) - np.mean(obs.se ** 2), 1e-4)))
    d = eff["driver_id"]
    n = obs.groupby("driver_id").size()
    return pd.DataFrame({"driver_id": d.level, "est": -d["mean"], "sd": d.sd, "prior_sd": tau_d,
                         "n": d.level.map(n).values})


def tyre_skill(con, until=None, min_laps=8, min_span=6, practice=None):
    """Degradation slope (%/lap of tyre age) per stint, vs the car via a
    team-season term and vs the conditions via a race x session x compound
    term; optionally with practice long runs as extra stints."""
    obs = tyre_obs(con, until, min_laps, min_span, practice)
    return tyre_fit(obs), obs


# ---------------------------------------------------------- attack/defence
TAU_DRIVER_BATTLE = 0.3   # log-odds; grouped 4-fold CV optimum 0.2-0.35 (CLAUDE.md Step 4)
TAU_CAR_BATTLE = 0.5


def battle_skills(con, until=None, tau_driver=TAU_DRIVER_BATTLE, opp=None, holdout=None):
    """Logistic pass model with attacker and defender driver effects."""
    from f1model import overtaking as O
    from sklearn.linear_model import LogisticRegression
    if opp is None:
        laps = _upto(O.load_laps(con, min_season=2018), until)
        # battles checked at all three timing lines per lap (3x the data of
        # finish-line-only; split-half reliability see CLAUDE.md Step 4)
        opp = O.sector_opportunities(laps).dropna(subset=["attacker_id", "defender_id"])
    if "sector" in opp:
        # track effect per track segment (straights vs twisty sectors differ)
        opp = opp.assign(circuit_id=opp.circuit_id + "#" + opp.sector.astype(str))
    opp["pace_delta"] = opp.pace_delta.fillna(0)
    opp["tyre_delta"] = opp.tyre_delta.fillna(0)
    # car terms (team x season) for both cars: straight-line speed, energy
    # deployment, DRS efficiency etc. belong to the car, not the driver
    teams = _teams(con)[["season", "round", "session", "driver_id", "team"]]
    for role in ("attacker", "defender"):
        opp = opp.merge(teams.rename(columns={"driver_id": f"{role}_id", "team": f"{role}_team"}),
                        on=["season", "round", "session", f"{role}_id"], how="left")
        opp[f"{role}_car"] = opp[f"{role}_team"].fillna("unknown") + "-" + opp.season.astype(str)
    circuits = sorted(opp.circuit_id.unique()); seasons = sorted(opp.season.unique())
    X = O.design(opp, circuits, seasons)
    A = pd.get_dummies(opp.attacker_id, prefix="att").astype(float)
    D = pd.get_dummies(opp.defender_id, prefix="def").astype(float)
    CA = pd.get_dummies(opp.attacker_car, prefix="acar").astype(float)
    CD = pd.get_dummies(opp.defender_car, prefix="dcar").astype(float)
    # Priors via column scaling with C=1 (sklearn penalty 0.5*w^2 => w ~ N(0,1)):
    # a column scaled by k gives its effect a N(0, k^2) prior.
    # X (track, season, gap, pace, tyre terms) gets a wide N(0, 5^2) prior
    XX = pd.concat([X * 5.0, A * tau_driver, D * tau_driver,
                    CA * TAU_CAR_BATTLE, CD * TAU_CAR_BATTLE], axis=1)
    w = decay(opp.season, opp.season.max())
    if holdout is not None:               # cross-validation: fit without held-out rows
        ho = np.asarray(holdout)
        m = LogisticRegression(C=1.0, max_iter=5000).fit(XX[~ho], opp.passed[~ho],
                                                         sample_weight=w[~ho])
        return m.predict_proba(XX[ho])[:, 1]
    m = LogisticRegression(C=1.0, max_iter=5000).fit(XX, opp.passed, sample_weight=w)
    p = m.predict_proba(XX)[:, 1]
    Xv = XX.values
    H = np.eye(Xv.shape[1]) + (Xv * (w * p * (1 - p))[:, None]).T @ Xv   # Laplace
    cov = np.linalg.inv(H)
    coef = pd.Series(m.coef_[0], index=XX.columns)
    sd = pd.Series(np.sqrt(np.diag(cov)), index=XX.columns)
    out = {}
    for name, pref, sign, col in (("attack", "att_", 1, "attacker_id"),
                                  ("defence", "def_", -1, "defender_id")):
        cols = [c for c in XX.columns if c.startswith(pref)]
        n = opp.groupby(col).size()
        ids = [c[len(pref):] for c in cols]
        out[name] = pd.DataFrame({"driver_id": ids,
                                  "est": sign * tau_driver * coef[cols].values,
                                  "sd": tau_driver * sd[cols].values, "prior_sd": tau_driver,
                                  "n": [n.get(i, 0) for i in ids]})
    return out, opp


# --------------------------------------------------------------------- wet
def wet_skill(con, until=None, tau=0.3, s0=0.35, relative=True):
    """relative=True (simulator): wet gap to teammate minus the usual dry gap,
    i.e. how much MORE a driver gains in the rain (added to dry pace when it
    rains). relative=False (driver card): wet pace vs teammate itself, chained
    through teammates like dry pace ("how good are they in the wet"), prior
    sd 0.4% like the driver-pace spread."""
    if not relative:
        tau = 0.4
    dp = pd.read_sql_query("SELECT driver_id, season, kind, est FROM driver_pace", con)
    dry = {(r.driver_id, r.season, r.kind): r.est for r in dp.itertuples()}
    def dry_of(d, s, kind):
        for ss in range(s, s - 4, -1):
            if (d, ss, kind) in dry:
                return dry[(d, ss, kind)]
        return None
    wet = P.wet_sessions(con)
    obs = []
    # qualifying: last segment both teammates set a time in
    q = _upto(pd.read_sql_query("SELECT * FROM qualifying", con), until)
    q = q[[(s, r, "Q") in wet for s, r in zip(q.season, q["round"])]]
    q["team"] = q.constructor_id.map(P.lineage)
    for (s, r, t), g in q.groupby(["season", "round", "team"]):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        for seg in ("q3_ms", "q2_ms", "q1_ms"):
            if pd.notna(a[seg]) and pd.notna(b[seg]):
                da, db = dry_of(a.driver_id, s, "quali"), dry_of(b.driver_id, s, "quali")
                if relative and (da is None or db is None):
                    break
                diff = 100 * np.log(a[seg] / b[seg]) - ((da - db) if relative else 0.0)
                if abs(diff) < 3:
                    obs.append((s, r, "Q", a.driver_id, b.driver_id, diff, 0.25 ** 2))
                break
    # races: laps on inters/wets, same lap, teammates
    laps = _upto(pd.read_sql_query("""
        SELECT season, round, session, driver_id, lap, lap_time, track_status,
               (pit_in_time IS NOT NULL OR pit_out_time IS NOT NULL) pit
        FROM ti_laps WHERE session IN ('R','S') AND compound IN ('INTERMEDIATE','WET')
          AND lap >= 2 AND lap_time IS NOT NULL AND driver_id IS NOT NULL""", con), until)
    laps = laps[(laps.track_status == "1") & (laps.pit == 0)]
    teams = _teams(con)
    laps = laps.merge(teams[["season", "round", "session", "driver_id", "team"]],
                      on=["season", "round", "session", "driver_id"])
    laps["y"] = 100 * np.log(laps.lap_time)
    med = laps.groupby(["season", "round", "session", "lap"]).y.transform("median")
    laps = laps[laps.y - med < 100 * np.log(1.08)]
    for (s, r, sess, t), g in laps.groupby(["season", "round", "session", "team"]):
        pv = g.pivot_table(index="lap", columns="driver_id", values="y").dropna()
        if pv.shape[1] != 2 or len(pv) < 4:
            continue
        a, b = pv.columns
        dd = (pv[a] - pv[b]).values
        da, db = dry_of(a, s, "race"), dry_of(b, s, "race")
        if relative and (da is None or db is None):
            continue
        mad = 1.4826 * np.median(np.abs(dd - np.median(dd)))
        obs.append((s, r, sess, a, b, np.median(dd) - ((da - db) if relative else 0.0),
                    max(mad, 0.3) ** 2 / len(dd) * 3))
    obs = pd.DataFrame(obs, columns=["season", "round", "session", "a", "b", "d", "var"])
    drivers = sorted(set(obs.a) | set(obs.b))
    ix = {d: i for i, d in enumerate(drivers)}
    X = np.zeros((len(obs), len(drivers)))
    X[np.arange(len(obs)), obs.a.map(ix)] = 1
    X[np.arange(len(obs)), obs.b.map(ix)] = -1
    w = decay(obs.season, obs.season.max()) / (obs["var"].values + s0 ** 2)
    Aa = (X * w[:, None]).T @ X + np.eye(len(drivers)) / tau ** 2
    cov = np.linalg.inv(Aa)
    beta = cov @ ((X * w[:, None]).T @ obs.d.values)
    n = pd.concat([obs.a, obs.b]).value_counts()
    return pd.DataFrame({"driver_id": drivers, "est": -beta, "sd": np.sqrt(np.diag(cov)),
                         "prior_sd": tau, "n": [n.get(d, 0) for d in drivers]}), obs


# --------------------------------------------------------------- awareness
AWARENESS_REASONS = re.compile(
    r"CAUSING A COLLISION|FORCING ANOTHER DRIVER OFF|MORE THAN ONE CHANGE OF DIRECTION|"
    r"DRIVING ERRATICALLY|ERRATIC|UNSAFE REJOIN|DANGEROUS|WEAVING|YELLOW FLAG|"
    r"SAFETY CAR INFRINGEMENT|OVERTAKING WHILE THE SAFETY CAR|OVERTAKING UNDER")
CRASH_STATUS = {"Accident", "Collision", "Collision damage", "Spun off", "Damage",
                "Debris", "Fatal accident"}


def crash_probabilities(con, until=None):
    """P(crash) for every DNF. Known for specific statuses (mostly 2018-22);
    for generic 'Retired' (2023+) a classifier trained on known DNFs."""
    from sklearn.linear_model import LogisticRegression
    d = _upto(pd.read_sql_query("""SELECT season, round, session_type, driver_id, number, laps, status
        FROM results WHERE status NOT IN ('Finished','Lapped','Did not start','Disqualified',
        'Withdrew','Did not qualify','Excluded') AND status NOT LIKE '+%'""", con), until)
    d["session"] = d.session_type.map({"race": "R", "sprint": "S"})
    rcm = pd.read_sql_query("SELECT season, round, session, lap, message FROM ti_rcm "
                            "WHERE session IN ('R','S')", con)
    laps = pd.read_sql_query("""SELECT season, round, session, driver_id, lap, track_status,
        pit_in_time IS NOT NULL pin FROM ti_laps WHERE session IN ('R','S')""", con)
    g_rcm = dict(tuple(rcm.groupby(["season", "round", "session"])))
    g_laps = dict(tuple(laps.groupby(["season", "round", "session", "driver_id"])))
    feats = []
    for r in d.itertuples():
        L = r.laps + 1
        msgs = g_rcm.get((r.season, r.round, r.session))
        near = (msgs[msgs.lap.between(L - 1, L + 1)].message.fillna("")
                if msgs is not None else pd.Series(dtype=str))
        car = re.escape(f"CAR {r.number} (")
        named = near[near.str.contains(car)]
        lp = g_laps.get((r.season, r.round, r.session, r.driver_id))
        tail = lp.sort_values("lap").tail(2) if lp is not None else None
        st = "".join(tail.track_status.fillna("").astype(str)) if tail is not None else ""
        total = lp.lap.max() if lp is not None and len(lp) else L
        feats.append(dict(
            early=int(r.laps <= 1), frac=r.laps / max(total, 1), named=int(len(named) > 0),
            named_incident=int(named.str.contains("INCIDENT|STOPPED|COLLISION|CRASH|SPUN").any()),
            sc=int(near.str.contains("SAFETY CAR DEPLOYED|VSC DEPLOYED").any()),
            red=int(near.str.contains("RED FLAG").any()),
            yellow=int(near.str.contains("YELLOW").any()),
            st_sc=int(any(ch in st for ch in "456")), st_yel=int("2" in st),
            pit_retire=int(tail.pin.max()) if tail is not None and len(tail) else 0))
    F = pd.DataFrame(feats, index=d.index)
    known = d.status != "Retired"
    y = d.status.isin(CRASH_STATUS).astype(int)
    m = LogisticRegression(max_iter=1000).fit(F[known], y[known])
    d["p_crash"] = np.where(known, y, m.predict_proba(F)[:, 1])
    return d


def awareness_skill(con, until=None, prior_a=4.0):
    """At-fault incident rate per km relative to the season average, with a
    Gamma(a, a) prior on the driver's rate ratio (mean 1)."""
    res = _upto(pd.read_sql_query("""SELECT r.season, r.round, r.session_type, r.driver_id,
        r.number, r.laps, COALESCE(t.lap_length_m, 5000) len
        FROM results r JOIN races USING(season, round)
        LEFT JOIN track_features t USING(circuit_id)""", con), until)
    res["km"] = res.laps * res.len / 1000
    rcm = _upto(pd.read_sql_query("""SELECT season, round, session, lap, message FROM ti_rcm
        WHERE session IN ('R','S') AND message LIKE '%PENALTY FOR CAR%'
          AND message NOT LIKE '%SERVED%'""", con), until)
    rcm = rcm[rcm.message.str.contains(AWARENESS_REASONS)]
    rcm["number"] = rcm.message.str.extract(r"PENALTY FOR CAR (\d+)")[0]
    rcm["reason"] = rcm.message.str.extract(r" - ([A-Z ,]+)")[0]
    rcm = rcm.drop_duplicates(["season", "round", "session", "number", "reason", "lap"])
    num = res[["season", "round", "session_type", "number", "driver_id"]].copy()
    num["session"] = num.session_type.map({"race": "R", "sprint": "S"})
    pen = rcm.merge(num, on=["season", "round", "session", "number"], how="inner")
    crashes = crash_probabilities(con, until)
    ev = pd.concat([pen[["season", "driver_id"]].assign(e=1.0),
                    crashes[["season", "driver_id"]].assign(e=0.5 * crashes.p_crash.values)])
    ev_s = ev.groupby(["driver_id", "season"]).e.sum()
    km_s = res.groupby(["driver_id", "season"]).km.sum()
    tab = pd.DataFrame({"km": km_s, "events": ev_s}).fillna(0).reset_index()
    rate = tab.groupby("season").events.sum() / tab.groupby("season").km.sum()
    tab["w"] = decay(tab.season, tab.season.max())
    tab["E"] = tab.w * tab.km * tab.season.map(rate)
    tab["O"] = tab.w * tab.events
    g = tab.groupby("driver_id")[["O", "E", "km", "events"]].sum()
    theta = (g.O + prior_a) / (g.E + prior_a)
    sd = np.sqrt(g.O + prior_a) / (g.E + prior_a)
    out = pd.DataFrame({"driver_id": g.index, "est": -theta.values, "sd": sd.values,
                        "prior_sd": 1 / np.sqrt(prior_a), "n": g.events.round(1).values,
                        "per_1000km": (1000 * g.events / g.km).values})
    return out, pen, crashes


# --------------------------------------------------------------- race craft
def racecraft_skill(con, until=None, tau=0.6):
    """Positions gained on lap 1 vs grid slot and car race pace."""
    res = _upto(pd.read_sql_query("""SELECT season, round, session_type, driver_id,
        constructor_id, grid FROM results WHERE grid > 0""", con), until)
    res["session"] = res.session_type.map({"race": "R", "sprint": "S"})
    l1 = pd.read_sql_query("""SELECT season, round, session, driver_id, position p1
        FROM ti_laps WHERE lap=1 AND position IS NOT NULL AND session IN ('R','S')""", con)
    df = res.merge(l1, on=["season", "round", "session", "driver_id"])
    df["gain"] = (df.grid - df.p1).clip(-10, 10)
    df["team"] = df.constructor_id.map(P.lineage)
    cars = pd.read_sql_query("SELECT team, season, round, pace FROM car_strength WHERE kind='race'", con)
    df = df.merge(cars, on=["team", "season", "round"], how="left")
    df["pace"] = df.pace.fillna(0)
    df["grid_slot"] = df.grid.clip(upper=20)
    df["race"] = df.season.astype(str) + "-" + df["round"].astype(str) + df.session
    s0 = 2.0
    for _ in range(2):
        eff, coefs, resid = gauss_effects(df, df.gain, np.full(len(df), s0 ** 2),
                                          fe=["grid_slot", "race"], re={"driver_id": tau},
                                          num=["pace"], weight=decay(df.season, df.season.max()))
        s0 = float(np.std(resid))
    d = eff["driver_id"]
    n = df.groupby("driver_id").size()
    df.attrs["pace_coef"] = float(coefs.get("pace", 0.0))   # lap-1 gain per % car pace
    df.attrs["s0"] = s0                                    # residual sd (positions)
    return pd.DataFrame({"driver_id": d.level, "est": d["mean"], "sd": d.sd, "prior_sd": tau,
                         "n": d.level.map(n).values}), df


# -------------------------------------------------------------------- all
def all_skills(con, until=None) -> dict:
    out = {"quali_pace": pace_skill(con, "quali"), "race_pace": pace_skill(con, "race")}
    out["tyre_mgmt"] = tyre_fit(tyre_obs(con, until, **CARD_TYRE))        # card measure
    battles, _ = battle_skills(con, until)
    out.update(battles)
    out["wet"], _ = wet_skill(con, until, relative=False)      # card: wet pace vs teammate
    out["awareness"], _, _ = awareness_skill(con, until)
    out["racecraft"], _ = racecraft_skill(con, until)
    return out


if __name__ == "__main__":
    con = connect()
    for k, v in all_skills(con).items():
        print(k, len(v), v.sort_values("est", ascending=False).head(5).round(3).to_dict("records"))
