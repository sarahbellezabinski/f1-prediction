"""Step 5: battle-level Monte Carlo race simulator.

All simulations of a race run in parallel as numpy arrays of shape
(n_sims, n_drivers). Every input is estimated with `until` = the last race
before the one being simulated, so nothing from the race itself leaks in.

Per simulation:
  pace    car (shared by teammates) + driver + day form, from Step 3 race
          model posterior; lap noise each lap.
  grid    actual grid (after qualifying) or simulated from the quali model.
  lap 1   new order = sort(grid - expected lap-1 gain(grid slot) - race craft
          - car pace term - noise), historical residual noise.
  laps    lap time = base * (1 + (pace + tyre_deg * tyre_age) / 100) + noise.
          A car starting a lap within 1 s of the car ahead tries to pass:
          logit p = Step 2 pass model (track, season, gap, pace, tyre) +
          attacker attack - defender defence. Fail -> stuck >= FOLLOW_GAP behind.
  pits    track's typical number of stops, randomised laps, track pit loss;
          under safety car a stop due within 8 laps is taken early at half loss.
  DNFs    per-lap hazard: team mechanical rate + driver crash rate (season
          crash rate x awareness ratio); part of crash risk on lap 1.
  SC      Bernoulli(track SC probability) for 1st SC (2nd with lower prob),
          random lap; field bunched to SC_SPACING s; 4 slow laps.
  rain    Bernoulli(rain_prob) per simulation: pace += wet skill, more noise.
Outputs per driver: P(win), P(podium), P(points), P(DNF), expected points,
full finishing-position distribution.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1model import overtaking as O
from f1model import pace as P
from f1model import skills as S
from f1model.db import connect

POINTS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 20)
MAX_GAP = 1.0
# After a failed pass (measured on 2022-26 races, finish-line battles): 71%
# stay within 1 s with next gap ~ 0.38 + 0.42*gap (+-0.17); 29% drop back.
FAIL_GAP_A, FAIL_GAP_B, FAIL_GAP_SD, FAIL_DROP = 0.38, 0.42, 0.17, 0.29
FOLLOW_GAP = 0.7         # s, a faster car arriving from >1 s behind ends up 0.7-1.0 s back
PASS_MARGIN = 0.20       # s, a completed pass puts the attacker this far ahead
SC_LAPS = 4
SC_SPACING = (0.5, 1.2)  # s between cars at the line after a restart (uniform)
COVER_GAP, COVER_WINDOW = 3.0, 6   # cover a pursuer's stop if within 3 s and own stop due <= 6 laps
LAP_NOISE = 0.25         # % of lap time, lap-to-lap noise
# Dirty air: a car starting a lap 0-2 s behind another is ~0.07-0.10% slower
# than in clean air (same driver & stint, 2022-26, beyond the hold-up effect)
DIRTY_AIR = 0.10
DIRTY_AIR_GAP = 2.0
WET_NOISE_MULT = 2.0
PIT_SD = 0.09            # sd of pit timing as a share of race distance
# front-runners' stops are tighter (real 2022-26 first stops: sd 0.058 top-6 grid vs 0.10 all);
# 0.03 tuned walk-forward (2025-26) - also stands in for teams protecting track position
PIT_SD_TOP, PIT_TOP_GRID = 0.03, 6
PACE_SCALE = 1.0         # diagnostic: scales pace uncertainty
# season sims only (ParamDraws): a driver's form for the whole season beyond the
# model's estimate (rookie learning curve, confidence, fitness), % race pace.
SEASON_FORM_SD = 0.05     # calibrated on 2025-26 teammate season-points gaps (sd(z) 1.02)
LAP1_CRASH_SHARE = 0.25  # share of a driver's race crash risk that falls on lap 1


def _until_before(con, season, rnd):
    """(season, round) of the last race before this one."""
    r = con.execute("""SELECT season, round FROM races WHERE season < ? OR (season = ? AND round < ?)
                       ORDER BY season DESC, round DESC LIMIT 1""", (season, season, rnd)).fetchone()
    return tuple(r)


# ------------------------------------------------------------------ context
@dataclass
class Context:
    """Everything fitted on data up to `until` (inclusive)."""
    until: tuple
    fq: P.Fit = None
    fr: P.Fit = None
    pass_coef: dict = field(default_factory=dict)
    attack: dict = field(default_factory=dict)
    defence: dict = field(default_factory=dict)
    tyre: dict = field(default_factory=dict)
    wet: dict = field(default_factory=dict)
    craft: dict = field(default_factory=dict)
    craft_slot: dict = field(default_factory=dict)
    craft_emp: dict = field(default_factory=dict)   # grid slot -> historical lap-1 gains
    craft_pace_coef: float = 0.0
    craft_sd: float = 2.0
    crash_ratio: dict = field(default_factory=dict)
    crash_rate: float = 0.04
    mech_rate: dict = field(default_factory=dict)
    mech_default: float = 0.05
    tracks: dict = field(default_factory=dict)
    lap1_gaps: dict = field(default_factory=dict)   # position -> historical gaps to car ahead after lap 1


def build_context(con, until, verbose=False) -> Context:
    ctx = Context(until=until)
    meta = P.race_meta(con)
    ctx.fq = P.fit_trimmed(P.build_quali_obs(con, until), meta, P.HYPER_Q)
    ctx.fr = P.fit_trimmed(P.build_race_obs(con, until), meta, P.HYPER_R)
    if verbose:
        print("  pace models fitted", flush=True)

    # Step 2 lap-level pass model (finish-line opportunities, 2022+)
    opp = O.opportunities(S._upto(O.load_laps(con, min_season=2022), until))
    model, circuits, seasons, _, _, cols = O.fit(opp)
    coef = dict(zip(cols, model.coef_[0]))
    coef["intercept"] = model.intercept_[0]
    coef["seasons"] = seasons
    ctx.pass_coef = coef

    battles, _ = S.battle_skills(con, until)
    ctx.attack = dict(zip(battles["attack"].driver_id, battles["attack"].est))
    ctx.defence = dict(zip(battles["defence"].driver_id, battles["defence"].est))
    t, _ = S.tyre_skill(con, until)
    ctx.tyre = dict(zip(t.driver_id, t.est))
    w, _ = S.wet_skill(con, until)
    ctx.wet = dict(zip(w.driver_id, w.est))
    rc, rdf = S.racecraft_skill(con, until)
    ctx.craft = dict(zip(rc.driver_id, rc.est))
    ctx.craft_slot = rdf.groupby("grid_slot").gain.mean().to_dict()
    ctx.craft_emp = {int(k): g.gain.values.astype(float) for k, g in rdf.groupby("grid_slot")}
    ctx.craft_pace_coef = rdf.attrs.get("pace_coef", 0.0)
    ctx.craft_sd = rdf.attrs.get("s0", 2.0)
    aw, _, crashes = S.awareness_skill(con, until)
    ctx.crash_ratio = dict(zip(aw.driver_id, -aw.est))
    if verbose:
        print("  driver skills fitted", flush=True)

    # reliability: crash rate per start (recent seasons), team mechanical rate
    starts = S._upto(pd.read_sql_query("""SELECT season, round, driver_id, constructor_id
        FROM results WHERE session_type='race' AND status <> 'Did not start'""", con), until)
    last = until[0]
    recent = starts[starts.season >= last - 1]
    cr = crashes[(crashes.session_type == "race") & (crashes.season >= last - 1)]
    ctx.crash_rate = cr.p_crash.sum() / max(len(recent), 1)
    mech = cr.assign(m=1 - cr.p_crash)
    mech["team"] = mech.driver_id.map(
        recent.drop_duplicates("driver_id", keep="last").set_index("driver_id").constructor_id
    ).map(P.lineage)
    recent = recent.assign(team=recent.constructor_id.map(P.lineage))
    # weight the current season double; reset seasons use only current data
    wgt = np.where(recent.season == last, 1.0, 0.0 if last in P.Hyper().reset_seasons else 0.5)
    exp = pd.Series(wgt, index=recent.index).groupby(recent.team).sum()
    mw = np.where(mech.season == last, 1.0, 0.0 if last in P.Hyper().reset_seasons else 0.5)
    obs = pd.Series(mech.m.values * mw, index=mech.index).groupby(mech.team).sum()
    league = obs.sum() / max(exp.sum(), 1)
    k = 20.0                                         # prior strength in starts
    ctx.mech_default = league
    ctx.mech_rate = ((obs.reindex(exp.index).fillna(0) + k * league) / (exp + k)).to_dict()
    ctx.tracks = track_table(con, until)
    ctx.lap1_gaps = lap1_gap_table(con, until)
    return ctx


def lap1_gap_table(con, until):
    """Gap (s) to the car ahead at the end of lap 1, by position, dry races 2022+."""
    l = S._upto(pd.read_sql_query("""SELECT season, round, position, lap_end_time FROM ti_laps
        WHERE session='R' AND lap=1 AND position IS NOT NULL AND season >= 2022""", con), until)
    wet = P.wet_sessions(con)
    l = l[[(s, r, "R") not in wet for s, r in zip(l.season, l["round"])]]
    l = l.sort_values(["season", "round", "position"])
    l["gap"] = l.groupby(["season", "round"]).lap_end_time.diff()
    l = l[l.gap.between(0, 10)]
    out = {int(k): g.gap.values for k, g in l.groupby("position") if len(g) >= 10}
    return out


def track_table(con, until):
    """Per circuit: laps, base lap time, pit loss, stops, deg, SC probability."""
    races = S._upto(pd.read_sql_query("SELECT season, round, circuit_id FROM races", con), until)
    lens = dict(con.execute("SELECT circuit_id, lap_length_m FROM track_features").fetchall())
    avg_speed = dict(con.execute("SELECT circuit_id, avg_speed FROM track_features").fetchall())
    res = pd.read_sql_query("""SELECT season, round, MAX(laps) laps FROM results
        WHERE session_type='race' GROUP BY 1,2""", con)
    laps = races.merge(res, on=["season", "round"])
    base = S._upto(pd.read_sql_query("""SELECT season, round, AVG(lap_time) t FROM (
        SELECT season, round, lap_time FROM ti_laps WHERE session='R' AND track_status='1'
          AND pit_in_time IS NULL AND pit_out_time IS NULL AND lap > 1
          AND compound IN ('SOFT','MEDIUM','HARD')) GROUP BY 1,2""", con), until)
    base = races.merge(base, on=["season", "round"])
    ps = S._upto(pd.read_sql_query("""SELECT p.season, p.round, p.driver_id, p.stop, p.duration_ms
        FROM pitstops p""", con), until)
    ps = ps.merge(races, on=["season", "round"])
    wet = P.wet_sessions(con)
    ps = ps[[(s, r, "R") not in wet for s, r in zip(ps.season, ps["round"])]]
    loss = ps[ps.duration_ms.between(10000, 60000)].groupby("circuit_id").duration_ms.median() / 1000 - 4
    # typical stops = median of the most recent dry race at the circuit, 1..3
    per_race = (ps.groupby(["season", "round", "circuit_id", "driver_id"]).stop.max()
                .groupby(["season", "round", "circuit_id"]).median().reset_index())
    stops = (per_race.sort_values(["season", "round"]).groupby("circuit_id").stop.last()
             .round().clip(1, 3))
    ts = S._upto(pd.read_sql_query("""SELECT season, round, MAX(status='4') sc
        FROM ti_track_status WHERE session='R' GROUP BY 1,2""", con), until).merge(races)
    sc_all = ts.sc.mean() if len(ts) else 0.55
    sc = ts.groupby("circuit_id").sc.agg(["sum", "size"])
    sc_p = (sc["sum"] + 4 * sc_all) / (sc["size"] + 4)          # shrink to overall
    deg = S._upto(P.build_race_obs(con, until), until).merge(races, on=["season", "round"])
    deg = deg.groupby("circuit_id")[["deg_medium", "deg_hard"]].median().mean(axis=1)
    all_c = set(races.circuit_id) | set(lens)
    out = {}
    for c in all_c:
        L = laps[laps.circuit_id == c].sort_values(["season", "round"]).laps
        b = base[base.circuit_id == c].sort_values(["season", "round"]).t
        length = lens.get(c, 5000)
        out[c] = dict(
            laps=int(L.iloc[-1]) if len(L) else int(np.ceil(305000 / length)),
            base=float(b.iloc[-1]) if len(b) else length / (avg_speed.get(c, 215) * 0.93) * 3.6,
            pit_loss=float(loss.get(c, 21.0)), stops=int(round(stops.get(c, 1.0))),
            deg=float(deg.get(c, 0.065)) if pd.notna(deg.get(c, np.nan)) else 0.065,
            sc_p=float(sc_p.get(c, sc_all)))
    return out


# --------------------------------------------------------------- race setup
@dataclass
class RaceSetup:
    season: int
    round: int
    circuit_id: str
    drivers: list
    teams: list
    grid: np.ndarray | None            # actual grid (1 = pole) or None -> simulate quali
    rain_prob: float = 0.0
    quali_surprise: np.ndarray | None = None   # % vs predicted (after quali only)
    practice_surprise: np.ndarray | None = None  # % vs predicted quali pace, this weekend's practice
    track: dict = field(default_factory=dict)


def race_setup(con, ctx, season, rnd, entries: pd.DataFrame, grid=None, rain_prob=0.0,
               practice=True):
    cid = con.execute("SELECT circuit_id FROM races WHERE season=? AND round=?",
                      (season, rnd)).fetchone()[0]
    track = dict(ctx.tracks.get(cid) or ctx.tracks[next(iter(ctx.tracks))])
    qs = None
    if grid is not None:
        s = quali_surprise(con, ctx.fq, season, rnd, list(entries.driver_id),
                           list(entries.constructor_id))
        qs = None if s is None else s.values
    ps = None
    if practice and USE_PRACTICE:
        p_ = practice_surprise(con, ctx.fq, season, rnd, list(entries.driver_id),
                               list(entries.constructor_id))
        ps = None if p_ is None else np.nan_to_num(p_.values)
    return RaceSetup(season=season, round=rnd, circuit_id=cid,
                     drivers=list(entries.driver_id), teams=list(entries.constructor_id),
                     grid=None if grid is None else np.asarray(grid), rain_prob=rain_prob,
                     track=track, quali_surprise=qs, practice_surprise=ps)


def practice_surprise(con, fq: P.Fit, season, rnd, drivers, teams):
    """How much faster (-) / slower (+) than the quali model expected each
    driver was in this weekend's dry practice (best clean lap per session,
    % vs the session, demeaned; averaged over sessions). None if no practice."""
    l = pd.read_sql_query("""SELECT session, driver_id, MIN(lap_time) best, COUNT(*) n
        FROM ti_laps WHERE season=? AND round=? AND session IN ('FP1','FP2','FP3')
          AND lap_time IS NOT NULL AND COALESCE(deleted,0)=0 AND pit_in_time IS NULL
          AND pit_out_time IS NULL AND driver_id IS NOT NULL
        GROUP BY 1,2 HAVING n >= 3""", con, params=(season, rnd))
    if l.empty:
        return None
    wet = P.wet_sessions_of(con, season, rnd)
    l = l[~l.session.isin(wet)]
    if l.empty:
        return None
    l["y"] = 100 * np.log(l.best)
    l = l[l.y - l.groupby("session").y.transform("median") < 2.5]
    rows = pd.DataFrame({"season": season, "round": rnd, "driver_id": drivers, "constructor_id": teams})
    pred = P.predict(fq, rows).set_index("driver_id").pred
    l = l[l.driver_id.isin(pred.index)]
    l["d"] = l.y - l.driver_id.map(pred)
    l["d"] = l.d - l.groupby("session").d.transform("median")
    l = l[l.d.abs() < 2.0]
    if l.empty:
        return None
    ps = l.groupby("driver_id").d.mean()
    return (ps - ps.mean()).reindex(drivers)


# ----------------------------------------------------------------- simulate
def simulate(ctx: Context, rs: RaceSetup, n_sims=10000, seed=0, return_raw=False, draws=None):
    """draws: optional (race ParamDraws, quali ParamDraws) shared across races (season sims)."""
    rng = np.random.default_rng(seed)
    S_, N = n_sims, len(rs.drivers)
    tr = rs.track
    nlaps, base = tr["laps"], tr["base"]
    rows = pd.DataFrame({"season": rs.season, "round": rs.round,
                         "driver_id": rs.drivers, "constructor_id": rs.teams})
    teams = [P.lineage(t) for t in rs.teams]
    team_ix = {t: i for i, t in enumerate(dict.fromkeys(teams))}
    tix = np.array([team_ix[t] for t in teams])

    # ---- pace (%; lower = faster): joint draw (teammates share the car,
    # common level removed) + race-day form; after qualifying, shifted by
    # QUALI_BETA x the driver's quali surprise with reduced variance.
    mean, cov = pace_joint(ctx.fr, rows)
    day = ctx.fr.hyper.sigma
    keep = 1.0
    qs = None
    ps = rs.practice_surprise if rs.practice_surprise is not None else np.zeros(N)
    if rs.grid is not None and rs.quali_surprise is not None:
        qs = np.nan_to_num(np.asarray(rs.quali_surprise, float))
        mean = mean + QUALI_BETA * qs + FP_BETA_POST * ps
        keep = np.sqrt(QUALI_VAR_KEEP)
    elif rs.grid is None:
        mean = mean + FP_BETA_RACE * ps
    if draws is None:
        pace = draw_relative(rng, mean, cov * (keep * PACE_SCALE) ** 2, S_, day * keep * PACE_SCALE)
    else:                                             # shared season-level parameter draw
        pace = draws[0].sample(rows) + (mean - pace_joint(ctx.fr, rows)[0])   # + quali shift
        pace = pace + day * keep * rng.standard_normal((S_, N))
        pace = pace - pace.mean(axis=1, keepdims=True)
    car_draw = pace                                   # used for the lap-1 car term
    wet = rng.random(S_) < rs.rain_prob
    wet_eff = np.array([ctx.wet.get(d, 0.0) for d in rs.drivers])
    pace = pace - wet[:, None] * wet_eff[None, :]                 # wet skill: + = faster
    noise_sd = LAP_NOISE * np.where(wet, WET_NOISE_MULT, 1.0)[:, None]
    pace = pace - pace.mean(axis=1, keepdims=True)

    # ---- grid
    if rs.grid is not None:
        grid = np.tile(rs.grid, (S_, 1)).astype(float)
        grid[grid <= 0] = N                                         # pit-lane start
    else:
        qm, qcov = pace_joint(ctx.fq, rows)
        qm = qm + FP_BETA_QUALI * ps                      # practice moves the expected grid
        if draws is None:
            q = draw_relative(rng, qm, qcov, S_, ctx.fq.hyper.sigma)
        else:
            q = draws[1].sample(rows) + FP_BETA_QUALI * ps + ctx.fq.hyper.sigma * rng.standard_normal((S_, N))
            q = q - q.mean(axis=1, keepdims=True)
        # correlate race pace with the simulated quali the same way as real quali
        q_sur = q - (qm - qm.mean())
        pace = pace + QUALI_BETA * (q_sur - q_sur.mean(axis=1, keepdims=True))
        grid = q.argsort(axis=1).argsort(axis=1) + 1.0

    # ---- reliability (per race -> per lap hazard)
    mech = np.array([ctx.mech_rate.get(t, ctx.mech_default) for t in teams])
    crash = ctx.crash_rate * np.array([ctx.crash_ratio.get(d, 1.0) for d in rs.drivers])
    alive = np.ones((S_, N), bool)
    dnf_lap = np.full((S_, N), nlaps + 1)

    # ---- lap 1: start + first lap
    # empirical lap-1 gain for the grid slot (heavy-tailed: pole keeps the lead
    # ~72%), resampled from history, shifted by the driver's race-craft effect
    craft = np.array([ctx.craft.get(d, 0.0) for d in rs.drivers])
    slots = np.clip(grid.astype(int), 1, 20)
    gain = np.zeros((S_, N))
    for sl in np.unique(slots):
        m = slots == sl
        pool = ctx.craft_emp.get(int(sl), np.zeros(1))
        gain[m] = pool[rng.integers(0, len(pool), m.sum())]
    score = grid - gain - craft + 0.01 * rng.standard_normal((S_, N))
    lap1_crash = rng.random((S_, N)) < crash * LAP1_CRASH_SHARE
    alive &= ~lap1_crash
    dnf_lap[lap1_crash] = 1
    order1 = score.argsort(axis=1).argsort(axis=1)                  # 0 = leader
    # gaps to the car ahead after lap 1 resampled from history by position
    gaps = np.zeros((S_, N))
    for p in range(1, N):
        pool = ctx.lap1_gaps.get(p + 1)
        if pool is None:
            pool = ctx.lap1_gaps[max(ctx.lap1_gaps)] if ctx.lap1_gaps else np.array([0.45])
        gaps[:, p] = pool[rng.integers(0, len(pool), S_)]
    cum_by_pos = base * 1.06 + np.cumsum(gaps, axis=1)
    cum = np.take_along_axis(cum_by_pos, order1, axis=1)

    # ---- strategy
    stops = tr["stops"]
    psd = np.where(grid <= PIT_TOP_GRID, PIT_SD_TOP, PIT_SD)
    if stops <= 1:
        pit1 = np.clip(np.round(nlaps * rng.normal(0.45, psd)), 3, nlaps - 3)
        pit_laps = [pit1]
    else:
        fr_ = np.linspace(0, 1, stops + 2)[1:-1]
        pit_laps = [np.clip(np.round(nlaps * rng.normal(f, psd * 0.67)), 3, nlaps - 3)
                    for f in fr_]
    pits_done = np.zeros((S_, N), int)
    pitted_last = np.zeros((S_, N), bool)
    tyre_age = np.ones((S_, N))
    deg = tr["deg"] - np.array([ctx.tyre.get(d, 0.0) for d in rs.drivers])   # tyre skill + = less deg

    # ---- safety cars
    n_sc = (rng.random(S_) < tr["sc_p"]).astype(int)
    n_sc += (n_sc == 1) & (rng.random(S_) < tr["sc_p"] * 0.35)
    sc1 = rng.integers(2, max(nlaps - 3, 3), S_)
    sc2 = rng.integers(2, max(nlaps - 3, 3), S_)
    sc_start = np.where(n_sc >= 1, sc1, -100)
    sc_start2 = np.where(n_sc >= 2, sc2, -100)

    # ---- pass model pieces
    pc = ctx.pass_coef
    seasons = pc["seasons"]
    s_eff = pc.get(f"s_{rs.season}", np.mean([pc.get(f"s_{s}", 0.0) for s in seasons[1:]] + [0.0])
                   if rs.season > max(seasons) else 0.0)
    c_eff = pc.get(f"c_{rs.circuit_id}", 0.0)
    att = np.array([ctx.attack.get(d, 0.0) for d in rs.drivers])
    dfn = np.array([ctx.defence.get(d, 0.0) for d in rs.drivers])
    passes = np.zeros(S_)
    opps = np.zeros(S_)
    # per-lap hazard over laps 2..nlaps so that P(retire after lap 1) = the per-race rate
    p_rest = np.clip(mech + crash * (1 - LAP1_CRASH_SHARE), 0, 0.95)
    lap_hazard = 1 - (1 - p_rest) ** (1 / max(nlaps - 1, 1))
    sidx = np.arange(S_)[:, None]
    trace = {}

    def _lead_gap(c, al):
        k = np.sort(np.where(al, c, np.inf), axis=1)
        return k[:, 1] - k[:, 0], np.where(al, c, np.inf).argmin(axis=1)

    g, l1 = _lead_gap(cum, alive)
    trace["gap1"], lead1 = g, l1

    for lap in range(2, nlaps + 1):
        in_sc = ((lap >= sc_start) & (lap < sc_start + SC_LAPS)) | \
                ((lap >= sc_start2) & (lap < sc_start2 + SC_LAPS))
        sc_begin = (lap == sc_start) | (lap == sc_start2)
        # order at the start of the lap (alive cars first, by cumulative time)
        key = np.where(alive, cum, np.inf)
        order = key.argsort(axis=1)                                 # order[s, p] = driver
        # pit stops this lap (SC: stop early if due within 8 laps, half loss)
        pit_now = np.zeros((S_, N), bool)
        for k, pl in enumerate(pit_laps):
            due = (pits_done == k) & alive
            pit_now |= due & (pl == lap)
            pit_now |= due & sc_begin[:, None] & (pl > lap) & (pl <= lap + 8)
        # cover the undercut: the car directly behind (within COVER_GAP) pitted last lap
        behind_pitted = np.zeros((S_, N), bool)
        ob = np.take_along_axis(pitted_last, order, axis=1)           # by position
        oc_ = np.take_along_axis(np.where(alive, cum, np.inf), order, axis=1)
        close_behind = np.zeros((S_, N), bool)
        close_behind[:, :-1] = ob[:, 1:] & ((oc_[:, 1:] - oc_[:, :-1]) < COVER_GAP)
        np.put_along_axis(behind_pitted, order, close_behind, axis=1)
        for k, pl in enumerate(pit_laps):
            due = (pits_done == k) & alive & ~pit_now
            pit_now |= due & behind_pitted & (pl > lap) & (pl <= lap + COVER_WINDOW)
        loss = np.where(in_sc[:, None], tr["pit_loss"] * 0.5, tr["pit_loss"])
        # lap times
        t = base * (1 + (pace + deg * tyre_age) / 100) \
            + base / 100 * noise_sd * rng.standard_normal((S_, N))
        t = t + pit_now * loss
        # dirty air: gap to the car ahead at the start of the lap
        oc = np.take_along_axis(np.where(alive, cum, np.inf), order, axis=1)
        gap_ahead = np.full((S_, N), np.inf)
        g_ord = np.diff(oc, axis=1)                                # gap of p to p-1
        ga = np.full((S_, N), np.inf); ga[:, 1:] = g_ord
        np.put_along_axis(gap_ahead, order, ga, axis=1)
        dirty = (gap_ahead > 0) & (gap_ahead <= DIRTY_AIR_GAP) & ~in_sc[:, None]
        t = t + dirty * base * DIRTY_AIR / 100
        tyre_age = np.where(pit_now, 1, tyre_age + 1)
        pits_done += pit_now
        pitted_last = pit_now.copy()
        new = cum + t
        # battles, front to back
        if True:
            gap_ok = ~in_sc
            ordered_cum = np.take_along_axis(cum, order, axis=1)
            ordered_new = np.take_along_axis(new, order, axis=1)
            o_alive = np.take_along_axis(alive, order, axis=1)
            o_pit = np.take_along_axis(pit_now, order, axis=1)
            for p in range(1, N):
                a, d = order[:, p], order[:, p - 1]
                gap = ordered_cum[:, p] - ordered_cum[:, p - 1]
                live = o_alive[:, p] & o_alive[:, p - 1] & ~o_pit[:, p] & ~o_pit[:, p - 1] & gap_ok
                close = live & (gap > 0) & (gap <= MAX_GAP)
                if not close.any():
                    continue
                pa, pd_ = pace[sidx[:, 0], a], pace[sidx[:, 0], d]
                ta, td = tyre_age[sidx[:, 0], a], tyre_age[sidx[:, 0], d]
                z = (pc["intercept"] + c_eff + s_eff + pc["gap"] * gap
                     + pc["pace_delta"] * np.clip(pd_ - pa, -3, 3)
                     + pc["tyre_delta"] * np.clip(td - ta, -30, 30) / 10
                     + att[a] - dfn[d])
                p_pass = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
                success = close & (rng.random(S_) < p_pass)
                fail = close & ~success
                na, nd = ordered_new[:, p], ordered_new[:, p - 1]
                na = np.where(success, np.minimum(na, nd - PASS_MARGIN), na)
                nd = np.where(success, np.maximum(nd, na + PASS_MARGIN), nd)
                drop = rng.random(S_) < FAIL_DROP
                fail_gap = np.where(drop, rng.uniform(1.0, 1.6, S_),
                                    np.clip(FAIL_GAP_A + FAIL_GAP_B * gap
                                            + FAIL_GAP_SD * rng.standard_normal(S_), 0.1, 1.0))
                na = np.where(fail, np.maximum(na, nd + fail_gap), na)
                # a faster car arriving from >1 s behind cannot pass in the same
                # lap; it arrives at the edge of the 1 s window
                free_catch = live & ~close & (gap > MAX_GAP) & (na < nd + FOLLOW_GAP)
                na = np.where(free_catch, nd + rng.uniform(FOLLOW_GAP, MAX_GAP, S_), na)
                opps += close
                ordered_new[:, p], ordered_new[:, p - 1] = na, nd
                passes += success
                if p == 1:
                    trace["lead_pass"] = trace.get("lead_pass", 0) + success
                    trace["lead_opp"] = trace.get("lead_opp", 0) + close
            np.put_along_axis(new, order, ordered_new, axis=1)
        # safety car: bunch the field at the start of the SC period
        if sc_begin.any():
            b = sc_begin
            key = np.where(alive[b], new[b], np.inf)
            o = key.argsort(axis=1)
            lead = np.take_along_axis(new[b], o[:, :1], axis=1)
            spacing = rng.uniform(*SC_SPACING, (b.sum(), N))
            spacing[:, 0] = 0
            bunched = lead + np.cumsum(spacing, axis=1)
            nb = new[b].copy()
            np.put_along_axis(nb, o, bunched, axis=1)
            new[b] = np.where(alive[b], nb, new[b])
        # retirements
        out = alive & (rng.random((S_, N)) < lap_hazard)
        dnf_lap[out] = lap
        alive &= ~out
        cum = np.where(alive, new, cum)
        trace.setdefault("leader", []).append(np.where(alive, cum, np.inf).argmin(axis=1))
        if lap in (5, 10):
            g, ld = _lead_gap(cum, alive)
            trace[f"gap{lap}"] = g
            trace[f"lead{lap}_same"] = ld == lead1

    # ---- classification: finishers by time, then DNFs by laps completed
    key = np.where(alive, cum, 1e9 + (nlaps + 2 - dnf_lap) * 1e6 + cum)
    pos = key.argsort(axis=1).argsort(axis=1) + 1                     # 1 = winner
    if return_raw:
        return pos, alive, passes, n_sc, wet, opps, order1, trace
    return summarise(rs, pos, alive)


def summarise(rs, pos, alive):
    N = pos.shape[1]
    dist = np.stack([(pos == k).mean(axis=0) for k in range(1, N + 1)], axis=1)
    out = pd.DataFrame({
        "driver_id": rs.drivers, "team": rs.teams,
        "grid": rs.grid if rs.grid is not None else np.nan,
        "p_win": dist[:, 0], "p_podium": dist[:, :3].sum(1), "p_points": dist[:, :10].sum(1),
        "p_dnf": 1 - alive.mean(axis=0), "exp_pos": (pos * 1.0).mean(axis=0),
        "exp_points": POINTS[pos - 1].mean(axis=0)})
    out["dist"] = list(dist)
    return out.sort_values("exp_points", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------ convenience
def entries_for(con, season, rnd):
    """Entry list: the race's starters if known, else last race's lineup."""
    e = pd.read_sql_query("""SELECT driver_id, constructor_id, grid FROM results
        WHERE season=? AND round=? AND session_type='race' AND status <> 'Did not start'
        ORDER BY position_order""", con, params=(season, rnd))
    if len(e):
        return e
    last = con.execute("""SELECT season, round FROM results WHERE session_type='race'
        ORDER BY season DESC, round DESC LIMIT 1""").fetchone()
    e = pd.read_sql_query("""SELECT driver_id, constructor_id FROM results
        WHERE season=? AND round=? AND session_type='race'""", con, params=last)
    e["grid"] = np.nan
    return e


def predict_race(con, season, rnd, after_quali=True, rain_prob=0.0, n_sims=10000,
                 ctx=None, seed=0):
    ctx = ctx or build_context(con, _until_before(con, season, rnd))
    e = entries_for(con, season, rnd)
    grid = e.grid.values if after_quali and e.grid.notna().all() else None
    rs = race_setup(con, ctx, season, rnd, e, grid=grid, rain_prob=rain_prob)
    return simulate(ctx, rs, n_sims=n_sims, seed=seed), ctx, rs


# ------------------------------------------------ qualifying as evidence
def quali_surprise(con, fq: P.Fit, season, rnd, drivers, teams):
    """How much faster (-) / slower (+) than predicted each driver qualified,
    in % (demeaned). Uses each driver's deepest Q segment; segment offsets
    are the median of (observed - predicted) within the segment, so track
    evolution between Q1/Q2/Q3 cancels. Returns None if no quali data."""
    q = pd.read_sql_query("SELECT driver_id, q1_ms, q2_ms, q3_ms FROM qualifying "
                          "WHERE season=? AND round=?", con, params=(season, rnd))
    if q.empty:
        return None
    rows = pd.DataFrame({"season": season, "round": rnd, "driver_id": drivers,
                         "constructor_id": teams})
    pred = P.predict(fq, rows).set_index("driver_id").pred
    obs = []
    for r in q.itertuples():
        for seg, col in (("Q3", r.q3_ms), ("Q2", r.q2_ms), ("Q1", r.q1_ms)):
            if pd.notna(col):
                obs.append((r.driver_id, seg, 100 * np.log(col / 1000)))
                break
    o = pd.DataFrame(obs, columns=["driver_id", "seg", "y"])
    o = o[o.driver_id.isin(pred.index)]
    o["pred"] = o.driver_id.map(pred)
    o["d"] = o.y - o.pred
    o["d"] = o.d - o.groupby("seg").d.transform("median")
    o = o[o.d.abs() < 2.0]                       # crashed / aborted laps
    s = o.set_index("driver_id").d
    return (s - s.mean()).reindex(drivers)


# race-pace shift per 1% quali surprise. Lap-time regression gave 0.33; tuned on race
# results walk-forward 2025-26 (scripts/tune_sim.py): 0.6 best for podium Brier/position LL
QUALI_BETA = 0.6
QUALI_VAR_KEEP = 0.85    # share of race-pace variance left after seeing qualifying
# This weekend's practice (scripts/practice_signal.py, slopes fitted on 2023-24):
# share of the practice surprise that shows up in quali / race pace. Correlations
# 0.2-0.4 in every season 2023-26. Backtest: improves every pre-quali score in both
# 2023-24 and 2025-26 (win LL 1.505 -> 1.465); after quali it adds nothing (quali
# already carries it; 0.10 slightly worse), so FP_BETA_POST = 0.
USE_PRACTICE = True
FP_BETA_QUALI, FP_BETA_RACE, FP_BETA_POST = 0.17, 0.155, 0.0


def pace_design(f: P.Fit, rows: pd.DataFrame):
    """Each entrant's pace as a linear map of the fit's parameters (car state
    + track type + driver) plus extra variance not in the fit: per team (car
    drift since its last data / carry-over / new team) and per driver (new
    driver prior / seasons since last data). Returns A (N x n_params),
    team_var (N), drv_var (N)."""
    h = f.hyper
    meta = f.meta.set_index(["season", "round"])
    car_keys, drv_keys = {}, {}
    for k in f.index:
        if k[0] == "car":
            car_keys.setdefault(k[1], []).append(k)
        elif k[0] == "drv":
            drv_keys.setdefault(k[1], []).append(k)
    N = len(rows)
    A = np.zeros((N, len(f.mean)))
    team_var, drv_var = np.zeros(N), np.zeros(N)
    for i, r in enumerate(rows.itertuples(index=False)):
        team = P.lineage(r.constructor_id)
        ttype = meta.track_type.get((r.season, r.round), "unknown")
        ks = [k for k in car_keys.get(team, []) if (k[2], k[3]) <= (r.season, r.round)]
        v = 0.0
        if ks:
            last = max(ks, key=lambda k: (k[2], k[3]))
            A[i, f.index[last]] = 1
            v += (h.tau_drift ** 2 * max(r.round - last[3], 0) if last[2] == r.season
                  else (h.sd_carry_reset if r.season in h.reset_seasons else h.sd_carry) ** 2)
        else:
            v += h.sd_new ** 2
            fid = P.field_car_ids(f, r.season, r.round, car_keys)   # new team: average car
            if fid:
                A[i, fid] += 1.0 / len(fid)
        tk = ("type", team, r.season, ttype)
        if tk in f.index:
            A[i, f.index[tk]] = 1
        else:
            v += h.tau_type ** 2
        cids, cv_t, cv_d = P.circuit_ids(f, team, r.driver_id, r.season, r.round)
        if cids:
            A[i, cids] = 1
        team_var[i] = v + cv_t
        ds = [k for k in drv_keys.get(r.driver_id, []) if k[2] <= r.season]
        if ds:
            last = max(ds, key=lambda k: k[2])
            A[i, P.driver_ids(f, r.driver_id, r.season, r.round)[0]] = 1
            drv_var[i] = h.tau_driver_step ** 2 * (r.season - last[2]) + cv_d
        else:
            drv_var[i] = h.tau_driver ** 2 + cv_d
    return A, team_var, drv_var


def pace_joint(f: P.Fit, rows: pd.DataFrame):
    """Mean vector and full covariance of each entrant's pace (car + track
    type + driver), so teammates share car uncertainty and the common level
    shared by all cars (irrelevant for the order) is handled correctly."""
    A, team_var, drv_var = pace_design(f, rows)
    teams = np.array([P.lineage(t) for t in rows.constructor_id])
    extra = np.diag(drv_var) + (teams[:, None] == teams[None, :]) * team_var[:, None]
    nz = np.flatnonzero(A.any(axis=0))
    mean = A[:, nz] @ f.mean[nz]
    cov = A[:, nz] @ f.cov[np.ix_(nz, nz)] @ A[:, nz].T + extra
    return mean, cov


class ParamDraws:
    """Pace-model uncertainty drawn ONCE per simulation and shared by every
    race it is used for (a season, or the real and swapped line-ups of a
    driver swap). Simulating each race with its own independent draw treats
    "how good is this car / driver really" as new luck every weekend, which
    makes season totals far too narrow; only race-day form is new each race.
    Parameter draws are keyed by fit parameter; the extra variance by team and
    by driver."""

    def __init__(self, f: P.Fit, rows_all: pd.DataFrame, n: int, seed: int = 0):
        self.f, self.n = f, n
        rng = np.random.default_rng(seed)
        A, _, _ = pace_design(f, rows_all)
        self.nz = np.flatnonzero(A.any(axis=0))
        self.col = {p: j for j, p in enumerate(self.nz)}
        C = f.cov[np.ix_(self.nz, self.nz)]
        L = np.linalg.cholesky(C + 1e-9 * np.eye(len(self.nz)))
        self.theta = f.mean[self.nz] + rng.standard_normal((n, len(self.nz))) @ L.T
        keys = sorted(set(P.lineage(t) for t in rows_all.constructor_id)) + \
            sorted(set("drv:" + d for d in rows_all.driver_id)) + \
            sorted(set("form:" + d for d in rows_all.driver_id))
        z = rng.standard_normal((n, len(keys)))
        self.z = {k: z[:, j] for j, k in enumerate(keys)}

    def sample(self, rows: pd.DataFrame):
        """(n x N) pace draws for this race's entrants (not demeaned)."""
        A, team_var, drv_var = pace_design(self.f, rows)
        nz = np.flatnonzero(A.any(axis=0))
        cols = [self.col[p] for p in nz]
        x = self.theta[:, cols] @ A[:, nz].T
        for i, r in enumerate(rows.itertuples(index=False)):
            x[:, i] += np.sqrt(team_var[i]) * self.z[P.lineage(r.constructor_id)] \
                + np.sqrt(drv_var[i]) * self.z["drv:" + r.driver_id] \
                + SEASON_FORM_SD * self.z["form:" + r.driver_id]
        return x


def draw_relative(rng, mean, cov, n, extra_sd):
    """n draws of a pace vector, demeaned (only relative pace matters)."""
    N = len(mean)
    C = np.eye(N) - 1.0 / N                       # centering
    cc = C @ cov @ C + 1e-9 * np.eye(N)
    L = np.linalg.cholesky(cc)
    x = (C @ mean) + rng.standard_normal((n, N)) @ L.T
    return x + extra_sd * rng.standard_normal((n, N))
