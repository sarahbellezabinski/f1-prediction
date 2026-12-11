"""Export model output as JSON for the app prototype (app/data/).

  forecast.json  latest stored forecast for the next race (f1model.forecast)
  cards.json     driver cards for the current grid + overall weights
  swaps.json     every pairwise seat swap for the next race (single-race sims)
  seasons.json   a few featured whole-season swaps
  record.json    Step 6 backtest scores, calibration, favourites
  tracks.json    car strength at each circuit (team x circuit) and drivers' favourite tracks

usage: python -m scripts.export_app [--sims N] [--season-sims N] [--no-swaps]
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

from f1model import backtest as B
from f1model import pace as P
from f1model import forecast as F
from f1model import sim as SIM
from f1model import swap as W
from f1model.db import ROOT, connect

OUT = ROOT / "app" / "data"
TEAM_SHORT = {"mercedes": "Mercedes", "mclaren": "McLaren", "red_bull": "Red Bull",
              "ferrari": "Ferrari", "rb": "Racing Bulls", "alpine": "Alpine", "haas": "Haas",
              "audi": "Audi", "williams": "Williams", "aston_martin": "Aston Martin",
              "cadillac": "Cadillac", "sauber": "Audi"}
SKILLS = ["quali_pace", "race_pace", "tyre_mgmt", "attack", "defence", "wet", "racecraft"]
FEATURED = [("max_verstappen", "russell"), ("norris", "leclerc"), ("hamilton", "antonelli")]


def r3(x):
    return float(np.round(x, 4))


def drivers_tbl(con):
    return pd.read_sql_query("SELECT driver_id, code, given_name, family_name FROM drivers", con).set_index("driver_id")


def drivers(con):
    d = pd.read_sql_query("SELECT driver_id, code, given_name, family_name FROM drivers", con)
    return d.set_index("driver_id")


def next_race(con):
    """(race, recap): the next race to forecast, or - once the season is over -
    the last race run, shown as a recap of our pre-race forecast vs the result."""
    nxt = con.execute("""SELECT season, round, race_name, date, circuit_id FROM races r
        WHERE NOT EXISTS (SELECT 1 FROM results x WHERE x.season=r.season AND x.round=r.round
                          AND x.session_type='race') ORDER BY season, round LIMIT 1""").fetchone()
    if nxt:
        return nxt, False
    return con.execute("""SELECT r.season, r.round, r.race_name, r.date, r.circuit_id FROM races r
        JOIN results x ON x.season=r.season AND x.round=r.round AND x.session_type='race'
        ORDER BY r.season DESC, r.round DESC LIMIT 1""").fetchone(), True


def export_forecast(con, D, race, recap=False):
    s, r, name, day, cid = race
    # recap: the latest forecast stored BEFORE race day (never one made afterwards)
    f = F.latest(con, s, r, before=day if recap else None)
    if f.empty:
        f = F.forecast(con, s, r, pre=True)
    res = pd.read_sql_query("""SELECT driver_id, grid, position_order, status FROM results
        WHERE season=? AND round=? AND session_type='race'""", con, params=(s, r)).set_index("driver_id")
    tt = con.execute("SELECT track_type FROM track_features WHERE circuit_id=?", (cid,)).fetchone()
    rows = []
    for x in f.sort_values("p_win", ascending=False).itertuples():
        rows.append(dict(id=x.driver_id, code=D.code[x.driver_id], name=D.family_name[x.driver_id],
                         first=D.given_name[x.driver_id], team=TEAM_SHORT.get(x.team, x.team),
                         win=r3(x.p_win), podium=r3(x.p_pod), points=r3(x.p_pts),
                         exp_points=r3(x.exp_pts), dist=[r3(v) for v in json.loads(x.dist)],
                         finish=int(res.position_order[x.driver_id]) if x.driver_id in res.index else None,
                         grid=int(res.grid[x.driver_id]) if x.driver_id in res.index else None,
                         status=res.status[x.driver_id] if x.driver_id in res.index else None))
    return dict(season=s, round=r, race=name, date=day, circuit=cid, mode="recap" if recap else "forecast",
                track_type=tt[0] if tt else None, stage=f.stage.iloc[0], made_at=f.made_at.iloc[0],
                rain=r3(f.rain_prob.iloc[0]), rain_source=f.rain_source.iloc[0], drivers=rows)


def export_cards(con, D, race):
    c = pd.read_sql_query("SELECT * FROM driver_cards", con)
    w = pd.read_sql_query("SELECT skill, weight FROM driver_card_weights", con)
    grid = SIM.entries_for(con, race[0], race[1])
    starts = pd.read_sql_query("""SELECT driver_id, COUNT(*) n FROM results WHERE session_type='race'
        AND season=? GROUP BY 1""", con, params=(race[0],)).set_index("driver_id").n
    out = []
    for d, team in zip(grid.driver_id, grid.constructor_id):
        g = c[c.driver_id == d].set_index("skill")
        if g.empty:
            continue
        out.append(dict(id=d, code=D.code[d], name=D.family_name[d], first=D.given_name[d],
                        team=TEAM_SHORT.get(team, team), starts=int(starts.get(d, 0)),
                        overall=int(g.rating["overall"]), overall_conf=g.confidence["overall"],
                        skills={k: dict(r=int(g.rating[k]), lo=int(g.lo[k]), hi=int(g.hi[k]),
                                        conf=g.confidence[k]) for k in SKILLS}))
    out.sort(key=lambda x: -x["overall"])
    return dict(weights={k: r3(v) for k, v in zip(w.skill, w.weight)}, drivers=out)


def summ(pos, i):
    p = pos[:, i]
    return dict(win=r3((p == 1).mean()), podium=r3((p <= 3).mean()), points=r3((p <= 10).mean()),
                exp_points=r3(SIM.POINTS[p - 1].mean()), avg_pos=r3(p.mean()))


def export_swaps(con, D, race, n):
    s, r = race[0], race[1]
    ctx = W.full_context(con)
    e = SIM.entries_for(con, s, r)
    ids = list(e.driver_id)
    sims = W.simulate_rounds(con, ctx, s, [r], [], n_sims=n)["real"][r]
    real = {d: summ(sims[2], sims[0].index(d)) for d in ids}
    pairs = {}
    t0 = time.time()
    for a, b in itertools.combinations(ids, 2):
        if e.constructor_id[e.driver_id == a].iloc[0] == e.constructor_id[e.driver_id == b].iloc[0]:
            continue                                    # teammates: same car
        sw = W.simulate_rounds(con, ctx, s, [r], [("swap", a, b)], n_sims=n)["swap"][r]
        pairs[f"{a}|{b}"] = {a: summ(sw[2], sw[0].index(a)), b: summ(sw[2], sw[0].index(b))}
    print(f"  {len(pairs)} swaps in {time.time() - t0:.0f}s", flush=True)
    return dict(season=s, round=r, race=race[2], sims=n, real=real, swaps=pairs,
                teams={d: TEAM_SHORT.get(t, t) for d, t in zip(e.driver_id, e.constructor_id)})


def export_seasons(con, n):
    ctx = W.full_context(con)
    season = con.execute("SELECT MAX(season) FROM results").fetchone()[0]
    rounds = [x for (x,) in con.execute("SELECT round FROM races WHERE season=? ORDER BY round", (season,))]
    out = []
    for a, b in FEATURED:
        sims = W.simulate_rounds(con, ctx, season, rounds, [("swap", a, b)], n_sims=n)
        t = W.season_table(sims, {a, b})
        rec = {}
        for x in t.itertuples():
            rec.setdefault(x.driver_id, {})[x.scenario] = dict(
                team=x.team, exp_points=r3(x.exp_points), p10=r3(x.p10), p90=r3(x.p90),
                wins=r3(x.wins), podiums=r3(x.podiums), p_most=r3(x.p_most_points))
        out.append(dict(a=a, b=b, drivers=rec))
        print(f"  season swap {a}<->{b} done", flush=True)
    return dict(season=season, rounds=len(rounds), sims=n, swaps=out)


def circuit_names(con):
    r = pd.read_sql_query("SELECT season, round, circuit_id, race_name FROM races ORDER BY season, round", con)
    last = r.groupby("circuit_id").race_name.last()
    nm = {c: n.replace(" Grand Prix", "") for c, n in last.items()}
    nm.update({"sepang": "Malaysia", "madring": "Madrid", "yas_marina": "Abu Dhabi",
               "red_bull_ring": "Austria", "americas": "Austin", "rodriguez": "Mexico City",
               "interlagos": "São Paulo", "vegas": "Las Vegas", "albert_park": "Melbourne",
               "villeneuve": "Montréal", "catalunya": "Barcelona", "hungaroring": "Budapest",
               "marina_bay": "Singapore", "losail": "Qatar", "jeddah": "Jeddah", "baku": "Baku",
               "zandvoort": "Zandvoort", "silverstone": "Silverstone", "spa": "Spa", "monza": "Monza",
               "shanghai": "Shanghai", "suzuka": "Suzuka", "monaco": "Monaco", "bahrain": "Bahrain",
               "imola": "Imola", "ricard": "Paul Ricard", "portimao": "Portimão", "mugello": "Mugello",
               "nurburgring": "Nürburgring", "istanbul": "Istanbul", "sochi": "Sochi", "miami": "Miami",
               "hockenheimring": "Hockenheim", "losail": "Qatar"})
    return nm


def export_tracks(con, race):
    """Track-specific terms of the current full fit, in seconds per lap (+ = faster):
    each team's car at each circuit vs its usual level (current regulation era),
    and each driver's affinity for a circuit (race pace)."""
    ctx = W.full_context(con)
    fr, fq = ctx.fr, ctx.fq
    season = race[0]
    era = P.era(season, fr.hyper)
    cal = pd.read_sql_query("SELECT round, circuit_id FROM races WHERE season=? ORDER BY round",
                            con, params=(season,))
    names = circuit_names(con)
    base = {c: ctx.tracks.get(c, {}).get("base", 90.0) for c in names}
    sec = lambda c, pct: r3(-pct / 100 * base.get(c, 90.0))          # % slower -> s/lap faster
    teams, prev = {}, {}
    for f, key in ((fr, "race"), (fq, "quali")):
        for k, i in f.index.items():
            if k[0] == "circ" and k[2] in (era, era - 1):
                tgt = teams if k[2] == era else prev
                tgt.setdefault(k[1], {}).setdefault(k[3], {})[key] = sec(k[3], f.mean[i])
    grid = SIM.entries_for(con, race[0], race[1])
    nobs = fr.obs.groupby(["driver_id", "circuit_id"]).size()
    drivers = {}
    for k, i in fr.index.items():
        if k[0] == "dcirc" and k[1] in set(grid.driver_id):
            drivers.setdefault(k[1], []).append(dict(c=k[2], s=sec(k[2], fr.mean[i]),
                                                     n=int(nobs.get((k[1], k[2]), 0))))
    D = drivers_tbl(con)
    return dict(season=season, next=race[4],
                calendar=[dict(round=int(r), id=c, name=names.get(c, c)) for r, c in zip(cal["round"], cal.circuit_id)],
                names=names, lap=dict((c, r3(b)) for c, b in base.items()),
                teams={TEAM_SHORT.get(t, t): v for t, v in teams.items()},
                prev_teams={TEAM_SHORT.get(t, t): v for t, v in prev.items() if t in teams},
                driver_names={d: f"{D.given_name[d]} {D.family_name[d]}" for d in drivers},
                drivers=drivers)


def export_record(con):
    d = B.load_preds(con)
    sc = B.score(d)
    keep = ["final_post", "base_grid", "final_pre", "base_lastrace"]
    scores = {m: {k: r3(v) for k, v in sc.loc[m].items()} for m in keep}
    by_season = {}
    for s in sorted(d.season.unique()):
        x = B.score(d[d.season == s])
        by_season[int(s)] = {m: {k: r3(x.loc[m, k]) for k in ("win_ll", "pod_brier", "pts_brier")}
                             for m in ("final_post", "base_grid")}
    calib = {}
    for ev in ("win", "pod", "pts"):
        t = B.calibration(d, "final_post", ev)
        calib[ev] = [dict(n=int(z.n), pred=r3(z.pred), obs=r3(z.obs)) for z in t.itertuples()]
    f = d[d.model == "final_post"]
    fav = f.loc[f.groupby(["season", "round"]).p_win.idxmax()]
    names = dict(con.execute("SELECT season || '-' || round, race_name FROM races").fetchall())
    races = []
    for z in fav.itertuples():
        w = f[(f.season == z.season) & (f["round"] == z.round) & (f.finish == 1)]
        races.append(dict(season=int(z.season), round=int(z.round),
                          race=names.get(f"{z.season}-{z.round}", ""),
                          fav=z.driver_id, fav_p=r3(z.p_win),
                          winner=w.driver_id.iloc[0] if len(w) else None,
                          winner_p=r3(w.p_win.iloc[0]) if len(w) else None))
    return dict(n_races=int(d[["season", "round"]].drop_duplicates().shape[0]),
                scores=scores, by_season=by_season, calibration=calib,
                fav_won=r3((fav.finish == 1).mean()), fav_p=r3(fav.p_win.mean()), races=races)


def main(a):
    con = connect()
    OUT.mkdir(parents=True, exist_ok=True)
    n = int(a[a.index("--sims") + 1]) if "--sims" in a else 2000
    ns = int(a[a.index("--season-sims") + 1]) if "--season-sims" in a else 1000
    D = drivers(con)
    race, recap = next_race(con)
    D.loc["_"] = ["", "", ""]
    out = {"forecast": export_forecast(con, D, race, recap), "cards": export_cards(con, D, race),
           "record": export_record(con), "tracks": export_tracks(con, race)}
    if "--no-swaps" not in a:
        out["swaps"] = export_swaps(con, D, race, n)
        out["seasons"] = export_seasons(con, ns)
    for k, v in out.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, separators=(",", ":")))
        print(f"wrote app/data/{k}.json ({(OUT / f'{k}.json').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1:])
