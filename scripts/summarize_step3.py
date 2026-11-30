"""Step 3 summary: car strength and driver skill (quali & race pace).

All numbers are % of lap time; + = faster than the field average.
Usage: python scripts/summarize_step3.py   (after python -m f1model.pace)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from f1model.db import connect  # noqa: E402
from f1model.pace import TEAM_NAMES  # noqa: E402

pd.set_option("display.width", 220)
con = connect()
cars = pd.read_sql_query("SELECT * FROM car_strength", con)
types = pd.read_sql_query("SELECT * FROM car_type_effect", con)
drv = pd.read_sql_query("SELECT * FROM driver_pace", con)
names = dict(con.execute("SELECT driver_id, family_name FROM drivers").fetchall())
cars["team"] = cars.team.map(lambda t: TEAM_NAMES.get(t, t))
types["team"] = types.team.map(lambda t: TEAM_NAMES.get(t, t))
drv["name"] = drv.driver_id.map(names)

print("=== 1. Car strength, season average (% vs field avg, + = faster) ===")
for kind in ("quali", "race"):
    t = cars[cars.kind == kind].groupby(["season", "team"]).pace.mean().unstack(0)
    t = t.sort_values(2026, ascending=False)
    print(f"\n-- {kind}")
    print(t.round(2).to_string())

print("\n=== 2. 2026 car development (race pace at selected rounds; sd at last round) ===")
c26 = cars[(cars.season == 2026)]
for kind in ("quali", "race"):
    sel = c26[c26.kind == kind]
    last = sel["round"].max()
    rounds = [r for r in (1, 4, 8, 12, 16, 20, last) if r <= last]
    t = sel[sel["round"].isin(rounds)].pivot(index="team", columns="round", values="pace")
    t["sd_last"] = sel[sel["round"] == last].set_index("team").sd
    print(f"\n-- {kind}")
    print(t.sort_values(last, ascending=False).round(2).to_string())

print("\n=== 3. 2026 track-type effects (race pace; + = car better than its usual on this type) ===")
t = types[(types.kind == "race") & (types.season == 2026)].pivot(index="team", columns="track_type", values="pace")
print(t.round(2).to_string())

print("\n=== 4. Driver pace skill 2026 (vs average driver, + = faster, ± = 1 sd) ===")
d26 = drv[drv.season == 2026]
q = d26[d26.kind == "quali"].set_index("driver_id")
r = d26[d26.kind == "race"].set_index("driver_id")
t = pd.DataFrame({"driver": q.name, "quali": q.skill, "q_sd": q.sd, "q_n": q.n_obs,
                  "race": r.skill, "r_sd": r.sd, "r_n": r.n_obs})
t = t[(t.q_n.fillna(0) + t.r_n.fillna(0)) >= 6]
t["avg"] = t[["quali", "race"]].mean(axis=1)
print(t.sort_values("avg", ascending=False).round(2).to_string(index=False))

print("\n=== 5. Driver skill history (quali / race) ===")
for kind in ("quali", "race"):
    h = drv[(drv.kind == kind) & (drv.n_obs >= 6)].pivot_table(index="name", columns="season", values="skill")
    h = h[h.notna().sum(axis=1) >= 3].sort_values(2026, ascending=False)
    print(f"\n-- {kind} (drivers with >= 3 seasons)")
    print(h.round(2).to_string())

print("\n=== 6. Teammate check 2026 quali: raw median gap vs model skill gap ===")
qobs = pd.read_sql_query("""SELECT season, round, driver_id, constructor_id,
                                   MIN(COALESCE(q3_ms,1e9), COALESCE(q2_ms,1e9), COALESCE(q1_ms,1e9)) best
                            FROM qualifying WHERE season=2026 GROUP BY 1,2,3""", con)
rows = []
for (rnd, team), g in qobs.groupby(["round", "constructor_id"]):
    if len(g) == 2 and g.best.max() < 1e8:
        a, b = sorted(g.driver_id)
        ga, gb = g.set_index("driver_id").best[[a, b]]
        rows.append((team, a, b, 100 * np.log(gb / ga)))
tm = pd.DataFrame(rows, columns=["team", "a", "b", "gap"])
out = []
for (team, a, b), g in tm.groupby(["team", "a", "b"]):
    if len(g) >= 4:
        sk = q.skill
        out.append((team, names[a], names[b], len(g), g.gap.median(),
                    sk.get(a, np.nan) - sk.get(b, np.nan)))
print(pd.DataFrame(out, columns=["team", "A", "B", "n", "raw_median_gap(+ = A faster)",
                                 "model_skill_A_minus_B"]).round(2).to_string(index=False))
