"""Step 1 summary: coverage, gaps, cross-checks and sanity top-10s.

Usage: python scripts/summarize_step1.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from f1model.db import connect  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
con = connect()
q = lambda sql, *a: pd.read_sql_query(sql, con, params=a)


def h(t):
    print(f"\n{'=' * 8} {t} {'=' * (60 - len(t))}")


h("1. Coverage per season")
cov = q("""
SELECT r.season,
  COUNT(*) AS gp_scheduled,
  SUM(r.date < date('now')) AS gp_run,
  (SELECT COUNT(DISTINCT round) FROM results x WHERE x.season=r.season AND session_type='race') AS jol_results,
  (SELECT COUNT(DISTINCT round) FROM qualifying x WHERE x.season=r.season) AS jol_quali,
  (SELECT COUNT(DISTINCT round) FROM results x WHERE x.season=r.season AND session_type='sprint') AS jol_sprint,
  (SELECT COUNT(DISTINCT round) FROM pitstops x WHERE x.season=r.season) AS jol_pit,
  (SELECT COUNT(DISTINCT round) FROM ti_sessions x WHERE x.season=r.season AND session='R') AS ti_race,
  (SELECT COUNT(DISTINCT round) FROM ti_sessions x WHERE x.season=r.season AND session='Q') AS ti_quali,
  (SELECT COUNT(*) FROM ti_sessions x WHERE x.season=r.season AND session LIKE 'FP%') AS ti_fp_sessions,
  (SELECT COUNT(*) FROM ti_sessions x WHERE x.season=r.season AND session IN ('S','SQ')) AS ti_sprint_sessions
FROM races r GROUP BY r.season""")
print(cov.to_string(index=False))

h("Row counts")
for t in ["races", "results", "qualifying", "pitstops", "ti_sessions", "ti_laps",
          "ti_track_status", "ti_rcm", "ti_weather", "ti_drivers"]:
    print(f"  {t:16s} {q(f'SELECT COUNT(*) n FROM {t}').n[0]:>9,}")
print("  laps by session type:",
      dict(q("SELECT session, COUNT(*) n FROM ti_laps GROUP BY 1").values.tolist()))

h("2. Gaps / data quality (race + quali laps)")
dq = q("""
SELECT session,
  COUNT(*) laps,
  ROUND(100.0*SUM(lap_time IS NULL)/COUNT(*),1) pct_no_time,
  ROUND(100.0*SUM(compound IS NULL OR compound IN ('UNKNOWN','TEST_UNKNOWN'))/COUNT(*),1) pct_no_compound,
  ROUND(100.0*SUM(tyre_life IS NULL)/COUNT(*),1) pct_no_tyre_age,
  ROUND(100.0*SUM(track_status IS NULL)/COUNT(*),1) pct_no_track_status,
  ROUND(100.0*SUM(position IS NULL)/COUNT(*),1) pct_no_position,
  ROUND(100.0*SUM(driver_id IS NULL)/COUNT(*),2) pct_unlinked_driver,
  ROUND(100.0*SUM(is_accurate=0)/COUNT(*),1) pct_not_accurate
FROM ti_laps GROUP BY session ORDER BY session""")
print(dq.to_string(index=False))

print("  (no time / no position in FP and quali is expected: in/out laps have no time,"
      " and positions only exist in races)")
worst = q("""
SELECT season, round, session,
  ROUND(100.0*SUM(compound IS NULL OR compound='UNKNOWN')/COUNT(*),0) pct_no_compound,
  ROUND(100.0*SUM(lap_time IS NULL)/COUNT(*),0) pct_no_time,
  ROUND(100.0*SUM(track_status IS NULL)/COUNT(*),0) pct_no_status
FROM ti_laps WHERE session IN ('R','S') GROUP BY 1,2,3 HAVING pct_no_compound>5 OR (session<>'Q' AND pct_no_time>10) OR pct_no_status>10
ORDER BY 1,2""")
print("\nRace/sprint sessions with >5% missing compound or >10% missing lap time/status:")
print(worst.to_string(index=False) if len(worst) else "  none")

print("\nKnown data issues (data_flags):")
print(q("SELECT * FROM data_flags ORDER BY 1,2").to_string(index=False))

unl = q("""SELECT season, driver_code, driver_number, COUNT(*) laps FROM ti_laps
           WHERE driver_id IS NULL GROUP BY 1,2,3 ORDER BY laps DESC LIMIT 15""")
print("\nDrivers in lap data not linked to a Jolpica driver_id (FP1 reserve drivers expected):")
print(unl.to_string(index=False) if len(unl) else "  none")

h("3. Cross-check: archive vs official (Jolpica)")
# laps completed per driver: archive race laps vs Jolpica results.laps
xc = q("""
SELECT r.season, r.round, r.driver_id, r.laps jol_laps, COALESCE(t.n,0) ti_laps,
       r.position_order jol_pos, t.last_pos ti_last_pos, r.status
FROM results r LEFT JOIN (
  SELECT season, round, driver_id, SUM(position IS NOT NULL) n,  -- completed laps only
         MAX(lap) maxlap,
         (SELECT position FROM ti_laps z WHERE z.season=l.season AND z.round=l.round
            AND z.session='R' AND z.driver_id=l.driver_id ORDER BY lap DESC LIMIT 1) last_pos
  FROM ti_laps l WHERE session='R' GROUP BY 1,2,3) t
 USING (season, round, driver_id)
WHERE r.session_type='race'""")
print(f"  driver-races compared: {len(xc):,}")
print(f"  lap count matches exactly: {100 * (xc.jol_laps == xc.ti_laps).mean():.1f}%"
      f"   within 1 lap: {100 * ((xc.jol_laps - xc.ti_laps).abs() <= 1).mean():.1f}%")
fin = xc[xc.status.str.contains("Finished|Lap", na=False)]
print(f"  finishers whose on-road (last-lap) position == official classified position: "
      f"{100 * (fin.jol_pos == fin.ti_last_pos).mean():.1f}%  (n={len(fin)})")
print("    (differences are mostly post-race time penalties; both are kept)")
bad = xc[(xc.jol_laps - xc.ti_laps).abs() > 1].sort_values(["season", "round"])
print(f"  driver-races with >1 lap mismatch: {len(bad)}")
if len(bad):
    print(bad.head(12).to_string(index=False))
pq = q("""SELECT q.season, q.round, q.driver_id, q.position,
          (SELECT MIN(lap_time) FROM ti_laps l WHERE l.season=q.season AND l.round=q.round
             AND l.session='Q' AND l.driver_id=q.driver_id AND COALESCE(l.deleted,0)=0) ti_best,
          MIN(COALESCE(q1_ms,1e9), COALESCE(q2_ms,1e9), COALESCE(q3_ms,1e9))/1000.0 jol_best
          FROM qualifying q""")
pq = pq.dropna()
pq = pq[pq.jol_best < 1e5]
print(f"  quali best lap: archive vs official within 0.01s: "
      f"{100 * ((pq.ti_best - pq.jol_best).abs() < 0.011).mean():.1f}% (n={len(pq)})")

h("4. Finishing status (DNF reasons)")
st = q("""SELECT CASE WHEN status='Finished' OR status LIKE '+%' OR status='Lapped' THEN 'Finished/Lapped'
               ELSE status END s, COUNT(*) n FROM results WHERE session_type='race'
          GROUP BY 1 ORDER BY n DESC LIMIT 15""")
print(st.to_string(index=False))

h("5. Safety cars / VSC / red flags per season (races)")
sc = q("""SELECT season,
  COUNT(DISTINCT round) races,
  COUNT(DISTINCT CASE WHEN status='4' THEN round END) races_with_sc,
  COUNT(DISTINCT CASE WHEN status='6' THEN round END) races_with_vsc,
  COUNT(DISTINCT CASE WHEN status='5' THEN round END) races_with_red
FROM ti_track_status WHERE session='R' GROUP BY 1""")
print(sc.to_string(index=False))

h("6. Wet sessions (rain recorded, or intermediate/wet tyres used)")
wet = q("""SELECT l.season, l.round, rc.race_name, l.session,
  ROUND(100.0*SUM(rainfall=1)/COUNT(*),0) pct_laps_raining,
  ROUND(100.0*SUM(compound IN ('INTERMEDIATE','WET'))/COUNT(*),0) pct_laps_inter_wet
FROM ti_laps l JOIN races rc USING(season, round)
WHERE l.session IN ('R','Q','S','SQ')
GROUP BY 1,2,3,4 HAVING pct_laps_raining>=10 OR pct_laps_inter_wet>=10
ORDER BY 1,2""")
print(wet.to_string(index=False))

h("7. Sanity: wins / poles / podiums 2022-2026")
top = q("""SELECT d.given_name||' '||d.family_name driver,
  SUM(position=1) wins, SUM(position<=3) podiums, SUM(grid=1) started_p1, COUNT(*) starts
FROM results r JOIN drivers d USING(driver_id) WHERE session_type='race'
GROUP BY 1 ORDER BY wins DESC, podiums DESC LIMIT 10""")
print(top.to_string(index=False))
print("\n2026 wins by driver:")
print(q("""SELECT d.family_name driver, c.name team, COUNT(*) wins FROM results r
           JOIN drivers d USING(driver_id) JOIN constructors c USING(constructor_id)
           WHERE season=2026 AND session_type='race' AND position=1
           GROUP BY 1,2 ORDER BY wins DESC""").to_string(index=False))

h("8. 2026 grid and calendar checks")
print(q("""SELECT c.name team, GROUP_CONCAT(DISTINCT d.family_name) drivers, COUNT(DISTINCT round) races
           FROM results r JOIN drivers d USING(driver_id) JOIN constructors c USING(constructor_id)
           WHERE season=2026 AND session_type='race' GROUP BY 1 ORDER BY 1""").to_string(index=False))
print()
print(q("""SELECT r.round, r.race_name, r.circuit_id, s.location archive_location, r.date
           FROM races r LEFT JOIN ti_sessions s ON s.season=r.season AND s.round=r.round AND s.session='R'
           WHERE r.season=2026 AND (r.round BETWEEN 14 AND 17 OR s.location IS NULL)""").to_string(index=False))
