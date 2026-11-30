"""Step 4 summary: driver cards for the 2026 grid.

Usage: python scripts/summarize_step4.py   (after python -m f1model.cards)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from f1model.cards import LABELS, SKILLS  # noqa: E402
from f1model.db import connect  # noqa: E402

pd.set_option("display.width", 250)
con = connect()
cards = pd.read_sql_query("SELECT * FROM driver_cards", con)
w = pd.read_sql_query("SELECT * FROM driver_card_weights", con)
names = dict(con.execute("SELECT driver_id, family_name FROM drivers").fetchall())
grid = pd.read_sql_query("""SELECT driver_id, COUNT(*) starts, MAX(c.name) team FROM results r
    JOIN constructors c USING(constructor_id)
    WHERE season=2026 AND session_type='race' GROUP BY 1""", con)
cards["name"] = cards.driver_id.map(names)
c26 = cards[cards.driver_id.isin(grid.driver_id)]
conf_short = {"High": "", "Medium": "~", "Low": "?"}

print("=== Overall weights (Step 6: walk-forward 2023-26, skills estimated before each race) ===")
print("  " + ", ".join(f"{LABELS[s]} {v:.2f}" for s, v in zip(w.skill, w.weight)))

print("\n=== 2026 grid driver cards (rating 50-99; ~ = medium confidence, ? = low) ===")
cols = ["overall"] + SKILLS
t = c26.pivot(index="name", columns="skill", values="rating")[cols]
cf = c26.pivot(index="name", columns="skill", values="confidence")[cols]
disp = t.astype(str) + cf.map(lambda c: conf_short[c])
disp.columns = [LABELS[c] for c in cols]
disp.insert(0, "starts'26", disp.index.map(dict(zip(grid.driver_id.map(names), grid.starts))))
disp.insert(1, "team", disp.index.map(dict(zip(grid.driver_id.map(names), grid.team))))
print(disp.loc[t.sort_values("overall", ascending=False).index].to_string())

print("\n=== Confidence mix per skill (2026 grid) ===")
print(c26.groupby(["skill", "confidence"]).size().unstack(fill_value=0)
      .reindex(index=cols, columns=["High", "Medium", "Low"], fill_value=0).to_string())

print("\n=== Full detail: rating [range] confidence, evidence n ===")
for nm in t.sort_values("overall", ascending=False).index:
    r = c26[c26.name == nm].set_index("skill").loc[cols]
    print(f"{nm:12s} " + " | ".join(
        f"{LABELS[k]} {row.rating} [{row.lo}-{row.hi}] {row.confidence[0]}"
        for k, row in r.iterrows()))

print("\n=== All-population top 5 per skill (drivers with >=10 starts 2022-26) ===")
pop = cards[cards.in_population == 1]
for k in cols:
    top = pop[pop.skill == k].sort_values("est", ascending=False).head(5)
    print(f"  {LABELS[k]:10s} " + ", ".join(f"{a} {b}" for a, b in zip(top.name, top.rating)))
