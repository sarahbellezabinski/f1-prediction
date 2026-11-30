"""Step 2 summary: track types and overtaking difficulty.

Usage: python scripts/summarize_step2.py   (after track_types + overtaking)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from f1model.db import connect  # noqa: E402

pd.set_option("display.width", 220)
con = connect()
tf = pd.read_sql_query("SELECT * FROM track_features", con)
od = pd.read_sql_query("SELECT * FROM overtaking_difficulty", con)
df = tf.merge(od, on="circuit_id", how="left")

print("=== Track types (k=5, Ward clustering on 8 standardized features) ===")
cols = ["circuit_id", "avg_speed", "full_throttle_share", "longest_flat_m",
        "slow_per_km", "medium_per_km", "fast_per_km", "mean_corner_speed",
        "n_sessions", "source"]
for t, g in df.groupby("track_type"):
    print(f"\n-- {t}  (n={len(g)})")
    print(g[cols].sort_values("avg_speed").round(2).to_string(index=False))

print("\n=== Type averages ===")
print(df.groupby("track_type")[["avg_speed", "full_throttle_share", "longest_flat_m",
                                "slow_per_km", "fast_per_km", "mean_corner_speed",
                                "adj_pass_prob"]].mean().round(3).to_string())

print("\n=== Overtaking difficulty (adjusted pass prob per opportunity: 0.6s behind, "
      "0.2% faster, equal tyres, 2025 race) ===")
o = df[["circuit_id", "track_type", "races", "opportunities", "passes",
        "raw_pass_rate", "adj_pass_prob", "difficulty"]].sort_values("adj_pass_prob")
o["raw_pass_rate"] = (o.raw_pass_rate * 100).round(1)
o["adj_pass_prob"] = (o.adj_pass_prob * 100).round(1)
print(o.to_string(index=False))
