"""Step 6 report: walk-forward backtest 2023-2026 -> data/step6_summary.txt"""
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from f1model import backtest as B
from f1model import pace as P
from f1model.db import ROOT, connect

COLS = ["win_ll", "win_brier", "pod_brier", "pod_ll", "pts_brier", "pts_ll", "pos_ll", "pos_rmse"]
ORDER = ["final_post", "model_post", "base_grid", "final_pre", "model_pre", "base_lastrace"]


def table(d):
    sc = B.score(d)
    return sc.reindex([m for m in ORDER if m in sc.index])


def main():
    con = connect()
    d = B.load_preds(con)
    wet = P.wet_sessions(con)
    d["wet"] = [(s, r, "R") in wet for s, r in zip(d.season, d["round"])]
    pd.set_option("display.width", 160)
    buf = io.StringIO()
    with redirect_stdout(buf):
        n = d[["season", "round"]].drop_duplicates()
        print(f"STEP 6 - walk-forward backtest: {len(n)} races 2023-2026 "
              f"({d[d.wet].drop_duplicates(['season', 'round']).shape[0]} wet)")
        print("Each race predicted from a context fitted only on earlier races; 10k sims.")
        print("Lower is better for every score. win_ll = -log P(actual winner);")
        print("pod/pts = podium / points (binary per driver); pos_ll = -log P(exact finishing position).")
        print("final_post = geometric pool sim^0.7 x grid-baseline^0.3, sharpened ^1.1; final_pre = 0.9 sim + 0.1 last-race baseline (chosen on 2023-24).\n")
        print("ALL RACES"); print(table(d)[COLS].round(4).to_string()); print()
        for s in sorted(d.season.unique()):
            print(f"{s}"); print(table(d[d.season == s])[COLS].round(3).to_string()); print()
        print("OUT-OF-SAMPLE for the blend weights (2025-26)")
        print(table(d[d.season >= 2025])[COLS].round(4).to_string()); print()
        for w, lab in ((False, "DRY"), (True, "WET")):
            print(lab); print(table(d[d.wet == w])[COLS].round(3).to_string()); print()
        for m in ("final_post", "final_pre"):
            for ev in ("win", "pod", "pts"):
                print(f"calibration {m} {ev}: predicted vs observed")
                print(B.calibration(d, m, ev).round(3).to_string()); print()
        g = d[(d.model == "final_post") & (d.grid == 1)]
        print(f"pole-sitter: P(win) mean {g.p_win.mean():.3f}, actual win share {(g.finish == 1).mean():.3f}")
        f = d[d.model == "final_post"]
        fav = f.loc[f.groupby(["season", "round"]).p_win.idxmax()]
        print(f"model favourite (after quali) won {(fav.finish == 1).mean():.3f} of races "
              f"(mean P {fav.p_win.mean():.3f})")
        fp = d[d.model == "final_pre"]
        fav = fp.loc[fp.groupby(["season", "round"]).p_win.idxmax()]
        print(f"model favourite (before quali) won {(fav.finish == 1).mean():.3f} of races "
              f"(mean P {fav.p_win.mean():.3f})")
        print("\nbiggest misses after quali (lowest P given to the winner):")
        w = f[f.finish == 1].nsmallest(10, "p_win")
        races = dict(((s, r), n) for s, r, n in con.execute("SELECT season, round, race_name FROM races"))
        for r in w.itertuples():
            print(f"  {r.season} R{r.round:02d} {races[(r.season, r.round)][:28]:28s} {r.driver_id:16s} "
                  f"grid {r.grid:2d}  P(win) {r.p_win:.3f}{'  (wet)' if r.wet else ''}")
    text = buf.getvalue()
    (ROOT / "data" / "step6_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
