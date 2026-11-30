"""Walk-forward simulator contexts: for each race, fit everything on data up to
the previous race only (no leakage) and pickle it to cache/ctx/<season>_<round>.pkl.
Used to tune simulator constants and for the Step 6 backtest.

usage: python -m scripts.build_contexts WORKER N_WORKERS SEASON [SEASON ...]
"""
import pickle
import sys
import time

from f1model import sim as SIM
from f1model.db import CACHE_DIR, connect

OUT = CACHE_DIR / "ctx"


def path(season, rnd):
    return OUT / f"{season}_{rnd:02d}.pkl"


def load(season, rnd):
    with open(path(season, rnd), "rb") as f:
        return pickle.load(f)


def main(worker, n_workers, seasons):
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    races = [tuple(r) for r in con.execute(
        f"""SELECT DISTINCT season, round FROM results WHERE session_type='race'
            AND season IN ({",".join(map(str, seasons))}) ORDER BY 1, 2""")]
    for i, (s, r) in enumerate(races):
        if i % n_workers != worker or path(s, r).exists():
            continue
        t = time.time()
        ctx = SIM.build_context(con, SIM._until_before(con, s, r))
        tmp = path(s, r).with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(ctx, f)
        tmp.rename(path(s, r))
        print(f"{s} R{r}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(a[0], a[1], a[2:])
