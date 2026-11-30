"""Step 7: bookmaker odds - logging, margin removal, model vs market.

Log odds before a race (any format: decimal 2.5, fractional 5/2, American +150):
  python -m f1model.odds template 2026 23            -> data/odds/2026_23_pre.csv to fill in
  python -m f1model.odds load data/odds/2026_23_pre.csv --book bet365
  python -m f1model.odds add 2026 23 win VER=2.5 NOR=7/2 ANT=+150 --book bet365 [--stage post]
Compare / track:
  python -m f1model.odds compare 2026 23 [--stage pre]  model vs de-margined market
  python -m f1model.odds report                         all races with a result
  python -m f1model.odds restore                        reload data/odds/odds_log.csv +
                                                        data/forecasts/forecasts.csv into the DB
                                                        (new container: run once after the rebuild)

Markets: win (probabilities sum to 1), podium (3), points (10). Odds rows
are stored as logged in table `odds`; the market probability is derived on
read so the de-margining method can change.

De-margining ("power" by default): implied q_i = 1/odds; find k so that
sum q_i^k = number of places paid (1, 3 or 10), p_i = q_i^k. Bookmakers
shade long shots more than favourites (favourite-longshot bias) and the
power method takes more margin off long shots, unlike plain normalisation
("mult": p_i = q_i * places / sum q). For podium/points markets only part
of the field may be quoted -> drivers without odds are left out and the
places target is reduced by the model's probability for them.

The model side is the latest stored forecast (f1model.forecast) made before
the odds were logged, same stage.
"""
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from f1model import forecast as F
from f1model.db import ROOT, connect

ODDS_DIR = ROOT / "data" / "odds"
ODDS_LOG = ODDS_DIR / "odds_log.csv"     # committed source of truth (the DB is rebuildable)
COLS = ["logged_at", "season", "round", "stage", "bookmaker", "market", "driver_id",
        "odds_decimal", "odds_text"]
MARKETS = {"win": 1, "podium": 3, "points": 10}
PCOL = {"win": "p_win", "podium": "p_pod", "points": "p_pts"}
SCHEMA = """CREATE TABLE IF NOT EXISTS odds (
    logged_at TEXT, season INT, round INT, stage TEXT, bookmaker TEXT, market TEXT,
    driver_id TEXT, odds_decimal REAL, odds_text TEXT,
    PRIMARY KEY (logged_at, season, round, stage, bookmaker, market, driver_id))"""


# ------------------------------------------------------------------ parsing
def parse_odds(text) -> float:
    """Decimal odds from '2.5', '5/2', '+150', '-200', 'evens'."""
    t = str(text).strip().lower()
    if t in ("evens", "evs", "even"):
        return 2.0
    if "/" in t:
        a, b = t.split("/")
        return 1 + float(a) / float(b)
    if t.startswith("+"):
        return 1 + float(t[1:]) / 100
    if t.startswith("-"):
        return 1 + 100 / float(t[1:])
    v = float(t)
    if v <= 1:
        raise ValueError(f"decimal odds must be > 1: {text}")
    return v


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def driver_lookup(con, season, rnd):
    """name -> driver_id for the race's entrants (id, code, surname, full name, number)."""
    from f1model import sim as SIM
    e = SIM.entries_for(con, season, rnd)
    d = pd.read_sql_query("SELECT * FROM drivers", con).set_index("driver_id").reindex(e.driver_id)
    look = {}
    for did, r in d.iterrows():
        for key in (did, r.code, r.family_name, f"{r.given_name} {r.family_name}", r.permanent_number):
            if pd.notna(key):
                look[_norm(key)] = did
    return look


def resolve(look, name):
    k = _norm(name)
    if k in look:
        return look[k]
    hits = {v for kk, v in look.items() if k and (kk.startswith(k) or k in kk)}
    if len(hits) == 1:
        return hits.pop()
    raise KeyError(f"can't match driver '{name}'" + (f" (ambiguous: {sorted(hits)})" if hits else ""))


# ------------------------------------------------------------------ logging
def log_odds(con, season, rnd, stage, book, market, pairs, logged_at=None, log=True):
    """pairs: iterable of (driver name, odds text)."""
    if market not in MARKETS:
        raise ValueError(f"market must be one of {list(MARKETS)}")
    con.execute(SCHEMA)
    look = driver_lookup(con, season, rnd)
    ts = logged_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [(ts, season, rnd, stage, book, market, resolve(look, n), parse_odds(o), str(o))
            for n, o in pairs if str(o).strip() not in ("", "nan")]
    con.executemany("INSERT OR REPLACE INTO odds VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    if log:
        ODDS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=COLS).to_csv(ODDS_LOG, mode="a", index=False,
                                                header=not ODDS_LOG.exists())
    return len(rows)


def restore(con):
    """Reload the committed odds log (and forecast log) into the database."""
    con.execute(SCHEMA)
    n = 0
    if ODDS_LOG.exists():
        t = pd.read_csv(ODDS_LOG, dtype={"odds_text": str})
        con.executemany("INSERT OR REPLACE INTO odds VALUES (?,?,?,?,?,?,?,?,?)",
                        t[COLS].itertuples(index=False, name=None))
        n = len(t)
    con.commit()
    return n, F.restore(con)


def write_template(con, season, rnd, stage="pre"):
    from f1model import sim as SIM
    f = F.latest(con, season, rnd, stage)
    e = SIM.entries_for(con, season, rnd)
    d = pd.read_sql_query("SELECT driver_id, code, family_name FROM drivers", con).set_index("driver_id")
    t = pd.DataFrame({"driver": e.driver_id.map(d.family_name), "code": e.driver_id.map(d.code),
                      "team": e.constructor_id})
    if not f.empty:
        m = f.set_index("driver_id")
        t["model_win_%"] = (100 * e.driver_id.map(m.p_win)).round(1).values
        t["model_fair_win_odds"] = (1 / e.driver_id.map(m.p_win).clip(1e-4)).round(1).values
        t = t.sort_values("model_win_%", ascending=False)
    for mk in MARKETS:
        t[mk] = ""
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    p = ODDS_DIR / f"{season}_{rnd:02d}_{stage}.csv"
    t.to_csv(p, index=False)
    return p


def load_csv(con, path, book, logged_at=None):
    p = Path(path)
    season, rnd, stage = p.stem.split("_")
    t = pd.read_csv(p, dtype=str)
    n = 0
    for mk in MARKETS:
        if mk in t:
            n += log_odds(con, int(season), int(rnd), stage, book, mk,
                          zip(t.code.fillna(t.driver), t[mk].fillna("")), logged_at)
    return n


# ------------------------------------------------------------- de-margining
def demargin(odds, places=1, method="power"):
    q = 1 / np.asarray(odds, float)
    places = min(places, len(q) - 1e-9)
    if method == "mult" or places >= len(q):
        return np.clip(q * places / q.sum(), 0, 1)
    f = lambda k: np.sum(q ** k) - places
    k = brentq(f, 1e-3, 50) if f(1e-3) > 0 > f(50) else 1.0
    return np.clip(q ** k, 0, 1)


def overround(odds):
    return float(np.sum(1 / np.asarray(odds, float)))


def market_probs(con, season, rnd, stage=None, method="power"):
    """One row per (bookmaker, market, driver): latest odds logged, de-margined,
    with the matching model forecast attached."""
    con.execute(SCHEMA)
    q = "SELECT * FROM odds WHERE season=? AND round=?" + (" AND stage=?" if stage else "")
    o = pd.read_sql_query(q, con, params=[season, rnd] + ([stage] if stage else []))
    if o.empty:
        return o
    o = o[o.logged_at == o.groupby(["stage", "bookmaker", "market"]).logged_at.transform("max")]
    out = []
    for (st, bk, mk), g in o.groupby(["stage", "bookmaker", "market"]):
        f = F.latest(con, season, rnd, st, before=g.logged_at.max())
        if f.empty:
            f = F.latest(con, season, rnd, st)
        model = f.set_index("driver_id")[PCOL[mk]] if not f.empty else pd.Series(dtype=float)
        places = MARKETS[mk]
        unquoted = model.drop(g.driver_id, errors="ignore").sum() if mk != "win" else 0.0
        g = g.copy()
        g["implied"] = 1 / g.odds_decimal
        g["overround"] = overround(g.odds_decimal) / places
        g["market_p"] = demargin(g.odds_decimal, max(places - unquoted, 0.05), method)
        g["model_p"] = g.driver_id.map(model).values
        g["forecast_at"] = f.made_at.iloc[0] if not f.empty else None
        out.append(g)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------- comparison
def compare(con, season, rnd, stage=None):
    m = market_probs(con, season, rnd, stage)
    if m.empty:
        return m
    m["diff"] = m.model_p - m.market_p
    m["ev_per_unit"] = m.model_p * m.odds_decimal - 1         # expected return of a 1-unit bet at these odds
    return m.sort_values(["stage", "market", "bookmaker", "market_p"], ascending=[True, True, True, False])


def outcomes(con):
    r = pd.read_sql_query("""SELECT season, round, driver_id, position_order FROM results
        WHERE session_type='race'""", con)
    return r.set_index(["season", "round", "driver_id"]).position_order


DISAGREE = 0.05        # absolute probability gap counted as a disagreement


def report(con, method="power", value_edge=0.05):
    con.execute(SCHEMA)
    races = con.execute("SELECT DISTINCT season, round FROM odds").fetchall()
    fin = outcomes(con)
    rows = []
    for s, r in races:
        m = market_probs(con, s, r, method=method)
        if m.empty or (s, r) not in {(a, b) for a, b, _ in fin.index}:
            continue
        m["pos"] = [fin.get((s, r, d), np.nan) for d in m.driver_id]
        m["y"] = (m.pos <= m.market.map(MARKETS)).astype(float)
        rows.append(m)
    if not rows:
        print("no logged odds for races with a result yet")
        return None
    d = pd.concat(rows, ignore_index=True).dropna(subset=["model_p"])
    eps = 1e-4
    ll = lambda p, y: -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))
    d["ll_model"], d["ll_market"] = ll(d.model_p, d.y), ll(d.market_p, d.y)
    d["br_model"], d["br_market"] = (d.model_p - d.y) ** 2, (d.market_p - d.y) ** 2
    print(f"{d[['season', 'round']].drop_duplicates().shape[0]} races, {len(d)} priced outcomes "
          f"(market probabilities: {method} de-margining)\n")
    print("MODEL vs MARKET (lower = better)")
    print(d.groupby(["stage", "market"]).agg(n=("y", "size"), ll_model=("ll_model", "mean"),
          ll_market=("ll_market", "mean"), brier_model=("br_model", "mean"),
          brier_market=("br_market", "mean"), overround=("overround", "mean")).round(4).to_string())
    dis = d[(d.model_p - d.market_p).abs() >= DISAGREE].copy()
    if len(dis):
        dis["model_higher"] = dis.model_p > dis.market_p
        dis["model_right"] = np.where(dis.model_higher, dis.y == 1, dis.y == 0)
        print(f"\nDISAGREEMENTS (|model - market| >= {DISAGREE:.0%}): {len(dis)}; "
              f"model closer to the outcome in {dis.model_right.mean():.0%}; "
              f"log-loss gain vs market {(dis.ll_market - dis.ll_model).mean():+.4f} per outcome")
        print(dis.groupby(["market", "model_higher"]).agg(n=("y", "size"), mean_model=("model_p", "mean"),
              mean_market=("market_p", "mean"), happened=("y", "mean")).round(3).to_string())
    bets = d[d.model_p * d.odds_decimal - 1 >= value_edge]
    if len(bets):
        ret = (bets.y * bets.odds_decimal - 1)
        print(f"\nVALUE BETS (model EV >= {value_edge:.0%}, 1 unit each, at the logged odds): "
              f"{len(bets)} bets, {int(bets.y.sum())} won, P/L {ret.sum():+.2f} units, ROI {ret.mean():+.1%}")
    return d


# ---------------------------------------------------------------------- CLI
def main(a):
    con = connect()
    opt = lambda k, default=None: a[a.index(k) + 1] if k in a else default
    cmd = a[0]
    if cmd == "template":
        print(write_template(con, int(a[1]), int(a[2]), opt("--stage", "pre")))
    elif cmd == "load":
        print(f"{load_csv(con, a[1], opt('--book', 'unknown'))} odds rows logged")
    elif cmd == "add":
        season, rnd, market = int(a[1]), int(a[2]), a[3]
        pairs = [x.split("=", 1) for x in a[4:] if "=" in x and not x.startswith("--")]
        n = log_odds(con, season, rnd, opt("--stage", "pre"), opt("--book", "unknown"), market, pairs)
        print(f"{n} odds rows logged")
    elif cmd == "compare":
        m = compare(con, int(a[1]), int(a[2]), opt("--stage"))
        if m.empty:
            print("no odds logged for this race")
            return
        for (st, mk, bk), g in m.groupby(["stage", "market", "bookmaker"]):
            print(f"\n{st}-quali {mk} | {bk} | overround {g.overround.iloc[0]:.3f} | "
                  f"forecast {g.forecast_at.iloc[0]}")
            print(g[["driver_id", "odds_text", "implied", "market_p", "model_p", "diff", "ev_per_unit"]]
                  .round(3).to_string(index=False))
    elif cmd == "restore":
        n, nf = restore(con)
        print(f"restored {n} odds rows and {nf} forecast rows")
    elif cmd == "report":
        report(con, method=opt("--method", "power"))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
