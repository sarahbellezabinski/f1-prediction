# F1 Prediction Model — Project Plan

## Goal
Predict F1 race outcomes as calibrated probabilities (win, podium, points, finishing position distribution) by separating car performance from driver skill, then simulating races lap by lap. Also produce driver skill cards (50–99 ratings) and a "driver swap" tool.

## Data sources
- FastF1 (Python library): lap-by-lap timing, positions, tyre compounds/stint info, telemetry (speed, throttle), session data for practice, qualifying, race.
- Jolpica API (Ergast successor): historical results, qualifying, grid, finishing status (DNF reasons).
- Open-Meteo: race-day weather forecasts (mainly rain probability, also temperature).
- Seasons: 2022–2026 to start. 2026 is a major regulation reset.
- Store everything in a local SQLite database. Cache FastF1 downloads.

## Core principles
- Always separate CAR from DRIVER. Driver skill = performance relative to teammate; teammate chains put all drivers on one scale.
- Use percentage gaps (e.g., % slower than fastest) so tracks of different lengths are comparable.
- Use Bayesian/statistical methods with shrinkage so small samples (rookies, few wet races) don't produce extreme ratings.
- 2026 reset: car strength gets a wide/uncertain prior at the start of 2026; driver skill carries over from earlier seasons. Car strength drifts race-to-race to capture upgrades.
- No data leakage: when predicting a race, only use information available before that race.
- Keep things simple first; add complexity only if it improves the backtest.
- After each step, show summaries/sanity checks (e.g., top 10 lists) and flag anything surprising.

## Build steps

### Step 1 — Data
Download and store results, qualifying, grid positions, finishing status, and lap-by-lap race/quali/practice data (lap times, positions, gaps, tyre compound, tyre age, pit stops, track status like safety car/VSC, wet/dry) for 2022–2026. Summarize what we have and any gaps.

### Step 2 — Track types
Group circuits into ~4–6 types using telemetry features (average/min corner speeds, share of lap at full throttle, longest straight, number of slow corners, etc.). Also compute a per-track overtaking difficulty score from historical position changes. Show the groupings so I can sanity check them.

### Step 3 — Core pace model
Fit a model: performance = car strength (per team, per season, per track type, drifting through the season) + driver skill + noise. Separate quali pace and race pace. Handle the 2026 reset as described above. Show estimated car strength and driver skill rankings.

### Step 4 — Driver cards (ratings 50–99)
Compute each skill relative to teammate/car, with shrinkage, then convert to 50–99 by percentile among drivers (99 = best). Show a confidence level for each rating.
- Quali / one-lap pace: qualifying gap to teammate (%).
- Race pace: clean-air, fuel-corrected lap times vs teammate, excluding traffic laps.
- Tyre management: lap-time degradation slope over stints vs teammate on same compound.
- Defence: when a car starts a lap within ~1s behind, how often the driver is still ahead next lap — adjusted for attacker's pace advantage, overtaking aids, and track difficulty.
- Attack / overtaking: when within ~1s behind another car, how often the driver gets past — same adjustments.
- Wet weather: pace vs teammate in wet sessions compared to the driver's dry gap (expect low confidence).
- Awareness: crashes/collisions/penalties per 1,000 km, trying to separate at-fault incidents.
- Race craft: starts and lap-1 position changes, adjusted for grid position.
- Overall rating: weighted combination, weights based on how much each skill predicts results in the backtest.

### Step 5 — Battle-level race simulator (Monte Carlo)
Lap-by-lap simulation run 10,000+ times per race:
- Each car's pace for the day drawn from the pace model with uncertainty.
- Start / lap 1 position changes from race craft ratings and grid slot.
- When a car is within ~1s of the car ahead, pass probability depends on attacker's attack rating, defender's defence rating, pace gap, dirty air, and track overtaking difficulty.
- Tyre degradation from tyre management rating; simple pit strategy.
- Random DNFs (team reliability + driver awareness), safety cars (track-specific rates), and rain (from Open-Meteo forecast; rain increases noise and weight on wet skill).
- Output: probabilities for win, podium, points, and full position distribution per driver.

### Step 6 — Backtest
Walk forward through past races (predict a race using only prior data, then add it and move on). Score with log loss and Brier score, check calibration, and compare to the baseline "finish in grid order." Report results both before qualifying and after qualifying. If the model doesn't beat the baseline, fix it before moving on.

### Step 7 — Betting market comparison
Compare model probabilities to bookmaker odds (converted to probabilities with the bookmaker margin removed). Track where the model disagrees with the market and who turns out right. Build a simple way for me to log odds before each race, since free historical odds are hard to find.

### Step 8 — Driver swaps
Tool to put any driver in any car and simulate races or a full season, using the separated car and driver estimates. Output expected points, wins, and finishing position distribution vs the real pairing.

## Later ideas (not now)
- 2026 energy management / battery deployment rating from speed and throttle telemetry.
- Live in-race probability updates.

## Working agreement
- Do one step at a time, then stop for review.

## Data notes
- 2026 round 16 "Bahrain Grand Prix in Malaysia" was run at Sepang (circuit = Sepang, not Bahrain) because Bahrain was unsafe to host; Bahrain was the nominal host. Treat it as a Sepang race for track features / track type.
- F1 live-timing archive (FastF1 source) needs an F1TV subscription token (all years). Token is injected by the environment's network proxy as a Bearer header for livetiming.formula1.com; it expires and must be refreshed.
- F1TV token attempt was rejected by F1 (401). Fallback chosen: TracingInsights public GitHub archives (github.com/TracingInsights/2022..2026), which are FastF1 exports: per-session laptimes.json (compound, tyre life, stint, track status, position, pit in/out, deleted laps, per-lap weather incl. rainfall), rcm.json (race control: SC/VSC/flags/penalties), weather.json, corners.json, per-lap telemetry, overtakes. Verified complete for every GP 2022–2026 (through Qatar 2026). Third-party mirror: cross-check against Jolpica. Skip radio mp3s; pull telemetry only when needed (Step 2).
- Jolpica: ~500 req/hour anonymous; ingest is cached + resumable (`python -m f1model.ingest_jolpica`).

- Jolpica DNF reasons are only specific for 2022 (+ a few 2023). From mid-2023 on every DNF is just "Retired" -> for Step 4 awareness, derive crash vs mechanical from ti_rcm (incident/collision/penalty messages name car numbers) and track status.
- Archive quirks: race laps include the partial lap a car retired on (no time/position) -> count laps with position NOT NULL. Last-lap position = on-road order; Jolpica results = official classification after penalties (they differ for ~15% of finishers; keep both). SC laps often have no lap time. Practice/quali laps have no position.
- Tyre data gaps (whole stints missing, stint numbers also wrong) are recorded in `data_flags`; exclude those races from tyre analysis. Not imputed.
- 2026 mid-season changes seen in data: Hadjar out R12–14 (Lawson to Red Bull, Tsunoda in RB); Ocon out from R19 (Hirakawa R19, Camara R20–22).

## Code layout
- `f1model/db.py` — SQLite schema/connection (`data/f1.sqlite`).
- `f1model/ingest_jolpica.py` — schedule, race/sprint results, quali, grid, status, pit stops (`--laps` also pulls Jolpica lap times; not needed). Cached in `cache/jolpica.sqlite`.
- `f1model/ingest_tracinginsights.py` — sparse-clones archives into `external/ti<year>/`, loads ti_* tables, links driver_id, writes data_flags. Needs Jolpica schedule loaded first.
- `scripts/summarize_step1.py` — coverage / quality / cross-check report (output saved to `data/step1_summary.txt`).
- Refresh after a new race: `python -m f1model.ingest_jolpica 2026 && python -m f1model.ingest_tracinginsights 2026`.

## Progress log
- Step 1 (data) DONE 2026-11-30, awaiting review. 2022–2026 through Qatar 2026 (R22). Abu Dhabi (R23, 6 Dec) not yet run.
