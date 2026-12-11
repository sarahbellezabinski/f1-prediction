# F1 Prediction Model — Project Plan

## Goal
Predict F1 race outcomes as calibrated probabilities (win, podium, points, finishing position distribution) by separating car performance from driver skill, then simulating races lap by lap. Also produce driver skill cards (50–99 ratings) and a "driver swap" tool.

## Data sources
- FastF1 (Python library): lap-by-lap timing, positions, tyre compounds/stint info, telemetry (speed, throttle), session data for practice, qualifying, race.
- Jolpica API (Ergast successor): historical results, qualifying, grid, finishing status (DNF reasons).
- Open-Meteo: race-day weather forecasts (mainly rain probability, also temperature).
- Seasons: 2018–2026 (2018–2021 added after Step 3 review to strengthen teammate chains). 2022 and 2026 are major regulation resets.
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

## Step 2 decisions / findings
- Track features averaged over 2022–25 dry qualis (one regulation era). 2026-only circuits (madring, sepang) are mapped onto the 2022–25 scale via per-feature linear fit on circuits raced in both 2025 and 2026 (feature corr 0.64–1.0).
- corners.json is empty for madring & sepang -> corners detected from x/y heading change (validated vs official markers: slow/med/fast per-km corr 0.98/0.89/0.89).
- Corners where throttle never drops below 95% are "flat kinks", not corners. Bands: slow <130, medium 130–200, fast >=200 km/h.
- k=5 track types: slow_twisty, mixed, medium_speed, street_straights, high_speed. Silhouette only ~0.3 (tracks are a continuum) -> pace model should shrink type effects toward the overall car strength.
- Overtaking: 27k opportunities, 12.2% pass. Difficulty stable within 2022–25 (split-half rank corr 0.83) but only 0.41 vs 2026 (no DRS, new rules) -> consider an era-specific overtaking term in Step 5 if the backtest supports it.
- Covariates (log-odds): gap -4.9/s, pace +1.13 per 1% faster, tyre +1.0 per 10 laps fresher; season effect 2025 -0.4 vs 2022, 2026 ~= 2022.

## Step 3 decisions / findings
- Units: y = 100*ln(lap time) (~%); tables store + = faster. Model: event effect + car[team,season,round] (random walk) + car_type[team,season,type] + driver[driver,season] (+ noise). Separate quali and race fits (`HYPER_Q`, `HYPER_R` in pace.py).
- Quali obs = Jolpica Q1/Q2/Q3 times with a per-(race,segment) effect (absorbs track evolution). Wet qualis dropped.
- Race obs = stage-1 per race: clean-air (>=2 s), green, no-pit dry laps; fuel fixed at -0.060 %/lap (median of 99 races; sprints can't separate fuel from tyre age); compound + compound x tyre-age per race; compounds used by <3 drivers dropped. 109/114 races + 13/27 sprints usable (others wet or too few clean-air laps).
- Team lineage: alphatauri->rb, alfa->sauber->audi. 2026 carry-over sd 1.5% (reset), normal winter 0.2/0.35%.
- Hyper-params tuned one-step-ahead (every 3rd race 2023-26). Model RMSE vs naive "same gaps as last race": quali 0.370 vs 0.487 %, race 0.456 vs 0.560 %.
- Track-type effects help quali only slightly and race not at all -> kept small (tau 0.05).
- Tested faster skill change for young drivers (young_step) -> no improvement, left off. Consequence: fast-improving youngsters (Antonelli 2026) lag in ratings.
- Car/driver split for Red Bull rests on Verstappen's teammates (Pérez, Tsunoda, Lawson, Hadjar); Mercedes drivers all rate below-average in race pace, so Mercedes' car absorbs it.

## 2018–2021 extension (after Step 3 review)
- Why: driver-pair levels were weakly anchored (e.g. McLaren linked to the field only via Ricciardo 2022), so shrinkage pulled strong pairs toward average and credited the car. Older seasons add links (Norris–Sainz, Ricciardo–Verstappen/Hülkenberg, Russell–Latifi, Hamilton–Bottas, Leclerc–Vettel, Gasly–Albon/Kvyat...).
- Effect: pair-level sd down 10–22% (McLaren 0.144->0.117). One-step-ahead error neutral for 2023–25, better for 2026 quali (0.429->0.414). Norris quali 0.09->0.21, Piastri -0.03->+0.08.
- Not added: pre-2018 (no lap data; mostly helps veterans; old data says little about today). Could add quali-only 2014–17 if the backtest shows veterans misplaced.
- Data notes: 2018 Australia has no timing in the archive (Jolpica results/quali only). 2021 "Sprint Qualifying" folders are sprint races (loaded as S). Canada 2018 (flag shown early, official = lap 68) and Belgium 2021 (1 counted lap) differ from archive lap counts — real-world quirks.
- Track features still from 2022–25 cars; pre-2022-only circuits mapped via circuits shared with 2022–25 and assigned to the nearest existing type (clusters unchanged). Istanbul: no dry quali -> track_type unknown. 2020 Sakhir GP (outer loop) shares circuit_id 'bahrain'.
- Overtaking difficulty still fitted on 2022+ only (older cars: much worse dirty air).
- Pace: lineage force_india/racing_point->aston_martin, toro_rosso->rb, renault->alpine; reset_seasons=(2022, 2026). Driver skill step is small (quali 0.05/season), so historical ratings of veterans are smoothed toward their recent level.

## Step 4 decisions / findings (driver cards)
- Recency weighting for event-based skills: 0.5 ** ((latest season - season) / 2).
- Quali/race pace = Step 3 latest-season driver skill. Tyres = per-stint deg slope (%/lap of tyre age, clean laps gap>=1.5 s), Gaussian model with race x compound FE + team-season (car) + driver.
- Attack/defence: logistic pass model with attacker & defender driver effects AND attacker/defender car (team-season) effects. Without car terms, 2026 straight-line/energy deficits were blamed on drivers (Alonso passed 35% in the 2026 Aston). Driver prior sd 0.3 log-odds chosen by grouped 4-fold CV (0.2-0.35 best; driver effects do improve CV log loss vs none). Track/season/covariate terms get a wide N(0,5^2) prior.
- Wet = wet gap to teammate minus usual dry gap (quali last common segment; race inter/wet laps same lap), Gaussian pairwise model, prior sd 0.3%.
- Awareness = at-fault rate per km vs season average, Gamma(4,4) prior on rate ratio. Events = collision-type steward penalties (rcm) + 0.5 x P(crash) per DNF. P(crash) known for specific statuses; for 2023+ "Retired" a classifier trained on 2018-22 known DNFs (CV AUC 0.73). rcm penalty coverage is thinner in 2018-21. -> mostly Low confidence.
- Race craft = lap-1 positions gained, FE grid slot + race, numeric car race pace, driver RE (prior sd 0.6 positions).
- Ratings: percentile among drivers with >=10 race starts 2022-26 (31 drivers) -> 50..99. Range = rating at est +- 1 sd. Confidence = reliability 1 - sd^2/(var(est)+mean(sd^2)): High >= 0.6, Medium >= 0.3.
- Overall weights PROVISIONAL (in-sample NNLS of teammate finish diff on skill diffs, R^2 0.10): race pace .41, quali .16, wet .15, race craft .12, awareness .09, attack .07, tyres 0, defence 0. Final weights from Step 6 backtest.
- Awareness REMOVED from the card (user decision, split-half reliability 0.30); still computed in skills.py for simulator incident rates. Overall weights now: race pace .50, wet .19, quali .15, race craft .11, attack .05, tyres 0, defence 0 (provisional).
- Split-half reliability (odd vs even rounds, Spearman-Brown to full data): race pace .92, quali .84, race craft .77, wet .73, defence .51, attack .50, tyres .49, awareness .30. Improvement ideas: sector-line battles (s1T/s2T/s3T order -> 3x battle opportunities), practice long runs for tyre deg & race pace, sprint-quali laps for quali; prioritise by Step 6 backtest weights.
- Attack/defence now use battles at all 3 timing lines per lap (`overtaking.sector_opportunities`: crossing time of sector line = previous lap end + s1 (+s2)); 124k opportunities vs 40k finish-line-only; track effect per circuit x segment. Driver prior 0.3 (CV optimum 0.2-0.3 again). Reliability averaged over 5 race splits: attack ~0.55 -> ~0.66, defence ~0.52 -> ~0.46 (no gain, within noise; defence seems a weak / low-variance skill). Overall weights now: race pace .54, wet .18, quali .13, race craft .12, attack .03.
- Surprises flagged to user: Alonso & Leclerc low defence (vs teammates), Antonelli/Lindblad very high attack/defence (low confidence), Hamilton wet only 74, Mercedes drivers low overall (Step 3 chain).

## Step 5 decisions / findings (simulator)
- `f1model/sim.py`: vectorised Monte Carlo (10k sims ~3 s/race; context fit ~100 s via `build_context(con, until)`). `predict_race(con, season, round, after_quali=True, rain_prob=...)`.
- Calibrated pieces: joint car/driver pace draw (`pace_joint`; independent car draws overstated relative uncertainty), quali surprise shifts race pace (QUALI_BETA 0.33, one-step-ahead 2023-26, corr 0.25), empirical lap-1 gains per grid slot, failed-pass follow gaps (71% stay, next gap 0.38+0.42*gap), dirty air 0.10% within 2 s, covering the undercut, SC restart spacing 0.5-1.2 s.
- Realism vs real 2026 (context fitted to R21, i.e. leaky — mechanics check only): positions moved 2.84 vs 2.96 OK; pass conversion 14% vs 15.5% OK; battles 269 vs 206/race (high); DNFs 3.3 vs 4.3 (low); **pole-sitter wins 45% vs 67-68% real (2025 & 2026) — main open issue**. Ablations: no single feature explains it (SC +6pts, pit timing +6pts, quali evidence -8pts if removed). Next: compare P(lead after lap 1) and P(win | led lap 1) sim vs real (real 2022-26 pole leads lap 1 ~72%), then fix; then Step 6.
- Pole-sitter investigation (session 2, 2025-26 dry races): real pole leads lap 1 75% / sim 70% (OK). Lap-1 gaps were a flat 0.45 s -> now resampled from history by position (real ~1.1 s P1-P2, ~0.5 s midfield); fixes early laps (lap-1 leader still leads at lap 5: sim 93% = real 92.5%). On-track lead passes sim 0.70 vs real 0.64/race (OK). Remaining loss was pit cycle + mean pace: model's race pace ranks the pole-sitter fastest in only 54% of races (e.g. Verstappen 2025 poles ranked 3rd but won).
- Walk-forward contexts cached: `python -m scripts.build_contexts W N SEASONS` -> `cache/ctx/<s>_<r>.pkl` (~65 s each; 2025-26 built). Tuning: `python -m scripts.tune_sim NAME=VAL,...` (win LL, podium Brier, position LL on dry races).
- Tuned (40 dry races 2025-26): QUALI_BETA 0.33 -> 0.6; front-runner (grid <= 6) pit-timing sd 0.03 (measured 0.058; also proxies protecting track position). Win LL 1.103 -> ~0.99, podium Brier 0.0665 -> 0.0653, position LL 2.561 -> 2.563. Simulated pole win 46% -> 53% (real 67.5%, SE ~7%). Higher beta (1.0-1.5) improves win LL further but hurts position LL / podium Brier -> not adopted. Stronger undercut-cover rule: no effect. Small sample: re-check in Step 6 on 2023-24 too.
- DNFs: per-lap hazard now compounds to the per-race rate (was ~10% short). Walk-forward DNFs/race: 2025 sim 2.10 vs real 2.12; 2026 3.60 vs 3.91 (model slow to learn worse new-rules reliability). Battles/race still high - diagnosed, not fixed (see below).
- Weather: `f1model/weather.py` (Open-Meteo forecast + archived forecasts). Hosts are allowed in the personal cloud environment "f1-prediction" (created for this repo) but NOT in the session that built Step 5 — start new sessions on "f1-prediction".

## Step 6 decisions / findings (backtest)
- `f1model/backtest.py`: 92 races 2023-26, 10k sims, pre- and post-quali, from walk-forward contexts -> table `backtest_preds`; report `python -m scripts.summarize_step6` -> `data/step6_summary.txt`. `--baselines-only` recomputes baselines without sims.
- Baselines: grid = empirical P(finish | grid slot) from earlier races (2018+, add-one, Sinkhorn-balanced; table covers 24 slots for 22-car 2026); lastrace = same table on previous race's finishing order (pre-quali baseline).
- Rain in backtest = circuit wet-race climatology (shrunk, prior 4 races): archived Open-Meteo "forecasts" are near-same-day analyses (2025 Australia = 1.0) and would leak. Entry list = actual starters (small pre-quali leak).
- Raw simulator tails too thin (drivers given <5% scored points/podium 2-3x more often). Fix: pool with the baseline. Linear 15% pooling lifted tails but cost the favourite (P 0.59 vs won 0.70). Final after quali = geometric pool sim^0.7 x grid^0.3, sharpened ^1.1, Sinkhorn per race; before quali = 0.9 sim + 0.1 last-race (geo gave nothing pre-quali on 2023-24). Chosen on 2023-24, checked on 2025-26.
- Results (all races, final_post vs base_grid, after new-team fix): win LL 1.021 vs 1.439, podium Brier 0.0638 vs 0.0699, points Brier 0.143 vs 0.164, position LL 2.51 vs 2.66, exp-pos RMSE 4.09 vs 4.45. (After the model upgrade below: win LL 1.024, podium .0638, points .1419, position LL 2.501.) Beats baseline in every season (2025 podium/points only marginally) and in wet races. Pre-quali final beats lastrace baseline everywhere and even the post-quali grid baseline on points/position.
- Front-of-grid: separate QUALI_BETA for grid <= 1/3/6 tested -> helps 2025-26 win LL but hurts every 2023-24 score (2023-24 pole win already calibrated 56% vs 57.5%) -> not adopted (code removed). PACE_SCALE < 1: same pattern. Favourites now P 0.587 vs won 0.663 (was 0.556), pole P 0.553 vs 0.609.
- Pre-quali favourite: by season P/won 2023 .51/.86, 2024 .40/.33, 2025 .32/.21, 2026 .31/.23; pooled .38/.40 -> no consistent bias, left as is. 2026 misses mostly the right car, wrong teammate (Russell picked, Antonelli won; fast-improving rookie lags, Step 3).
- FIXED new-team bug: a team with no car data was predicted at raw car value 0, but the car level is not pinned in the fit (drifts with event effects; in 2026 0 was ~4.8% quali / 2.1% race faster than the field) -> Cadillac/Perez pre-quali favourite at 2026 R1. Now `pace.field_car_ids`: new team = average of current teams' latest car states (sd_new kept), in pace.predict and sim.pace_joint (dead sim.pace_components removed). Only 2026 R1 affected in the backtest; 2026 final_post win LL 1.083 -> 1.020. Real Cadillac was slowest (n=1 hint that new teams start at the back; not modelled).
- Battles (dry 2025-26, same definition): sim 278 vs real 239/race, passes 35 vs 31, conversion right (12.6% vs 12.8%). Cause: too many SHORT episodes (sim 149 episodes x 1.86 laps vs real 90 x 2.66). Not pace spread (sim 1.00% vs real 0.94%), not lap noise (real gap change sd 0.42 s > sim 0.32 s), not SC restarts / laps 2-3. Real gap after a pass median 1.15 s (only 38% reverse battle next lap) vs sim fixed 0.2 s margin. Tried: empirical post-pass gap (battles 260, passes 28 too few, backtest slightly worse), half of it (269, passes OK, backtest mixed), heavy-tailed slow laps (no effect) -> all reverted (no backtest gain).
- DNFs 2026: mechanical right on average (2.33 vs 2.33, lags early-season), crashes low (1.28 vs 1.58). Weighting the current season for crash rate helps 2026 but over-predicts 2023-25 (already 1.26-1.33 vs real 1.01-1.23) -> not changed; 2026's higher crash rate wasn't knowable in advance.
- Card overall weights now from walk-forward skills (cards.backtest_weights, 903 teammate pairs 2023-26, R^2 0.129): quali .47, race pace .32, tyres .11, attack .07, wet .03, defence 0, race craft 0. Bootstrap (by race): quali .29-.62, race pace .13-.49 always > 0; tyres > 0 in 94%, attack 84%, wet 64%, race craft 25%, defence 19%. The in-sample wet .18 / race craft .12 were overfit. Biggest card moves: Hadjar 81->94, Albon 86->79, Alonso 92->89.

## Step 7 decisions / findings (betting market)
- No free historical odds -> nothing to compare yet; tooling is ready and the comparison grows as odds are logged. Nothing fabricated.
- `f1model/forecast.py`: stores timestamped forecasts (same recipe as backtest final_pre/final_post) in table `forecasts` AND appends to committed `data/forecasts/forecasts.csv`. Post-quali grid from the qualifying table (`--grid VER=6,HAM=0` for penalties / pit lane). Rain: Open-Meteo forecast within 16 days (uncalibrated max hourly precip probability), else circuit climatology.
- `f1model/odds.py`: odds in any format (2.5, 5/2, +150, evens); markets win/podium/points; name matching by code/surname/number. Stored in table `odds` AND committed `data/odds/odds_log.csv`. New container: `python -m f1model.odds restore` after the data rebuild.
- De-margining: power method by default (removes more margin from long shots = favourite-longshot bias), `--method mult` = plain normalisation. Partial podium/points markets: unquoted drivers' model probability subtracted from the places target.
- Report: model vs market log loss / Brier per stage x market; disagreements (|diff| >= 5 pts) and who was right; hypothetical 1-unit value bets where model EV >= 5% (P/L, ROI). Model side = latest forecast made before the odds were logged, same stage.
- Workflow per race: refresh data -> `python -m f1model.forecast 2026 23 --pre` -> `python -m f1model.odds template 2026 23` -> fill `data/odds/2026_23_pre.csv` -> `python -m f1model.odds load data/odds/2026_23_pre.csv --book NAME`; after quali repeat with stage post (`forecast 2026 23`, `template 2026 23 --stage post`); after the race `python -m f1model.odds report`.

## Step 8 decisions / findings (driver swaps)
- `f1model/swap.py`: `python -m f1model.swap 2026 swap VER RUS [--rounds 20-23] [--sims N]`, `put A B` (A takes B's seat, B out; A may be off-grid, e.g. vettel). Several ops at once.
- Swap = edited entry list (car pace/reliability from the team, all skills/crash rate from the driver); simulated pre-quali so quali is re-simulated. Real and swapped line-ups use the same seeds/context/conditions -> difference = swap effect. Context = full fit to the last completed race (cached `cache/ctx_full_*.pkl`). Raw sim (no baseline pooling - baseline ignores the driver). Past races: rain = 1 if the race was wet; future: climatology. Sprints excluded. Season distribution = per-sim sum over races (shared season draws, see Russell section); p_most_points = share of sims where the driver tops GP points.
- Real line-up sim vs actual 2026 GP points (23 sim races vs 22 run): VER 296 vs 296, ANT 359 vs 396, RUS 323 vs 248 (sim too high).
- Examples (`data/step8_examples.txt`, 2000 sims): VER<->RUS: VER in Mercedes 487 pts, 17.7 wins, tops points in ~100% of sims; RUS in Red Bull 120 (Hadjar 139 in same car). NOR<->LEC: NOR in Ferrari 348 (LEC real 291), LEC in McLaren 222 (NOR real 267).
- Caveat: swap size = Step 3 race-pace gaps, e.g. VER +0.69% vs RUS -0.14% (0.83% ~0.75 s/lap), which rest on the Red Bull teammate chain and Mercedes' drivers rating low (Step 3 note). Treat big swaps as the model's view, not fact.

## Russell / Mercedes investigation (after Step 8)
- Season sim (full context) 2026: RUS 309 vs actual 248, ANT 344 vs 396 (22 races). Actual ANT-RUS gap 148 = 97.7th pct of sim (mean 35). H2H expected 12.4/22, actual 16.
- Pace is NOT overrated: raw 2026 clean-air race gap RUS slower 0.14% (median 0.09), model 0.10%. Quali grid equal (avg 3.95 vs 3.91). Gap = DNFs (RUS 3, ANT 1, ~40-50 pts) + race-day outcomes beyond pace.
- 2025 the reverse: RUS beat ANT by 154 vs sim 33 (z -2.7). Antonelli's rookie curve: race gap ANT-RUS 2025 1st half +0.31%, 2nd half +0.01%, 2026 -0.14%. Model has one skill per driver-season, linked across seasons -> averages it out.
- All teammate pairs 2025-26 (21): actual season gaps outside sim 5-95% in 19% (10% expected); excluding near-pointless teams sd(z) ~1.2 -> season sims mildly too narrow (races simulated independently); Mercedes is the outlier both years.
- FIXED season sims too narrow: each race drew car/driver uncertainty independently, so "how good is this car/driver" was new luck every weekend. Now `sim.ParamDraws`: pace-model parameters drawn ONCE per simulated season (keyed by fit parameter; extra drift/new-driver variance keyed by team/driver) and shared by all races and by real + swapped line-ups; only race-day form is per race. Plus `SEASON_FORM_SD` 0.05% per-driver season form. Single-race probabilities unchanged (checked), so backtest unaffected. Calibration on 2025-26 teammate season-points gaps (18 pairs, excluding near-pointless teams): independent draws sd(z) ~1.2, 19% outside 5-95% (all 21 pairs); shared draws alone sd(z) 1.12 / 11% / 28% outside 10-90%; + form 0.05: sd(z) 1.02, 11% outside 5-95, 22% outside 10-90 (adopted); 0.10 too wide (0.85, 6%, 17%). Example: RUS real-lineup 10-90% range 275-370 -> 266-377 pts.
- Tested within-season driver change (`Hyper.tau_half`: 2nd-half deviation per driver-season, next season continues from the late level; `scripts/tune_pace.py` one-step-ahead every 3rd race 2023-26): race RMSE base 0.4790 / 0.1: 0.4797 / 0.2: 0.4809 / 0.3: 0.4845 (teammate-gap 0.3470 -> worse); quali base 0.3813 / 0.05: 0.3819 / 0.1: 0.3801 / 0.2: 0.3806 (teammate-gap 0.2830 / 0.2811 at 0.1 / 0.2860 at 0.2). No race gain, quali gain ~0.3% -> left OFF (code kept, default None).

## Model upgrade (after Step 8, user asked for more factors / less "cookie-cutter")
- Driver-card wet = wet pace vs teammate (chained, prior 0.4%) instead of "extra over dry" (`skills.wet_skill(relative=False)`); simulator still uses the rain bonus (relative). VER wet 89 -> 99; wet card weight .03 -> .06 (single-skill R^2 .057 -> .086).
- Practice pace (`sim.practice_surprise`, `scripts/practice_signal.py`): best clean FP lap per session vs the quali model's prediction, demeaned. Carry-over (fitted 2023-24): quali 0.17, race 0.155; corr 0.2-0.4 every season. Pre-quali backtest: every score better in both 2023-24 and 2025-26 (win LL 1.505 -> 1.465, podium .0807 -> .0790, points .1585 -> .1558). Post-quali: no gain (quali already carries it) -> FP_BETA_POST 0.
- Track-specific pace terms (`Hyper.tau_circ` team x circuit x era, `tau_dcirc` driver x circuit; one-step-ahead `scripts/tune_pace.py`): quali tau_circ 0.1 (RMSE .3813 -> .3778; dcirc hurts quali), race tau_circ 0.1 + tau_dcirc 0.1 (.4790 -> .4725). Backtest (contexts rebuilt; old ones in cache/ctx_v1): position LL post 2.510 -> 2.501 / pre 2.607 -> 2.602, points Brier .1426 -> .1419, podium flat, win LL slightly worse (post 1.021 -> 1.024, pre 1.465 -> 1.484); same pattern in 2023-24 and 2025-26. Kept (better full order, track-specific detail as asked); trade-off noted.
- Card tyre skill = practice long runs (FP1-3 stints >= 6 push laps, fuel-corrected by laps run) + race stints at 1/10 weight (`skills.CARD_TYRE`, `scripts/tune_tyres.py`). Walk-forward: reliability 0.68 -> 0.80, R^2 alone 0.023 -> 0.027; practice-only R^2 0.050 but reliability 0.56 (edge not conclusive, bootstrap P 0.81). Simulator keeps race-stint deg (cached contexts). VER tyres 71 -> 88; weights now quali .51, race .25, tyres .10, attack .07, wet .07.
- App Tracks tab shows lap-time change F1-style (minus = quicker); Race/Quali switch.
- Backtest tables: backtest_preds (current), backtest_preds_v1 (original), backtest_preds_v2 (with practice, before track terms).

## Abu Dhabi 2026 (R23) review (ingested 2026-12-11)
- BUG FIXED: Jolpica cache never expired, so a season refresh re-used old current-season pages (results/quali missing for new rounds). `ingest_jolpica.get` now force-refreshes the current season's schedule/results/sprint/qualifying pages.
- Result: VER won from P4 (lap 57 of 58, 2-stop; VSC laps 37-39), PIA P2 from P5, ANT P3 from P2, RUS P4, HAD pole -> P8. Stored pre-weekend forecast: ANT 34% fav, VER 16% (3rd), PIA podium 22%; winner LL 1.83. Leak-free re-runs: + practice VER 20% (LL 1.59), post-quali ANT 44% / VER 13% (LL 2.06). VER's clean-air race pace was 0.26% slower than expected (won on strategy/track position); PIA -0.32% faster (signalled in practice -0.26 and quali -0.22); HAD quali surprise -0.50% but race pace +0.06 (quali shift overrated him).
- Walk-forward context 2026_23 = ctx_full_2026_22 (copied). Backtest now 93 races: final_post win LL 1.036 vs grid 1.459; podium .0638 vs .0702; points .1413 vs .1634; position LL 2.498 vs 2.656.
- Card weights after R23: quali .49, race .25, tyres .10, attack .08, wet .08.
- App: when no race is left, export_app shows the last race as a RECAP (`mode: recap`): actual podium/finishing order with the latest forecast stored before race day.

## App prototype (after Step 8)
- Private page "Paddock Predictor": https://claude.ai/artifact/GcNN7b6MHDaHxPGNo4ekGC (publish `app/index.html` with `app/data/*.json` as files to update the same URL).
- Design (user's own style, dark variant of their learning-site brief): charcoal ground, ivory text, cherry red #A52D39 + ballet pink #F1DCE0, Fraunces / DM Sans / JetBrains Mono, timing-label tabs, podium graphic, once-only animations, motion toggle + prefers-reduced-motion. No F1/team logos (personal, unaffiliated).
- Tabs: Race (next-race forecast, podium, timing tower, finishing distribution), Cards (2026 grid cards + compare), Swap (all ~220 non-teammate seat swaps for the next race, 2,000 sims each, + 3 featured season swaps), Record (Step 6 scores, calibration, favourite ribbon).
- Refresh data: `python -m scripts.export_app [--sims 2000 --season-sims 1000]` (~10 min with swaps; `--no-swaps` for forecast/cards/record only), then republish.
- PUBLIC installable app (user approved, user enabled Pages in Settings 2026-11-30): https://sarahbellezabinski.github.io/f1-prediction/ served from branch `claude/bold-noether-nyq3yh` folder `/docs` (switch to `main` in Settings > Pages if the branch is merged). Built by `python -m scripts.build_site` (wraps app/index.html, manifest, network-first service worker, icons from `node scripts/render_icons.js`). Update = export_app -> build_site -> commit + push; installed apps pick it up on next open (no reinstall). Pages API and github.io are not reachable from the cloud session (proxy 403) -> user verifies the live site.
- Future: small server for live swaps, scheduled refresh after each race.

## Code layout
- `f1model/db.py` — SQLite schema/connection (`data/f1.sqlite`).
- `f1model/ingest_jolpica.py` — schedule, race/sprint results, quali, grid, status, pit stops (`--laps` also pulls Jolpica lap times; not needed). Cached in `cache/jolpica.sqlite`.
- `f1model/ingest_tracinginsights.py` — sparse-clones archives into `external/ti<year>/`, loads ti_* tables, links driver_id, writes data_flags. Needs Jolpica schedule loaded first.
- `f1model/track_types.py` — Step 2a: dry-quali telemetry (top-5 laps per session) -> circuit features -> Ward clusters (k=5) -> `track_features` (incl. `track_type`).
- `f1model/overtaking.py` — Step 2b: green-flag within-1s opportunities -> regularised logistic model -> `overtaking_opportunities`, `overtaking_difficulty`.
- `scripts/summarize_step2.py` — Step 2 report (`data/step2_summary.txt`).
- `f1model/pace.py` — Step 3: observations, Gaussian car/driver model (`fit`, `fit_trimmed`, `predict` for leakage-free forecasts with `until=`), writes `car_strength`, `car_type_effect`, `driver_pace`.
- `scripts/summarize_step3.py` — Step 3 report (`data/step3_summary.txt`).
- `f1model/skills.py` — Step 4 skill estimates (`all_skills(con, until=)`), shared `gauss_effects` solver, crash classifier.
- `f1model/cards.py` — Step 4 ratings/confidence/overall -> `driver_cards`, `driver_card_weights`.
- `scripts/summarize_step4.py` — Step 4 report (`data/step4_summary.txt`).
- `f1model/backtest.py`, `scripts/summarize_step6.py` — Step 6. `scripts/build_contexts.py` (walk-forward contexts), `scripts/tune_sim.py`, `scripts/diag_lap1.py`.
- `scripts/tune_pace.py` — one-step-ahead check of pace-model settings.
- `scripts/export_app.py` + `app/` — app prototype data export and page.
- `f1model/forecast.py`, `f1model/odds.py` — Step 7. `f1model/swap.py` — Step 8.
- `scripts/summarize_step1.py` — coverage / quality / cross-check report (output saved to `data/step1_summary.txt`).
- Refresh after a new race: `python -m f1model.ingest_jolpica 2026 && python -m f1model.ingest_tracinginsights 2026`, then `python -m f1model.track_types && python -m f1model.overtaking && python -m f1model.pace && python -m f1model.cards`.

## Progress log
- Step 1 (data) DONE 2026-11-30, reviewed & confirmed (2026 lineup changes confirmed by user). 2026 season complete: Abu Dhabi (R23) ingested 2026-12-11.
- Step 2 (track types + overtaking difficulty) DONE 2026-11-30, reviewed.
- Step 3 (core pace model) DONE 2026-11-30, reviewed; then 2018-2021 added (see above).
- Step 4 (driver cards) DONE 2026-11-30, reviewed (awareness removed; sector-line battles added).
- Step 5 (simulator) DONE 2026-11-30 (pole-sitter issue mostly fixed, DNF hazard fixed).
- Step 6 (backtest) DONE 2026-11-30: beats grid baseline on all scores; card weights set from it; final pooling tuned.
- Step 7 (betting market) tooling DONE 2026-11-30; first forecast stored: Abu Dhabi 2026 R23 pre-quali.
- Step 8 (driver swaps) DONE 2026-11-30, awaiting review.
