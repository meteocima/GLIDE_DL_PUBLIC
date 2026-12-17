# Pre-registered verification protocol

*Decided with the user on 2026-10-15, before any ensemble member, comparator or baseline
is trained and before any prediction exists on a held-out city or a test year. Prompted
by a simulated pre-submission review (`docs/cee_manuscript/revisione-paper/`), whose
three reviewers all found the criteria of ADR 0008 unable to decide anything without
these rules. Fixed in the repository tag `preregistration-2026-10-15b`. A change after
that tag is an amendment with its date and its reason, reported in the paper.*

ADR 0008 fixed two criteria for calling a spread epistemic; ADR 0009 fixed the
deliverables. This ADR fixes the quantities, the populations, the statistics and the
verdict rules, and the references the results are read against. It amends ADR 0008
(the ladder becomes two axes; three since the amendment of 2026-10-27) and ADR 0009 (the scale is not called aleatoric).

## Quantities

- **Residual scale** (was "aleatoric scale"): the Student-t scale σ of a member, the
  error the member expects on inputs like its training data. The reference is
  deterministic and the emulator receives almost all its inputs, so σ is mostly the
  emulator's approximation error; the irreducible part is small and is quantified a
  priori: LERC quantization of the reference (maximum error 0.15 °C; under a uniform
  error, expected MAE 0.075 °C and RMSE 0.087 °C), ground memory truncated at t − 3
  (1.2 % at steady state) and shadows truncated at t − 2 (t − 3 weighs 1.2 %). The
  delivered residual scale is the mean of the members' σ.
- **Epistemic spread**: the standard deviation of the members' medians per pixel-hour,
  with ddof = 1 (M = 4). Sensitivity, secondary: the range (maximum minus minimum).
- **Delivered median**: the median of the equal-weight mixture, the τ where the mixture
  survival equals 0.5, found numerically. Not the mean of the members' medians, which in
  a skewed mixture would contradict the delivered exceedance (P(UTCI > median) ≠ 0.5).
- **Exceedance**: the mixture survival (ADR 0009), unchanged.

## Populations

- **Primary stratum: daytime hours** (sun elevation at t − 30 min, as GLIDE-SOL places
  it, above 0°): the heat thresholds are exceeded only by day. Secondary, declared now:
  all 24 hours, and hours with reference UTCI above 26 °C.
- Valid pixels only (no roofs). Tile seams are inside the metrics, as in the reference.
- **Place axis**: training cities in the test years 2022-2023 against held-out cities
  in the same years 2022-2023, so that years, months and hours have the same composition.
  Metrics over all years of the held-out cities are reported as secondary.
- **Forcing axis**: for a city with forecast cycles whose physics is aligned with the
  training reference (ADR 0014, issue #20), the emulator driven by the forecast forcing
  against the emulator driven by ERA5-Land **at the same valid hours**, paired. The
  reference GLIDE-SOL reanalysis ends in 2023 and the cycles are of 2026, but criterion
  1 needs no target: only the spread is compared, so ERA5-Land of the cycle dates (one
  week latency) suffices. The cycle dates are outside every period used for fitting.
- **Combined cell** (held-out city on forecast forcing): secondary, no verdict. Narrowed
  by the amendment of 2026-10-27 to the comparison across both changes at once.

## Statistics

- **Uncertainty**: block bootstrap of days within each city, 1000 resamples, 95 %
  percentile intervals. Days, not pixel-hours: pixel-hours of the same day are strongly
  correlated, and treated as independent would make any difference "significant".
- **Verdicts per city**: with three held-out cities the place-axis verdict is about
  those three cities, and the paper says so. Cities are not resampled (three are too few).

## Criterion 1: the spread grows away from the training data

- **Place axis.** For each held-out city c, R_c = mean daytime epistemic spread on c
  (2022-2023) / mean daytime epistemic spread on the five training cities (2022-2023).
  Passes if the 95 % interval of R_c lies above 1 **for all three** held-out cities.
- **Forcing axis.** For each city with at least **5** aligned forecast cycles, the ratio
  of the mean daytime spread under forecast forcing to that under ERA5-Land at the same
  valid hours. Passes if its 95 % interval lies above 1 for every such city. A city with
  fewer than 5 aligned cycles is described, not tested. If no city reaches 5, the forcing
  axis is **not evaluated** (not failed), and the paper says so.
- The criterion passes if both evaluated axes pass (all three evaluated axes since the
  amendment of 2026-10-27, which adds the new-city axis and extends the forcing verdict). One axis failing in one city or more
  is reported as **mixed**, naming the cities; thesis (b) is then not claimed.

## Criterion 2: the spread finds the errors

- **Discard test** (Haynes et al. 2023), distinct from the error-retention curves of
  Malinin et al. (2021): on each held-out city, daytime pixel-hours of 2022-2023, MAE of
  the retained pixel-hours as the discarded fraction goes from 0 to 50 %, discarding by
  (i) epistemic spread and (ii) residual scale.
- Statistic: the area between curve (ii) and curve (i) over 0-50 %. Passes if its 95 %
  interval lies above 0 **for all three** held-out cities; otherwise mixed, as above.
- Shown, not tested: random discard and oracle discard (by the error itself).
- Secondary, declared now (reviewer A): the spread within classes of σ (quintiles), and
  the discard curve by the total variance of the mixture.

## Comparators (ADR 0008 arms, now defined)

- **MC dropout**: the member architecture with dropout p = 0.1 in the residual blocks,
  active at inference, 30 passes; one model, the training budget of one member.
- **Bottleneck SDE**: the existing `StochasticResidualBlock`
  (`src/models/components/stochastic_residual.py`: one Euler-Maruyama step
  z' = z + f(z) + g(z)·ε at the bottleneck), 16 samples at inference; one model, the
  training budget of one member.
  Trained with one noise draw per step and the same loss as the members, with no
  regularizer on g (built 2026-10-15). With a deterministic reference the loss gives the
  noise no reward, so g may shrink to its floor; whether any spread survives is what
  the criteria test.
- Each is judged on criteria 1 and 2 like the ensemble. The comparison is not at equal
  cost (one model against four) and the paper says so, reporting each mechanism's
  training and inference cost. The question is which passes the criteria, not which is
  cheapest.

## Verification references

- **Brier skill score**: against the **sample climatology of the verified period**,
  computed on the reference UTCI (GLIDE-SOL forced by ERA5-Land): per city and hour of
  the day, the fraction of valid pixel-hours above τ, in the same years as the verified
  population (primary). Secondary: a per-pixel, per-hour climatology, which already
  knows where the shade usually is, so that the score measures what the emulator adds
  beyond the usual pattern. On forecast cycles, too few for a climatology of their own,
  the same city's reanalysis climatology for the same months and hours.
- **Linear baseline** (user's decision: if GLIDE-DL does not beat it, the network is
  not earning its cost): a ridge regression, global (it must transfer to held-out
  cities), on the same per-pixel inputs (statics, sky view factor, shadow bits) and the
  conditioning vector, plus the products of the shadow bits with shortwave radiation and
  with solar elevation, the minimal physical interaction. Trained on the same samples,
  regularization chosen on 2021; for probabilistic scores, a Gaussian residual with
  constant σ from the training residuals.
- **Single member** as the probabilistic reference of the ensemble.
- **Two reading scales** for MAE and bias: the reference's quantization (expected MAE
  0.075 °C, RMSE 0.087 °C) and GLIDE-SOL's own error against observations, reported by
  Zonato et al. (2026, §3.3, Table 1) only for Dortmund: 25 stations, August 2024 to
  December 2025, ERA5 forcing with wind and UHI corrections, UTCI bias −0.85 °C and RMSE
  2.84 °C (no MAE reported; no evaluation in Italy or with ERA5-Land): an order of
  magnitude, declared as such.

## Also fixed now

- **Development runs**: the architecture and hyperparameters are defaults chosen a
  priori; the only training run so far is a smoke run on Trento 2018 for both training
  and validation (`emulator_runs/smoke_20261012/member_0/logs/version_0/hparams.yaml`:
  train/val cities TRENTO, years 2018, 3 epochs). No held-out city and no 2021-2023 data
  have entered any training run or decision; the split itself was chosen on forcing and
  morphology only (ADR 0012), never on model results. Any later development run is restricted the
  same way, which the split guard enforces (ADR 0004 amendment).
- **Distribution shape**: ν is global, so the tail shape is the same everywhere; checked,
  secondary, by QQ of standardized residuals by hour and threshold.
- **Recalibration** (ADR 0009): applied only if the reliability of the training cities on
  2021 shows, for some threshold, a 95 % bootstrap interval of the reliability term of
  the Brier score that excludes the value of a reliable forecast with the same
  sharpness [rule to complete before the first in-sample evaluation]; fitted on 2021, it
  then makes 2021 unusable for other checks, which use 2022-2023.
- **Not fixed yet**, each to be fixed, dated and tagged before the results it governs
  are computed, so that it is fixed before, not after, seeing them:
  - the patch blending of full-domain inference (member parameters or survivals),
    before full-domain inference is run;
  - the recalibration trigger above, before the first in-sample evaluation on 2021;
  - the minimum number of events for a threshold to be scored in a population;
  - the multivariate distance from the training data (secondary analysis of place);
  - the selection rule of the example figure (proposed: among held-out city-hours of
    2022-2023 with reference UTCI above 38 °C on at least 1 % of valid pixels, the one
    with the median city-wide MAE), before held-out predictions exist.

## Clarifications (2026-10-15, after the code review of the implementation)

None changes a rule; each fixes a reading the text left open, recorded before any result.

- **Verdict words**: "pass" if every city's interval lies strictly above the bound; "mixed"
  if some do and some do not; "fail" if none does; "not evaluated" without cities. The
  text above says "otherwise mixed"; "fail" is the case where no city passes, and in both
  cases the claim is not made.
- **Criterion 2's statistic** is the area between the two discard curves divided by the
  range of fractions (0.5), i.e. their mean gap in °C, which is the number reported.
- **R_c's denominator** pools the pixel-hours of the five training cities, each city
  weighing its pixel-hours as in training, not a mean of five city means.
- **The ridge's regularization** is the one with the lowest validation MAE on 2021.
- **Ties in the discard ordering** are broken at random (seeded): σ at its floor or a
  collapsed SDE spread is a constant key, and ties in time order would discard the first
  days of the season.
- **The SDE comparator is deterministic outside sampling**: training draws noise, a plain
  evaluation follows the drift (ε = 0), so that validation and checkpoint selection are
  not single random draws; `predictive_samples` draws the 16 samples.
- **Open item added**: if scoring every daytime pixel-hour of a held-out city is too
  costly for the bootstrap of criterion 2, the subsample (fraction per day, seed) is fixed
  and tagged before the criterion is computed.

## Amendment (2026-10-15, second round): the evaluation sample and the open rules

Decided with the user on 2026-10-15, after the clarifications above and before any member
is trained. It fixes five of the six "not fixed yet" items and one added since, and the weighting
of the sampled population (Q34), found while measuring the sample and decided the same
day; tagged before any held-out prediction exists. Code: `src/era5land/evaluation.py`, `src/era5land/protocol.py`,
`scripts/evaluate_emulator.py`, `scripts/verify_protocol.py`,
`scripts/fit_ridge_baseline.py`.

- **Metrics and criteria are computed on a fixed sample of patches, not on full domains.**
  Per city and hour, k = 4 patches of 256² px at positions uniform over the grid, drawn
  from a generator keyed by (seed 0, city, hour), so that they do not depend on which
  other hours or arms are evaluated; each patch is scored only on its central 128² px.
  All 24 hours; every arm (ensemble, MC dropout, SDE, single-member arm, ridge) and both
  axes (three since the amendment of 2026-10-27) read the same pixels (the forcing axis pairs by valid hour, which fixes the same
  positions). *Why*:
  - *Cost.* The held-out cities have 41,162,191 (Roma), 27,614,648 (Pescara) and
    19,161,996 (Torino) valid pixels (non-building pixels of the reference's
    `Buildings.tif`, counted 2026-10-15). Tiling Roma at stride 128 takes 53 × 53 = 2,809
    patches per hour, 2.06 × 10⁷ forward passes per member over the 7,344 hours of
    2022-2023 (306 MJJAS days); the sample takes 4 × 7,344 = 29,376, about 700 times fewer,
    for each of four members, two comparators and every city.
  - *No blending in the scores.* The emulator cannot run on a whole domain in one pass
    (GroupNorm normalizes over the spatial extent of its input, which would differ from
    the 256² of training), so a full domain is a blend of overlapping patches. Scoring
    patch cores keeps the scored quantity identical to what was trained and avoids a
    blending choice inside the metrics; the cores also stay 64 px (192 m) from the patch
    edges, where the emulator sees zero padding.
  - *What it costs in accuracy* (`scripts/measure_evaluation_sample.py`, reference only,
    Trento 2018 first delivery, every fifth day, 06-17 UTC): the daily mean UTCI of the
    sampled cores differs from that of the whole domain by a standard deviation of
    0.45 °C across days (see `docs/research/evaluation_sample_measurements.md`), against a 3.17 °C standard deviation of the daily means
    themselves. The bootstrap resamples days, so this sampling noise enters the intervals
    through the day-level values; it is small beside the variability the intervals
    already carry.
- **Full-domain maps are for the figures only**, blended with a Hann (sin²) window, patch
  256, stride 128, the last patches flush with the far edges. Each member's μ and σ are
  blended, and the mixture's deliverables are formed per pixel afterwards
  (`blend_members`), so that the delivered median and exceedance agree
  (P(UTCI > median) = 0.5), which blending per-patch survivals would not guarantee.
- **Criterion 2 is computed on one pixel in 4 × 4** of each scored core (regular,
  deterministic): the discard test sorts all its pixel-hours in each of 1000 bootstrap
  replicates, about 2 × 10⁸ daytime pixel-hours per held-out city on the full sample,
  ~1.4 × 10⁷ thinned. Pixels 4 px (12 m) apart are not independent: UTCI anomalies
  within a core correlate at 0.64 at a 4 px lag and 0.91 at 1 px (same measurement), so
  the thinned set keeps most of the information, while the precision of the criterion is
  set by the number of days, which thinning does not change. Criterion 1 and the MAE use
  every scored pixel, because means decompose into per-day sums and counts.
- **Recalibration trigger** (completes the rule above): for each threshold scored on the
  training cities in 2021 (next item), the reliability term of the Brier score
  [Murphy1973], 10 equal-width probability bins, is compared with its distribution under
  a perfectly reliable forecast with the same probabilities, obtained by consistency
  resampling [Brocker2007]: 1000 replicates, each drawing days with replacement and
  outcomes y* ~ Bernoulli(p). Recalibration is applied if the observed term exceeds the
  95th percentile for at least one threshold. Outcomes are drawn independently within a
  day, where real events are spatially correlated: the null distribution is too narrow,
  which errs towards recalibrating. (`protocol.recalibration_needed`; the description of
  the resampling is checked against the paper's abstract only.)
- **Minimum number of events**: a threshold is scored in a population only with at least
  10 distinct days having a reference pixel-hour above it; otherwise it is reported as
  not evaluated, with its count (`protocol.MIN_EVENT_DAYS`, `CityDays.event_days`).
  Days, because pixel-hours of one day are strongly correlated.
- **Multivariate distance from the training data** (secondary analysis of place, no
  verdict): two Mahalanobis distances with the Ledoit-Wolf shrunk covariance
  [LedoitWolf2004], fitted on the training cities 2013-2020 in the frame-encoded space:
  (i) the 53-entry conditioning vector, per city-hour; (ii) the encoded statics and the
  sky view factor, per pixel. Shown as the mean epistemic spread per distance decile, one
  curve per city (`evaluation.TrainingDistance`). Shrinkage, because the lags of the
  conditioning vector are strongly collinear.
- **Example figure**: the rule proposed above is adopted; the city-wide MAE is computed
  on the sampled cores, and the full-domain map is then reconstructed for that hour only.
- **The validation year is refused in the train stage** (issue #19): 2021 chooses the
  checkpoints, the ridge's regularization and the recalibration, so `stage_split` raises
  if a training override includes it (it already refused held-out cities and test years).
- **Secondary stratum "hours with reference UTCI above 26 °C"** is read as pixel-hours
  whose reference exceeds 26 °C (a UTCI belongs to a pixel, not to an hour).
- **Arms without spread** (single-member arm, ridge) are scored on MAE and probabilistic
  scores; the criteria refuse them (`place_axis` raises) rather than return a verdict on
  undefined spread.

**Weighting of the sampled population (Q34, decided 2026-10-15, after the measurement
below).** With positions uniform over the grid, a pixel enters a core with a frequency
that is constant in the interior but falls linearly to zero within 191 px of an edge
(zero within 64 px). Unweighted, the sampled population is the domain with its edge
bands down-weighted: on Trento 2018 this alone moved the daily mean UTCI by +0.45 °C of
the +0.53 °C measured. Every scored pixel is therefore weighted by the inverse of its
coverage (`evaluation.coverage_weights`, 1 in the interior), the inverse-inclusion
weighting of Horvitz and Thompson (1952) in its ratio form, and the population is
**the domain without the 64-px (192 m) rim that no core reaches**, declared. The weights
enter every per-day total (criterion 1, MAE) and the thinned pixels of criterion 2
(weighted discard curve: fractions and means of weight). Measured with the weights: the
sample estimates the rim-free daily mean within +0.12 °C (SD 0.50 °C over 31 days,
standard error ≈ 0.09 °C); the rim itself differs by +0.24 °C on Trento. One city and one year of the first
delivery: the measurement is to be repeated on the `fc` re-run of a training city. Weights
reach core² = 16,384 next to the rim, so the estimator is unbiased at some cost in
variance (the day-to-day SD of the sampling error rose from 0.45 to 0.50 °C). In the
discard curve a pixel-hour is never split: it is discarded when at least half of its
weight lies inside the fraction (with unit weights, as before). Numbers, commands and
data: `docs/research/evaluation_sample_measurements.md`.

The second amendment was tagged `preregistration-2026-10-15c` (commit `347ccf8`) on
2026-10-15, before any member was trained.

## Clarifications (2026-10-15, third round, after building the scores)

None changes a rule; each fixes a reading the code had to choose, recorded before any
member is trained, after a two-axis code review that flagged them as undeclared.
Code: `src/era5land/evaluation.py`, `src/era5land/protocol.py`,
`scripts/verify_protocol.py`, `scripts/check_recalibration.py`,
`scripts/compare_arms.py`, `scripts/fit_training_distance.py`.

- **The sample climatology of the BSS** is recomputed on the days of each bootstrap
  replicate (the sample climatology of the resampled period), per city and hour of the
  day; the climatology's Brier score at hour h is then c_h(1 − c_h). A replicate whose
  days hold no event (or only events) has an undefined skill and is left out of the
  interval (`protocol.brier_skill`).
- **Probabilistic scores** (BSS, reliability term and diagram) are reported for every
  city and every stratum, primary and secondary, each threshold only where that city and
  stratum has at least 10 event days.
- **Reference arms**: the ensemble's Brier skill against the single member, and any
  arm's MAE ratio against the ridge, are computed on the same evaluation sample with days
  resampled jointly (`protocol.paired_brier_skill`, `scripts/compare_arms.py`).
- **Recalibration trigger**: on the daytime stratum (the heat thresholds are exceeded by
  day); a threshold is checked if at least 10 distinct dates have an event in any
  training city (pooled cities count a date once); bootstrap blocks are city-days; the
  pixels are those thinned for criterion 2 (one in 4 × 4), with their coverage weights,
  because the null draws an outcome per pixel in each of 1000 replicates.
- **Example figure**: "valid pixels" is read as the coverage-weighted scored pixels of
  the 24-hour stratum (consistent with Q34); a missing 38 °C threshold is an error, not
  "no candidate".
- **Distance from training**: deciles are taken over the pixel-hours of every city in
  the report pooled (training cities in the test years and held-out cities), so that
  the curves share their x axis; each pixel-hour weighs its coverage weight, so the
  conditioning distance (one value per city-hour) is weighted by pixel-hours. The fit
  uses every drawable hour of each training city once and one static pixel in 16 × 16 for
  every training year with that year's sky view factor (it follows the tiling). The
  frame must be the checkpoints' (`evaluate_emulator.py` refuses another), so the v1
  development frame serves development only (ADR 0016).
- **Not built yet**: the secondary per-pixel, per-hour climatology (built the same day,
  fourth round below), the forecast cycles' climatology (no aligned cycles, issue #20),
  and the rendering of the figures.

## Clarifications (2026-10-15, fourth round): the per-pixel climatology

Built and launched the same day at the user's request, before any member is trained.
Code: `src/era5land/climatology.py`, `scripts/compute_pixel_climatology.py`,
`evaluate_emulator.py --climatology`. Tag `preregistration-2026-10-15d` (commit
`83c09ce`) fixes the third round.

- **What it is**: per city, pixel and UTC hour, the fraction of the verified period's
  days on which the reference exceeds each threshold, among the days the pixel is valid,
  computed from the store's reference days (the same values the scores read).
- **Fixed, not resampled**: the per-pixel reference is the climatology of the whole
  verified period and stays fixed across bootstrap replicates, which resample the
  forecast's and the reference's Brier terms jointly (`paired_brier_skill`); unlike the
  primary per-hour climatology, recomputed per replicate. Recomputing a per-pixel field
  for each of 1000 replicates is not feasible; the reference is therefore in-sample,
  which favours it slightly, so the secondary skill errs low.
- **Provenance enforced**: the files carry their years and reference variant; the reader
  refuses another period or variant than the run's, and a time outside its years; a
  scored pixel with no climatology (never valid in the period) is an error, not a NaN in
  the sums.
- **Forecast cycles**: "the same city's reanalysis climatology for the same months and
  hours" needs a climatology by month, not built (no aligned cycles yet, issue #20).
- **Data available on 2026-10-15**: the `fc` reference for 2022-2023 exists only for
  Venezia-Mestre (a training city); the held-out cities' `fc` re-run has not started
  (`runs_fc/` holds NAPOLI 2013-2018, TRENTO 2013, VENEZIA 2013-2023), so their
  climatology is computed when it arrives. Measured cost: Trento 2018 (153 days,
  3480 × 1647 px) in 45 s with 16 processes.

## Amendment (2026-10-27): the forecast cycles exist; the forcing axis for all reference cities, and a new-city axis

Decided with the user on 2026-10-27, before any ensemble member is trained, after Andrea
Zonato's re-run of the five agreed cycles (2026-08-04, 08-08, 08-11, 08-28, 09-01; rule in
ADR 0018) with the aligned chain. All 60 cycles of the 12 cities that have them pass every
check of the verifier (report `docs/research/forecast_cycles/check_20261027.json`, produced
by `uv run python scripts/check_forecast_cycles.py --out <report>` at commit `5428028`;
solver `4822883`, clean or with the physics-neutral patch `f8569a3a4f18`, MET from
FORECAST_UTCI `7cb812a`). Reason: the cycles now exist, and with a GLIDE-SOL target on
WRF forcing, which the forcing axis was written without. It supersedes, where they
differ, the forcing-axis rule of Criterion 1 ("for each city with at least 5 aligned
forecast cycles"), the "both evaluated axes" rule, and the Populations definition of the
combined cell.

- **Forcing axis: a verdict for every reference city.** The ratio is taken within one
  city (spread under forecast forcing over spread under ERA5-Land at the same valid
  hours), so place is held fixed in a held-out city too. Cities with the five cycles:
  **Napoli, Palermo, Bologna, Trento, Venezia-Mestre, Roma, Pescara, Torino** (all eight).
  Passes if the 95 % interval lies above 1 for all eight; otherwise mixed, naming the
  cities. Training and held-out cities are also reported apart. The **combined cell**
  stays secondary with no verdict, and means only the comparison across both changes at
  once: held-out cities under forecast forcing against training cities under ERA5-Land.
- **New-city axis (third axis of criterion 1).** Cities that are neither training nor
  held-out and have the five cycles: **Bari, Catania, Firenze, Milano**. For each, R =
  mean daytime epistemic spread on the city over the mean daytime spread on the five
  training cities, both under forecast forcing, on the same five cycles and valid hours.
  **Paired**: the bootstrap draws the cycles' days jointly for the new city and the
  training cities, as the forcing axis does. `protocol.paired_spread_ratio` cannot be
  reused as it stands (it requires both sides to have the same pixel-hours per day, which
  one city and the five training cities never have); a variant without that requirement
  is to be built (#35). Passes if the 95 % interval of R lies above 1 for all
  four; otherwise mixed, naming them. A new city with fewer than five clean agreed cycles
  is described, not tested; if no new city reaches five, the axis is not evaluated (not
  failed). The criterion passes if all three evaluated axes pass. The new-city axis reads
  the same evaluation sample as the other two (positions keyed by city and hour).
- **Errors on the forecast cycles: secondary, no verdict.** The cycles carry GLIDE-SOL's
  UTCI, so the emulator's error under forecast forcing (MAE, RMSE, bias, criterion 2's
  discard curve, Brier and reliability) is reported for the reference and the new cities.
  BSS for the reference cities keeps the rule already fixed (Verification references):
  the same city's reanalysis climatology for the same months and hours. The new cities
  have no reanalysis, so no climatology and **no BSS**: Brier and reliability only, and
  the paper says why.
- **Why spread gets a verdict and errors do not, on the same ten to twelve days per city**
  (five 49-hour cycles): the spread ratio needs neither a target nor events, and every
  scored pixel-hour contributes to it; errors on threshold exceedance need event days,
  and most thresholds will miss `MIN_EVENT_DAYS` on so few days. The limitation is stated
  in the paper.
- **Statistics** otherwise as above: a cycle's days are its UTC dates; the agreed cycles
  are three or more days apart, so no day belongs to two cycles.

The pointers this amendment adds to earlier sections ("three since the amendment of
2026-10-27") are navigation only: what each earlier round registered is the text at its
own tag. Tag `preregistration-2026-10-27` marks the commit that carries this amendment,
created before any training.

## Amendment (2026-11-03): one hyperparameter changed after a training failure

"Development runs" above says the hyperparameters are defaults chosen a priori. One no
longer is: the learning rate goes from 3e-4 to 1.5e-4 after member 3 of the first ensemble
diverged (ADR 0008, amendment of 2026-11-03, with the replay that located the cause). The
change used training batches and the 2021 validation curves only; no test year
(2022-2023) and no held-out city has entered any run or decision. Nothing in the
verification protocol changes.

## Amendment (2026-11-07): the comparator arms, and what their outcome changes

Decided with the user on 2026-11-07 (grilling of issue #45, wayfinder map #39), after the
ensemble's outcome below and its exploratory follow-ups, and **before any comparator
checkpoint exists**. Tagged `comparators-reading-2026-11-07`.

- **The comparators are owed.** MC dropout and the bottleneck SDE are trained and scored
  as defined above (p = 0.1 / 30 passes; 16 samples; σ_min = 0.2), whatever the revision
  of this protocol decides, and are reported even if thesis (b) is dropped. Their
  definitions predate every result and no comparator has predicted any held-out pixel, so
  on Roma, Pescara and Torino their criteria are still confirmatory for them.
- **Before the revision.** They are scored before the revision (map #39, issue #46) is
  chosen. Their outcome is meant to separate two explanations of criterion 2's failure:
  the mechanism (a seed ensemble adds little spread) and the reference (σ sits at
  σ_min on 79-93 % of pixel-hours, issue #40). Comparators on a revised recipe, if
  any, are a separate arm, trained afterwards.
- **Recipe.** That of the `ens_fc_v2` members, seed 0: learning rate 1.5e-4, 50 epochs,
  the same samples per epoch, frame `era5land_frame_v2`, best checkpoint by `val/nll`,
  the divergence guards; run names `mcdrop_fc_v2` and `sde_fc_v2`. With seed 0 each arm
  differs from member 0 (the single-member arm already scored) only by its stochastic
  part, so `compare_arms.py` pairs them. If an arm diverges, it is relaunched once with
  seed 1, nothing else changed, and the relaunch is declared; a second divergence is
  reported as "does not train under the registered recipe".
- **Scored.** The `test` stage (training cities, 2022-2023) and the `held_out` stage
  (2022-2023), with the distance model and the per-pixel climatology, as the ensemble;
  then `verify_protocol.py`, `spread_composition.py`, `criterion2_secondaries.py`, and
  `compare_arms.py` against member 0. No `val` stage and no recalibration trigger: that
  rule concerns the delivered model, the ensemble.
- **Reading, fixed now** (primary stratum, daytime):
  - **Collapsed spread:** an arm whose mean spread on the training cities (test stage) is
    below 10 % of the ensemble's (0.0050 °C, against 0.0504) is reported as collapsed and
    has no further role in the revision.
  - **Criterion 2.** *Fails like the ensemble*: verdict fail, all three intervals below
    0. *Passes*: verdict pass, all three above 0. Anything else (mixed, or intervals
    straddling 0) is *inconclusive*, moves the revision in neither direction, and is
    reported with the gaps beside the ensemble's.
  - **If both comparators fail like the ensemble:** the failure is attributed to
    criterion 2's reference (σ at its floor), not to the mechanism; the revision revises
    criterion 2 and/or σ_min and keeps the ensemble as the primary mechanism.
  - **If a comparator passes criterion 2:** the mechanism matters; the revision
    considers that mechanism, and any change of the primary mechanism is declared post
    hoc.
  - **Criterion 1:** each arm's R_c verdict as registered, plus, exploratory, the split
    of issue #42 (static distance, daytime). "The composition reading holds beyond the
    ensemble" means that for that arm Pescara has composition < 1 and within ≥ 1.

## Outcome (2026-11-05): first run on ens_fc_v2

The protocol was run unchanged on the four-member ensemble `ens_fc_v2` (lr 1.5e-4,
best checkpoints by `val/nll`) at commit `a521e7b`; results, commands, checkpoint digests
and timings in `docs/research/ens_fc_v2_evaluation/`. Primary stratum (daytime):

- **Criterion 1, place axis: mixed.** R_c = 1.05 (1.02-1.08) Roma, **0.89 (0.87-0.92)
  Pescara**, 1.36 (1.33-1.39) Torino. Thesis (b) is not claimed. Forcing and new-city
  axes not evaluated (issue #20).
- **Criterion 2: fail.** Gap (σ curve − spread curve) −0.0031, −0.0038, −0.0057 °C at
  Roma, Pescara, Torino, all intervals below 0: over 0-50 % discarded, the epistemic
  spread finds the errors slightly worse than the residual scale does.
- Recalibration trigger (2021): fires at all five thresholds, with the too-narrow null
  this ADR already declared.
- Not affected by the verdicts: daytime MAE 0.078-0.111 °C on the training cities and
  0.094-0.129 on the held-out ones; BSS 0.95-0.98 at 26/32/38 °C everywhere; MAE 0.92-0.94×
  the single member's and 0.07-0.10× the ridge's.

Nothing in the protocol is changed by this outcome. Any further model or protocol change
made in response to it is post hoc and will be reported as such.

### Secondaries of criterion 2 (2026-11-06, issue #40)

The two secondaries declared under criterion 2 were computed on the same runs, from the
stored `days.pkl`, with `scripts/criterion2_secondaries.py` at commit `9b91afe`. Results
and sources are in `docs/research/ens_fc_v2_evaluation/README.md`. Daytime, held-out cities:

- **Spread within σ quintiles:** within every σ quintile the spread separates larger
  errors from smaller ones. The MAE of the top spread quintile over the bottom one is
  1.04-3.15, every 95 % interval above 1.
- **Discard by the mixture's total variance** (ν/(ν − 2)·σ̄² + (M − 1)/M·spread², ν ≈ 15):
  slightly *worse* than discarding by σ alone. The gap is −0.0021 at Roma, −0.0023 at
  Pescara and −0.0036 °C at Torino. The shorthand σ̄² + spread² gives the same.
- **What explains both:** σ is at its floor σ_min = 0.2 °C on 79-93 % of pixel-hours,
  above the MAE there (0.04-0.11 °C). σ still ranks errors on those pixels, but only
  through a softplus excess of 10⁻⁸-10⁻⁵ °C (Spearman ρ with the error 0.13-0.35). The
  total variance loses that excess. Criterion 2 as run therefore compares the spread with
  a numerical residue of σ's parametrization, not with a scale.

These are secondaries: no verdict changes. The reading they suggest for a revision
(σ_min) is post hoc and belongs to the revision of this protocol (wayfinder map #39).

### The M = 4 check on member subsets (2026-11-06, issue #41)

ADR 0008's subset check, run on the same sample: every subset of 2-4 members gives
criterion 1 mixed and criterion 2 fail. R_c does not depend on M (Pescara 0.89 throughout);
the gap shrinks towards 0 with M (Roma −0.0059 → −0.0040 → −0.0031 °C for 2, 3, 4 members)
and, extrapolated on 1/(M − 1), stays below 0 in Roma and Torino (exploratory). The four
members rescored from their dump reproduce this protocol's published criterion 2 exactly.
Details: ADR 0008, "Outcome of the subset check".

### Criterion 1 by composition (2026-11-07, issue #42)

Exploratory, since the held-out cities have now been seen. R_c was split into the part
explained by each city's distribution of distances from the training data
(`evaluation.spread_composition`, `scripts/spread_composition.py`) and the city's spread
at equal distance. The two distances are controlled one at a time, since `days.pkl`
keeps only their marginal histograms, and there are no intervals.

Daytime, static distance: **Pescara 0.894 = 0.806 (composition) × 1.108 (within)**, Roma
1.051 = 1.064 × 0.988, Torino 1.360 = 1.104 × 1.232. On the training cities' test years
R ranges from 0.82 (Venezia) to 1.20 (Trento), and almost all of it is composition:
their within values are 0.98-1.04. The conditioning distance changes no city's
composition (0.96-1.03). Controlled for it alone, the within values are Roma 1.07,
Pescara 0.92 and Torino 1.32; that control leaves each city's share of sea in place.

What makes the static composition is mostly the sea. Water pixels are among the inputs
nearest the training data (median static distance 1.73 at Pescara and Napoli), and the
spread at those distances is about half its level farther out. Water is 52 % of
Pescara's scored pixels, against 1-2 % of Roma's and Torino's. Split at static distance
2, Pescara's spread is above the training cities' on both sides (1.08 and 1.07×).

As run, criterion 1 compares pooled means against a fixed bound of 1. It therefore
favours a city with less sea than the training pool (Roma's within on statics is 0.99,
though without an interval) and penalizes one with more (Pescara). "Held-out city" is
not "unseen inputs". No verdict changes. A revised criterion 1 that controls for
composition (by distance or by landuse) is post hoc and belongs to the revision (map
#39, issue #46). Results and sources: `docs/research/ens_fc_v2_evaluation/README.md`.

### The comparator arms (2026-11-11, issue #45)

Trained and scored as the amendment of 2026-11-07 fixes them. Results, checkpoints and launch
scripts are in `docs/research/comparators_fc_v2_evaluation/`. Daytime:

- **SDE: collapsed.** Its mean spread on the training cities is 0.00034 °C, 0.7 % of the
  ensemble's 0.0504 and below the 10 % threshold, so it has no further role. Its verdicts are
  reported, not read: criterion 1 pass (1.31 / 1.07 / 1.54), criterion 2 fail.
- **MC dropout: criterion 1 mixed** (R_c 1.07 / **0.85** / 1.13), **criterion 2 fail** (gap
  −0.0028 / −0.0068 / −0.0034 °C, every interval below 0). Its spread is 82 % of the ensemble's.
- **Composition:** for MC dropout, Pescara is 0.853 = 0.829 (composition) × 1.029 (within), so
  the composition reading holds beyond the ensemble.
- **Reading.** The tagged table did not foresee one comparator collapsed and the other failing.
  On 2026-11-11 the user decided to apply the branch "both fail like the ensemble": criterion
  2's failure is attributed to its reference (σ at σ_min), not to the ensemble mechanism. The
  evidence for this rests on MC dropout alone, and the gap in the table is declared. The
  revision (issue #46) revises criterion 2 and/or σ_min and keeps the ensemble as the primary
  mechanism.
- **Not affected:** neither comparator changes the median's accuracy against member 0 (MAE
  ratio 0.99-1.02). The ensemble's 0.92-0.94× is its own.

## Amendment (2026-11-11): the revision after ens_fc_v2 and the comparator arms

Decided with the user on 2026-11-11, in the grilling of issue #46 (wayfinder map #39).
At that point the outcomes above were known, and so were the secondaries (#40), the subset
check (#41), the composition split (#42), the literature (#43) and the comparator arms
(#45). **Every item here is post hoc** with respect to those results, and the paper says so.
Roma, Pescara and Torino have been seen, so any verdict on them from here on is exploratory,
and the confirmatory verdicts are those on the forcing and new-city axes, which no model has
been run on (map #39, Notes; issue #44). Choosing between two models on the place axis
(delivery rule below) is therefore a selection on exploratory data, made before the
confirmatory axes are read. This amendment is tagged before any checkpoint of the new
recipe exists. Measurements made for it: `docs/research/revision_20261111/`.

### The model

- **σ_min = 0.01 °C**, fixed a priori, not tuned on data. It is the step of the int16
  target store (ADR 0015), below which the target resolves nothing. Reason: at 0.2 °C, σ sat
  at its floor on 79-93 % of pixel-hours, above the errors there (MAE 0.04-0.11 °C), and
  criterion 2 compared the spread with a softplus residue (issue #40). Expected: σ reaches
  the new floor where the reference is constant per LERC micro-block. That happens on 51 % of
  Napoli's blocks and 10 % of Trento's, probably mostly sea
  (`docs/research/revision_20261111/README.md` §1). On the 2021 validation year, the share of
  pixel-hours at the floor, by landuse class, and the MAE on them are **reported, not used to
  retune**. Everything else in the members' recipe is unchanged: lr 1.5e-4, seeds 0-3,
  50 epochs, σ starting at 2 °C, frame `era5land_frame_v2`, best checkpoint by `val/nll`,
  the divergence guards. The comparators use the new σ_min too.
- **The delivered ensemble stays at M = 4, with no city-bagging.** ADR 0008's subset
  check is redone on the new ensemble. The rule stands: if the criteria still move at 4,
  members are added, and that decision, taken after seeing the result, is declared post hoc.
- **A leave-one-city-out (LOCO) ensemble is trained as an exploratory arm**:
  - **Members:** M = 5. Member k leaves out training city k (Napoli, Palermo, Bologna,
    Trento, Venezia-Mestre, in that order, seeds 0-4) through `stage_split(cities=...)`.
    Each member is validated on 2021 for its four seen cities only, so the left-out city
    plays no part in its checkpoint selection.
  - **Frame:** all five members use the shared frame `era5land_frame_v2`, whose statistics
    include the left-out city. This is a minor leak of input statistics, not of targets, and
    is declared.
  - **Recipe and when:** the new recipe (σ_min 0.01 °C, everything else as the members),
    trained in the comparators' phase: 3 comparators + 5 LOCO members = 8 runs, two rounds
    on GPUs 0-3.
  - **Scoring:** the protocol as it stands, plus one descriptive measure: on each training
    city, the left-out member's |μ − mixture median| against the other members'.
  - **Built-in bias:** every training city is unseen by one LOCO member, so the spread on
    the training cities, the denominator of R_c, is inflated by construction.
- **Delivery rule between the standard ensemble and LOCO**, applied once, on the place axis
  (daytime, 2022-2023). LOCO is delivered only if both of these hold:
  - **(i)** LOCO passes both criteria, criterion 1 in its composition-controlled form below,
    and the standard ensemble does not;
  - **(ii)** the paired MAE ratio LOCO/standard (`compare_arms.py`) has a 95 % upper bound
    ≤ 1.05.

  In every other case the standard ensemble is delivered: when both pass or both fail, the
  one trained on all the data. Only the chosen model is then scored on the forcing and
  new-city axes. The comparators never become the delivered model.

### Criterion 1: controlled for composition on the place and new-city axes

On ens_fc_v2, Pescara's R_c 0.894 = 0.806 (composition) × 1.108 (within): its sea, the
input nearest the training data, lowers its pooled spread (issue #42). Two of the new
cities, Bari and Catania, are coastal, so the confirmatory axis would meet the same
problem.

- **Primary statistic (place and new-city axes):** the *within* factor of
  `evaluation.spread_composition`, i.e. the city's spread at equal **static** distance from
  the training data over the training cities' spread:
  - the static distance is grouped into 10 quantiles of the training weight;
  - the statistic passes if its 95 % day-block bootstrap interval lies above 1 in every
    city; otherwise it is mixed or fail, as before;
  - on the new-city axis both sides are on forecast forcing, on the same cycles;
  - the registered R_c is reported beside it as a secondary.
- **Only the static distance is controlled.** The conditioning distance changes no city's
  composition (0.96-1.03), and the static distance is the one the spread follows (0.03 →
  0.07 °C across its deciles). It separates near from far, not water from land: 99 % of
  Pescara's water lies below distance 2, but Palermo's lies above it
  (`docs/research/ens_fc_v2_evaluation/README.md`, criterion 1 by composition). Landuse
  classes are therefore not controlled. The conditioning control stays a descriptive
  secondary.
- **The forcing axis is unchanged.** The ratio is taken within one city, so composition
  cancels.
- **Built 2026-11-11 (#51):** `CityDays` keeps the distance histograms per day
  (`distance_days`); `protocol.spread_at_equal_distance` gives the statistic with its
  interval, resampling days within each city and forming the groups again in every
  replicate; `verify_protocol.py` reads criterion 1 on it (`evaluation.equal_distance_axis`).
  `days.pkl` scored before #51 still load but give "not evaluated": they must be scored
  again. The floor on the spread's level below is applied since 2026-11-24
  (`protocol.spread_collapse`, `verify_protocol.py --ensemble-run`).
- **Floor on the spread's level:** an arm whose spread has collapsed (rule below) has no
  verdict read on either criterion, not even a pass on criterion 1. A ratio of means can pass
  on a near-zero spread, as `sde_fc_v2` did.

### Criterion 2

The registered form is unchanged: the discard curve by spread against the discard curve
by σ. With σ off its floor the comparison is again between two scales. "Spread within
σ classes" (`protocol.spread_within_scale_classes`) is a **pre-registered secondary** of
this round. It is not made primary, because it is already known to pass on `ens_fc_v2`.

### Comparator arms, second round (definitions in ADR 0008, amendment of 2026-11-11)

All arms use seed 0, the new recipe, and one relaunch with seed 1 if an arm diverges,
declared as such.

- **MC dropout, p = 0.1:** retrained on the new recipe.
- **Concrete dropout, spatial (per-channel) variant.** It is the variant for which Gal et
  al.'s KL holds: dropping a channel drops a row of the convolution's weight, with K = the
  input channels. The authors' repository warns that the element-wise wrapper has the wrong
  regularizer on convolutions (literature note §3.3). Its definition:
  - same position as the MC dropout (before `conv2` in every residual block,
    `src/models/components/unet.py:74,100`), temperature 2/3, p starting at 0.1;
  - loss: the members' loss + (1/N)·Σ_l K_l·(p_l log p_l + (1 − p_l) log(1 − p_l)), with N
    the valid pixel-hours of the training population (training cities × 2013-2020; order of
    magnitude ~4 × 10¹², an estimate from ~30 M valid pixels per city × 5 cities × 1,224
    days × 24 h, to be computed exactly when the arm is built);
  - no weight term in l²: AdamW's weight decay stays as in the members, so neither a
    length-scale nor a precision τ is chosen (τ is undefined for a Student-t). Declared
    deviation.

  It differs from the MC dropout arm in two ways, the mask shape and the learned p, and the
  paper says so. Expected (ADR 0008, amendment of 2026-11-11): p → 0, and the arm is reported
  as collapsed if it is.
- **SDE U-Net with perturbed inputs.** g is trained by its own per-pixel BCE: 0 on real
  inputs, 1 on perturbed ones, the two in equal halves of every G step, with the perturbation
  families in equal shares. Validation uses the same recipe on the training cities in 2021,
  with a fixed seed.
  - **Families:**
    1. the conditioning of another training city at the same date and UTC hour, with the
       patch's own statics and shadows;
    2. T2M, RH, roughness-corrected wind, LW and UHI shifted by k σ of the frame, with SW
       and the solar geometry left as they are, so that they stay consistent with the
       shadows;
    3. a bank of patches with altered morphology: building and tree heights scaled, then
       shadows (GLIDE-SOL's function) and sky view factor recomputed offline.

    "Mixed patches" are dropped. Under cut-mix every piece is a real training input, and
    swapping channel groups makes physically impossible inputs, so g would learn
    inconsistency rather than novelty.
  - **Calibration:** amplitudes (k, the scale factors) are set so that the median distance
    of each family lies between the 99th and the 99.9th percentile of the training cities'
    distance (2013-2020): static for family 3, conditioning for families 1 and 2. The
    distances are measured with the distance model fitted on those cities, and the held-out
    cities are never used. Reason: white noise of 1 SD in the encoded inputs lies at a
    Mahalanobis distance of ~1273 (static) and ~374 (conditioning), against a training
    median of 4.22 (`docs/research/revision_20261111/README.md` §2). A family that cannot
    reach the band is dropped.
  - **Cost gate for family 3:** if the cost of ~10,000 patches is projected above 8
    GPU-hours on GPUs 0-3, or the band is not reached, family 3 is dropped, and the paper
    states that g cannot see static novelty by construction.
  - **The two measurements** (each family's distance; family 3's cost) come after this
    tag and before any SDE U-Net training. The tag fixes the rule (band, gate); the
    measurements only apply it, so k, the scale factors and the fate of family 3 follow from
    the rule and are recorded in a dated note before training.
- **Diagnostic on g, prediction written now.** The quantity is the mean g per encoder level
  on training inputs, perturbed inputs, the training cities 2022-23 and the held-out cities.
  Prediction: trained on families 1-2 only, the held-out cities' mean g exceeds the training
  cities' 2022-23 mean by no more than 0.05 at any level; with family 3, it is higher at
  Torino. A reading, not a criterion.

### Reading of the second round (daytime, primary stratum)

- **Collapse:** an arm (MC dropout, concrete dropout, SDE U-Net, LOCO) whose mean spread
  on the training cities (test stage) is below 10 % of the new ensemble's is reported as
  collapsed, with its known cause (p → 0, g ≈ 0), and has no further role.
- **One arm collapsed, the others not:** the reading is made on the arms that did not
  collapse. If all three comparators collapse, the methodological comparison reports that
  no comparator produced a spread. The question "mechanism or reference" then rests on the
  ensemble and LOCO alone, and the limit is declared.
- **Criterion 1** verdicts are reported per arm (within as primary, R_c beside it); this
  table reads no further meaning into a disagreement on criterion 1.
- **Criterion 2 across the arms that did not collapse, the ensemble included:**
  - *All fail like the ensemble* (fail, every interval below 0): with σ off its floor, the
    failure is attributed to the mechanism "spread against σ", no longer to the floor. The
    decision goes to the go/no-go (issue #47).
  - *At least one comparator passes and the ensemble does not:* the mechanism matters. This
    is reported per arm, and thesis (b) is not claimed for the ensemble.
  - *Anything else* (mixed, intervals straddling 0): inconclusive, reported with the gaps
    side by side.
  - The delivered model is chosen only by the delivery rule above (standard against
    LOCO), never by the comparators.

## Amendment (2026-11-11, second): go on thesis (b), and where it is decided

Decided with the user on 2026-11-11, in the grilling of issue #47 (wayfinder map #39),
after the revision above was tagged (`revision-2026-11-11`, commit `e49bb4d`), and before
any checkpoint of the new recipe exists and before any model is run on the agreed forecast
cycles. The alternative was a no-go: take thesis (b) out of the manuscript and report the
ensemble spread as exploratory. It was rejected because the forcing and new-city axes are
still unseen and Q15 of `docs/cee_manuscript/README.md` already fixes what a failure does to
the paper. A no-go would only have avoided a negative result that the paper is ready to
report.

Reason for this amendment: as registered, criterion 2 is judged only on the held-out
cities (section "Criterion 2"), which have been seen since 2026-11-05, and the
amendment of 2026-10-27 made the errors on the forecast cycles, the discard curve included,
"secondary, no verdict". So no population was left on which criterion 2 could be
confirmatory, and thesis (b) could at best have passed criterion 1. That amendment's
reason (exceedance scores need event days) applies to Brier, reliability and BSS. It does
not apply to the discard curve, which needs only the errors.

Names: "ensemble spread" below is the quantity this ADR calls **epistemic spread**
(section "Quantities"); the name follows `CONTEXT.md`, which keeps "epistemic" for a spread
that has passed both criteria. Daytime on the cycles is the rule of section "Populations"
(sun elevation at t − 30 min, as GLIDE-SOL places it) applied to each valid hour.

- **Criterion 2 on the new cities: a verdict.** On each of Bari, Catania, Firenze and
  Milano:
  - the statistic is the registered one: the area between the discard curve by residual
    scale and the discard curve by ensemble spread, over 0-50 % discarded, on daytime
    pixel-hours;
  - it is computed on the five agreed cycles, against GLIDE-SOL's UTCI on those cycles;
  - the evaluation sample, coverage weights and 1/16 thinning are those of the other axes;
  - the bootstrap resamples the cycles' days within the city, 1000 replicates, 95 %.

  It passes if the interval lies above 0 in every tested city (all four, if each has its
  five clean agreed cycles; 60/60 cycles passed the verifier, amendment of 2026-10-27).
  Otherwise it is mixed or fail, naming the cities. As on the new-city axis of criterion 1,
  a city with fewer than five clean agreed cycles is described, not tested, and if no new
  city is tested criterion 2 on the new cities is not evaluated (not failed). "Spread within
  σ classes" is reported beside it, as for the held-out cities. With ten to twelve days per
  city (five 49-hour cycles, amendment of 2026-10-27) the test has little power. An interval
  that straddles 0 gives "mixed", not "pass", and the paper says why.
- **Criterion 2 elsewhere:** on the eight reference cities' cycles it stays secondary, with no
  verdict (amendment of 2026-10-27). On the held-out cities (2022-2023) it keeps its
  registered verdict, reported as exploratory.
- **What decides thesis (b).** Only the delivered model (delivery rule above) is judged.
  Thesis (b) is claimed only if all three of these pass:
  - criterion 1 on the **forcing** axis (ratio within city, every tested reference city);
  - criterion 1 on the **new-city** axis (spread at equal static distance, every tested new
    city);
  - criterion 2 on the **new cities**.

  "Mixed", "fail" or "not evaluated" on any of the three means thesis (b) is not claimed.
- **Verdicts reported, confirmatory and exploratory apart.** This supersedes the rule "the
  criterion passes if all three evaluated axes pass" (amendment of 2026-10-27). Criterion 1's
  confirmatory verdict is the forcing and new-city axes together. Its place-axis verdict, and
  criterion 2's on the held-out cities, are reported beside them as exploratory. They neither
  support thesis (b) nor block it.
- **The reading table of the second round is read the same way.** Its row "at least one
  comparator passes and the ensemble does not: ... thesis (b) is not claimed for the
  ensemble" is a reading on the held-out cities. It is reported, but it no longer decides
  thesis (b), which only the three verdicts above decide. Its row "all fail like the
  ensemble" sends the decision here, and the next item settles it.
- **No third round.** If the second round's reading gives "all fail like the ensemble"
  (reading table above), the confirmatory run on the cycles is still done, because
  criterion 1 is reported, and thesis (b) is reported as failing (Q15). No further revision
  of the model or of the criteria follows from that outcome. The same holds if the
  confirmatory verdict fails: the paper reports it.

Tag `preregistration-2026-11-11` marks the commit carrying this amendment.

## Amendment (2026-11-11, third): what enters the forcing and new-city axes (issue #44)

Decided with the user on 2026-11-11 in the grilling of issue #44 (map #39; decisions in
its resolution comment, https://github.com/meteocima/GLIDE_DL/issues/44). It should have been carried by the previous amendment's
tag, and is added here, before any model is run on the agreed cycles. Corrected the same
day after the code review (tag `preregistration-2026-11-11c`, see the last item). #44 fixes
what enters the two axes. How criterion 1 is read on them is fixed by the revision of
2026-11-11 (new-city axis) and, for the forcing axis, which the revision left unchanged, by
the amendment of 2026-10-27.

- **Model:** only the model the previous amendment pre-registers (the delivered model) is
  run on the agreed cycles. Another arm (`ens_fc_v2`, MC dropout) enters only through a
  later tagged amendment.
- **Hours and inputs:**
  - every hour the forcing covers, leads 0..48, is scored. The horizon is +48 h; a 72 h WRF
    would be a separately registered extension (ADR 0011, amendment of 2026-11-11);
  - the conditioning on WRF cycles follows ADR 0011's amendment of 2026-11-11 (patch-core
    average, history from the previous forecast cycle, day means, degraded fallback);
  - **degraded estimates** (previous forecast cycle missing) count in the verdicts, because
    they are what the system produces in operation. Their hours are also reported apart;
  - statics as on the reference, except the height channel, which comes from the MET
    (`forecast_height.forecast_statics`, ADR 0014, issue #38);
  - the cycles are ingested into the ADR 0015 layout as a forecast variant, so the
    evaluation sample, positions and scoring are the same on every axis.
- **The ERA5-Land side of the forcing axis:** ERA5-Land forcing ends on 2023-12-31, so the
  2026 cycle dates (2026-08-03 → 09-03, 8 reference cities) are built through GLIDE-SOL's
  preprocessor, without the solver. `UHI_CYCLE` covers the same window as the corresponding
  WRF cycle, so only the meteorological source changes. The statics are the historical `fc`
  ones. The data and the earlier METs were asked of Andrea Zonato on 2026-11-11
  (`<research notes>` §F); his answer changes no decision here. If
  this side cannot be built, the forcing axis is "not evaluated", not failed. Under the
  previous amendment, "not evaluated" still means thesis (b) is not claimed.
- **Lead strata:** the spread ratio and the secondary errors are also reported by lead band
  (0-24 h, 25-48 h), with no verdict per band. Errors on water pixels are reported apart at
  every lead (ADR 0014, amendment of 2026-11-11).
- **No peeking:** the chain is developed and tested only on non-agreed cycles (2026-08-07,
  09-03/04/05). On the five agreed cycles, until the delivered model's confirmatory run,
  only completeness and finiteness checks of inputs and outputs are allowed: no spread,
  ratio or error. #44 said "before the tag". The tag now exists, so the bound is set at the
  confirmatory run.
- **Corrections of 2026-11-11, after the code review**, before any run on the cycles:
  - the source of the water-temperature gap: ERA5-Land T2M in four cities, not the cycles;
  - two unsourced statements on cell sizes removed;
  - the horizon, the data request and the 2026-10-27 condition transcribed;
  - the cold start declared (ADR 0014);
  - three rules the user agreed on proposal: water errors apart at every lead, not only at
    +24-48 h (the first date differs too); lead 0 in the first band (0-24 h instead of
    +1-24 h); degraded estimates counted in the verdicts and also reported apart.

Tags: `preregistration-2026-11-11b` marks the first version of this amendment and of the
ADR 0011 and ADR 0014 amendments of the same day. `preregistration-2026-11-11c` marks the
corrected version.

## Amendment (2026-11-22): the members' NLL weight, declared post hoc (issue #57)

The revision of 2026-11-11 fixed σ_min 0.01 °C and kept "everything else in the members' recipe
unchanged". Trained that way (`ens_fc_v3`, `ens_fc_v4`), the median lost 15-20 % of val MAE
against `ens_fc_v2`. Issue #57 traced it to the Student-t NLL setting the shared trunk's Adam
normalisation and **changed one item of the recipe: the NLL's weight in the loss, λ_nll, from 1 to
0.1** (ADR 0008, amendment of 2026-11-22; ensemble `ens_fc_v5`). This change is **post hoc** with
respect to this protocol and is declared here. Its basis:

- **Data seen.** Training cities and years, and the 2021 validation year only (val MAE, NLL, and a
  single-member σ discard statistic on `--stage val`). No test year (2022-23), held-out city,
  forecast cycle or new city was evaluated by any #57 run, and no protocol statistic (criteria 1
  and 2, BSS, recalibration trigger) was computed. The acceptance criteria were fixed before the
  arms were trained (#57 comment of 2026-11-17) and restated for `ens_fc_v5` in its launch commit
  `7a2020f`, before training.
- **Checkpoint.** #57 scored the epoch-49 checkpoints; the protocol's rule (best checkpoint by
  `val/nll`) is unchanged, and for all four `ens_fc_v5` members it selects that same epoch 49
  (`docs/research/ens_fc_v5_acceptance/val_history_member_*.csv`).
- **What #57 says about σ_min.** On validation and for one member, σ's ranking of errors relative
  to the error level was not found to depend on σ_min: 0.213 for the same-code σ_min 0.2 control
  against 0.198-0.220 at 0.01 (`docs/research/issue57_arms/`, `docs/research/ens_fc_v5_acceptance/`).
  What the revision lowered σ_min for, criterion 2 (σ against the ensemble's spread), is not
  tested by this and stays decided by the protocol run. σ_min stays 0.01; at 0.2 the 80 %
  interval covers 96 % on validation, at 0.01 it covers 78-79 %.

The protocol runs (#55, #56) use `ens_fc_v5`. Nothing else in this protocol changes.

## Declared deviation (2026-11-23): inputs of the agreed cycles read beyond completeness and finiteness (issue #54)

The amendment of 2026-11-11 (third) allows only completeness and finiteness checks of inputs
and outputs on the five agreed cycles until the confirmatory run. On 2026-11-23, while the
ERA5-Land side of the forcing axis was being built (#54), an input-consistency script went
beyond that. The user declared it a deviation the same day. What was read, and what was not:

- **Read.** `docs/research/era5land_side/facts.py` opened Andrea Zonato's ERA5-Land 2026
  forcing files of the four remaining agreed cycles (2026-08-08, 08-11, 08-28, 09-01; eight
  reference cities). For each cycle file it computed the maximum absolute difference from the
  city's continuous series, field by field. All fields other than UHI_CYCLE were identical;
  UHI_CYCLE differed by up to 0.36 K. The script also printed the continuous series' maximum
  UHI_CYCLE over 00-11 UTC of each issue date and the count of non-finite values (none).
- **Not read.** Every value is meteorological forcing. No emulator was run on an agreed cycle.
  No target, prediction, spread, ratio, error or score of any agreed cycle was computed or
  seen. The WRF-Italy METs and GLIDE-SOL outputs of the agreed cycles were not opened.
- **Effect on the protocol.** None of the registered statistics depends on these values, and
  no decision was taken from them. The ERA5-Land side's design (#54 decisions, same day) was
  fixed on the development cycle 2026-08-07. The UHI difference was used only to declare that
  the hours before the issue time take UHI_CYCLE from the continuous series
  (`docs/research/era5land_side/README.md` §4). That declaration is recorded, not acted on.

Nothing in the protocol changes. The confirmatory report is to cite this deviation.

Tag `preregistration-2026-11-23` marks the commit carrying this declaration.

## Clarification (2026-11-23): the reanalysis climatology of the forecast cycles (issue #58)

"Verification references" and the amendment of 2026-10-27 fix the cycles' BSS reference for
the reference cities: the same city's reanalysis climatology for the same months and hours.
Building it needed readings the text does not fix. They were chosen with the user on
2026-11-23, before any emulator was run on an agreed cycle. None changes a rule. Code:
`climatology.MonthlyClimatologyReader`, `confirmatory.fixed_climatology_terms`,
`scripts/compute_pixel_climatology.py --months`, `evaluate_emulator.py --stage forecast
--climatology`, `verify_confirmatory.py --climatology`.

- **Period and reference.** All the reanalysis years, 2013-2023, of the `fc` reference
  (`climatology.CYCLES_CLIMATOLOGY_YEARS`, `CYCLES_CLIMATOLOGY_VARIANT`), counted per calendar
  month (August, September) and UTC hour. A cycle hour takes the month of its UTC date. The
  cycles (2026) lie outside these years, so the reference is out of sample.
- **Two readings from the same counts, both reported.**
  - *Per city* (`city_climatology`): the fraction of valid pixel-hours above τ over the
    population (the domain without the rim no scored core reaches, Q34). It stands in for
    the sample climatology, which the cycles are too few to estimate.
  - *Per pixel* (`pixel_climatology`): the fraction of days above τ at that pixel. It stands
    in for the secondary per-pixel climatology, and is reported only when the run was scored
    with it.
- **Probabilities fixed, Brier terms resampled.** Both readings' probabilities come from the
  reanalysis, not from the verified days, so they do not change across bootstrap replicates;
  the replicates resample the forecast's and the climatology's Brier terms jointly
  (`paired_brier_skill`). The per-city reading's Brier sum over a day-hour is c²W − 2cE + E,
  from the weight W and weighted events E already kept (`brier_terms`).
- **Which strata.** `hot` selects its pixel-hours on the reference itself, so no climatology
  is its reference: no BSS. Water strata are a subset of pixels, so the city's frequency is
  not their climatology: the per-pixel reading only. Every other stratum selects by time
  alone (hours of the day, lead band, degraded estimates) and gets both.
- **Population.** The per-city reading's population follows the run's patch
  (`coverage_weights` with the patch recorded in `meta.json`).
- **Scored thresholds.** The rule of the third round applies unchanged: a threshold gets a BSS
  in a city and stratum only with at least `MIN_EVENT_DAYS` event days; the others are listed
  with their count. Counted on the development cycles' full domains (2026-08-07 and
  09-03/04/05, eight dates per reference city): every date has some pixel above 26, 32 and
  38 °C in every city; 46 °C is reached on 0-4 dates (`docs/research/cycles_climatology/`
  `event_dates.py`, output `event_dates.txt`).
- **WRF-Italy only.** The BSS is reported on the WRF-Italy side, where the errors under
  forecast forcing are. The new cities get none (amendment of 2026-10-27).
- **Status.** Secondary, no verdict, as every error on the cycles.

## Clarification (2026-11-23, second): spread within σ classes when a resampled cell is empty (issue #59)

"Spread within σ classes" (`protocol.spread_within_scale_classes`) is a pre-registered
secondary of criterion 2, reported beside it on the held-out and new cities (revision and
second amendment of 2026-11-11). The text fixes the statistic, not what a bootstrap replicate
does when its days leave a σ class's top or bottom spread cell empty. Until now that replicate
gave NaN and turned the whole interval into NaN. The #55 development run found this in 58
interval ends, all in secondary strata (water, lead band +25..+48) of the new cities on the
single cycle 2026-08-07 (`docs/research/issue55_development_run/`). The agreed cycles give
at most fifteen UTC dates per city (five 49-hour cycles from 12 UTC, three dates each,
`forecast_cycles.AGREED_CYCLES`), so the primary stratum could be hit too. Chosen with the user on
2026-11-23, before any emulator was run on an agreed cycle. The statistic does not change.

- **Dropped and counted.** Per σ class, a replicate whose days leave the top or bottom spread
  cell empty (zero weight) has no ratio. A cell with weight but no error is not empty: its
  ratio is a value, kept. It is left out, and the class reports `dropped` of `replicates`.
  The 95 % interval comes from the others.
- **Not evaluated above 5 %.** If more than 5 % of the replicates are dropped
  (`protocol.MAX_DROPPED_SHARE`), the class reads "not evaluated", with the count as its
  reason and no interval. The remaining replicates would be conditioned on days that carry
  the cell, so their interval would describe that subset, not the city.
- **Empty on the full sample.** If the cell is empty on the full sample, the class has no
  ratio and reads "not evaluated" for that reason.
- **Status.** Unchanged: a secondary without verdict; the class reports `status`, not
  `verdict`. With no empty cell, `ratio`, `lo` and `hi` are bit-identical to before; each
  class also reports `dropped` and `replicates`.

Tag `preregistration-2026-11-23b` marks the commit carrying this clarification.

## Clarification (2026-11-24): the bootstrap's day when forecast cycles overlap (issue #60)

The bootstrap resamples "days" within each city (section "Statistics"; on the cycles,
"the cycles' days within the city", second amendment of 2026-11-11). The text does not say
what a day is when two cycles of one city cover the same date. A 12 UTC cycle's leads 0..48
touch three UTC dates, so cycles issued less than three days apart share one or more
dates. `evaluation.CityDays` keys days by UTC date per (stratum, city), so the leads of
such cycles add into one block.

The #55 development run has such cycles: 2026-09-03, 09-04 and 09-05
(`docs/research/issue55_development_run/`). Its Trento `all` stratum gives the 09-05 block,
covered by three cycles, a weight of 3.21 M, against 0.71-1.51 M for the dates of the
single cycle 2026-08-07. The scored positions are keyed by city and valid hour
(`evaluation.evaluation_origins`), so the overlapping cycles score the same pixels at a
shared valid hour. Each is scored at its own lead and against its own GLIDE-SOL target.

The agreed cycles (`forecast_cycles.AGREED_CYCLES`) share no date, so the confirmatory run
as registered is not affected. Chosen with the user on 2026-11-24, before any emulator was
run on an agreed cycle. No statistic changes.

- **The day is the UTC date.** It stays the date when cycles overlap, as the section
  "Statistics" reads: pixel-hours of the same date are strongly correlated, and the shared
  dates of overlapping cycles carry the same weather on the same pixels. Keying the block
  by (cycle, date) would resample them as if independent, and the intervals would narrow.
  A date covered by several cycles mixes their leads and weighs more than a single cycle's
  date. Readings on overlapping cycles (the development cycles) say so.
- **Overlap.** Two cycles overlap if their leads 0..48 touch a common UTC date, whether or
  not they share an hour (`forecast_cycles.overlapping_cycles`).
- **Recorded.** `verify_confirmatory.py` lists the run's overlapping cycles and their
  shared dates under `overlapping_cycles` in every report. The list is empty on the agreed
  cycles.
- **Refused in the confirmatory run.** `evaluate_emulator.py --confirmatory` refuses
  overlapping cycles before any checkpoint is read. `verify_confirmatory.py` refuses a run
  marked confirmatory that carries them. If cycles are added to the agreed set (an
  amendment is pending on the deleted 2026-08-04 cycle) and they overlap, that amendment
  must decide the block first.

Tag `preregistration-2026-11-24` marks the commit carrying this clarification.

## Amendment (2026-11-26): the second round's arms as they will be built and trained (issue #56)

Written before any checkpoint of these arms exists. It records three things: what the rule of
2026-11-11 gave once applied (#56 step 1), the readings the definitions above leave open, fixed
with the user on 2026-11-26, and the change of hardware. **All of it is post hoc** with respect to
the outcomes listed in the amendment of 2026-11-11, as that amendment already is. No test year,
held-out city or forecast cycle was read for any of it.

### What the calibration rule gave (#56 step 1)

Measurements, commands and the user's decisions: `docs/research/issue56_perturbations/README.md`
(commit `357502e`). Band: conditioning distance 11.42-13.84, static distance 11.86-18.79.

- **Family 1 is dropped.** Its median is 6.40 (the whole vector) or 6.61 (meteorology only), below
  the band, and it has no amplitude to tune.
- **Family 3 is dropped.** No reading reaches the band up to buildings scaled 6× (median ≤ 8.004).
  As the rule requires, the paper states that **g cannot see static novelty by construction**.
- **Family 2 is kept, alone.** Readings chosen by the user, which the definition leaves open: one
  random sign per sample, shared by the five series (a sample shifted warmer or colder as a
  whole); the day-mean T2M shifted by the same degrees as T2M; RH clipped to [0, 100], wind and LW
  to ≥ 0; k at the midpoint of the band. This gives **k = 2.07 frame σ** (median 12.63 on the
  fitting sample, 12.64-12.66 on three check samples), i.e. T2M ±10.21 °C, RH ±34.2 %, wind
  ±3.25 m s⁻¹, LW ±60.3 W m⁻², UHI ±2.36. SW and the solar geometry are left as they are.
- **The g diagnostic's prediction** was written for "families 1-2 only". It now applies to family 2
  alone: the held-out cities' mean g exceeds the training cities' 2022-23 mean by no more than
  0.05 at any level. The clause on family 3 (higher at Torino) no longer applies.

### SDE U-Net: readings fixed for the build

Monaco et al.'s code (`probabilistic-rainprediction@0a5ac32`, read again on 2026-11-26) is
followed except where stated.

- **g reads the conditioning (deviation from the code, forced).** In the code g is computed from
  the network's spatial input alone. Family 2 changes only the conditioning vector, so such a g
  would see identical real and perturbed inputs, and its BCE could not be learned. g is therefore
  a chain of FiLM residual blocks, one per encoder level, with its own conditioning MLP and no
  parameter shared with the trunk. Each level ends in a sigmoid, per pixel and channel, at that
  level's shape. Its input is the encoded spatial input (statics, sky view factor, shadow bits)
  and the encoded conditioning, i.e. the network's whole input.
- **Noise: one injection per encoder level**, as the code has one drift block per level. It is
  added to the output of each level's last residual block, before the downsampling, as σ·g·√Δt·ε
  with σ = 0.5 and Δt = 4/5 = 0.8 (the code's depth: input plus four levels). The bottleneck and
  the decoder carry no noise of their own; the noise reaches the decoder through the skip
  connections, as in the code.
- **F step.** g enters F's forward detached, so the members' loss (Huber + λ_nll·NLL, λ_nll 0.1)
  never reaches g.
- **G step.** Per batch, after the F step: the whole batch with label 0 and the same batch,
  family 2 applied, with label 1. Signs are drawn afresh each step. The loss is the BCE of the
  two, equal weights, mean within each level, summed over levels. This is the reading of "equal
  halves", and it is how the code composes the step.
- **Optimizers.** F and G each have their own, both with the members' recipe: StableAdamW
  β2 0.99, lr 1.5e-4, weight decay 1e-4, cosine schedule over the 50 epochs, gradient norm
  clipped at 1.0. The code uses one optimizer class at one learning rate for both, so this
  follows it. F's parameters are the trunk, the heads and ν; G's are g's alone.
- **Validation.** The same recipe on the validation sample (training cities, 2021), with signs
  drawn from a seed fixed per batch. The validation BCE (real and perturbed) and the mean g per
  level on each are logged every epoch. The checkpoint is chosen by `val/nll`, as for the members.
- **Inference.** Deterministic (no noise) in plain evaluation; 16 samples with noise in the
  protocol.

### Concrete dropout: readings fixed for the build

- **N = 3,352,952,169,792**, the valid pixel-hours of training cities × 2013-2020 (5 cities ×
  29,376 drawable hours, `PatchDataset.city_p`'s weights summed; command and per-city counts:
  `docs/research/issue56_perturbations/README.md`, "Concrete dropout N"). The estimate of
  2026-11-11 was ~4 × 10¹².
- **One p per residual block**, wherever the MC dropout arm has a dropout layer (every residual
  block of the encoder, bottleneck and decoder, before `conv2`); K_l = `conv2`'s input channels.
  Temperature 2/3, p starting at 0.1.
- **The p logits get no weight decay** (declared). AdamW's decay would pull each logit to 0, i.e.
  p to 0.5, a prior that is not Gal et al.'s. Their regulariser is then the only prior on p.
- **Inference: 30 passes**, as the MC dropout arm, so that the two dropout arms differ only in the
  mask's shape and the learned p. The relaxed mask is used at inference as in training, as in
  the authors' code.

### Arms, names, and hardware

| run | arm (`evaluate_emulator.py --arm`) | what |
|---|---|---|
| `mcdrop_fc_v5` | `mc_dropout` | p 0.1, 30 passes |
| `concrete_fc_v5` | `concrete_dropout` | spatial concrete dropout, 30 passes |
| `sdeunet_fc_v5` | `sde_unet` | SDE U-Net, family 2, 16 samples |
| `loco_fc_v5` members 0-4 | `ensemble` | member k leaves out training city k (Napoli, Palermo, Bologna, Trento, Venezia-Mestre), seed k, validated on its four seen cities |
| `ens_fc_v5_leonardo` member 0 | `single` | hardware control: `ens_fc_v5` member 0's recipe and seed |

`sde` stays the name of the bottleneck SDE (`sde_fc_v2`). All runs use `ens_fc_v5`'s recipe (σ_min
0.01, λ_nll 0.1, StableAdamW β2 0.99, lr 1.5e-4, 50 epochs × 65,536 samples, frame
`era5land_frame_v2`), seed 0 unless stated, one relaunch with seed 1 if an arm diverges, declared.

- **Hardware (declared confounding factor).** These nine runs are trained on CINECA Leonardo, one
  A100 64 GB each (ISCRA C `IscrC_GLIDE-DL`, QOS `boost_qos_lprod`, 4-day limit), as nine
  independent jobs. This replaces "two rounds on GPUs 0-3" (amendment of 2026-11-11). `ens_fc_v5`
  was trained on the group's L40S. Same code commit and lock file, same store (transferred and
  checked unit by unit against the workstation's manifests, issue #61), same frame. Different GPU, driver,
  CUDA kernels and bf16 rounding, so no run is bit-reproducible across the two machines.
- **Where the confound enters a comparison.** `compare_arms.py` pairs each seed-0 arm with
  `ens_fc_v5` member 0, and delivery rule (ii) compares LOCO's MAE with the standard ensemble's.
  Both compare a Leonardo run with an L40S run.
- **The control measures it.** `ens_fc_v5_leonardo` member 0 differs from `ens_fc_v5` member 0
  only in the machine. Its difference from the L40S member (val MAE, NLL, σ; on the place axis
  with `compare_arms.py`) is reported beside every arm-vs-ensemble comparison, as the size of the
  hardware effect. It decides nothing, and no criterion or rule changes. Its training uses only
  training cities and 2013-2021, like every run here.
- **Scoring stays on the workstation.** The store on Leonardo holds only training cities 2013-2021, so the
  test years, the held-out cities and the cycles are scored on the workstation. Checkpoints come back
  through the datamover, by `sftp` only, checked by size and digest.

Tag `preregistration-2026-11-26` marks the commit carrying this amendment.

## Clarification (2026-11-26, second): g's floor in the SDE U-Net, and a second, declared variant (issue #56)

Found while building the arm, before any of its checkpoints exists. In Monaco et al.'s code, each
level of g is an `EncBlock` whose last layer is a ReLU, and the sigmoid is applied after it
(`models/unet.py` `EncBlock`, `models/sde_unet.py:14-17`, `probabilistic-rainprediction@0a5ac32`).
So **g = sigmoid(ReLU(·)) ≥ 0.5**: on real inputs the BCE can push g only down to 0.5, never to 0,
and the noise never falls below σ·0.5·√Δt ≈ 0.22 at any level. Neither the paper nor the
amendment of 2026-11-26 says this.

Decided with the user on 2026-11-26: **both readings are trained, each as its own arm, both
reported, and neither is chosen after the fact.**

- **`sde_unet` (`sdeunet_fc_v5`), the comparator arm:** g ≥ 0.5, a ReLU before each level's sigmoid
  as in the code. Its limit is declared: at every level the noise amplitude can at most double
  between real and novel inputs.
- **`sde_unet_free` (`sdeunetfree_fc_v5`), a declared ablation:** g ∈ (0, 1), sigmoid on an
  unbounded output. Everything else is identical. It may collapse in distribution (g → 0 on real
  inputs), and is then reported as collapsed by the reading table's rule.
- Both get the reading table of 2026-11-11 as written. The ablation is reported beside the
  comparator arm. It does not count as a third comparator in the rule "at least one comparator
  passes and the ensemble does not"; there, `sde_unet` alone stands for the SDE U-Net. The runs
  become ten.

Tag `preregistration-2026-11-26b` marks the commit carrying this clarification.

**Correction (2026-11-26, after the code review of the build).** The amendment above says the
runs share "the same code commit and lock file" as `ens_fc_v5`. They do not: `ens_fc_v5` was
trained at `7a2020f`, the ten runs at the build's commit, which `train_member.sbatch` prints and
MLflow records. The members' code path is unchanged between the two (the second-round switches
default off; `tests/integration/test_emulator_checkpoints.py` rebuilds every `ens_fc_v*` member),
so the control differs from `ens_fc_v5` member 0 in the machine and in the commit, not in the
recipe. The ten runs share one commit. No rule changes.

## Amendment (2026-12-01): the agreed cycles restored to five, a sixth added, and the wind of the rewritten METs

Decided with the user on 2026-12-01, after Andrea Zonato's answers of 2026-11-26. Before any
emulator was run on an agreed cycle. The checks made for it read our pre-rewrite copies, dates and
statics only, no target, prediction or score of an agreed cycle:
`<research notes>`.

- **2026-08-04 is an agreed cycle again.** It was deleted from the archive on 2026-11-11, so the
  amendment of 2026-11-11 left four. Zonato re-ran it on 2026-11-26 for the 12 cities with the
  chain of 2026-10-26: solver `48228836` with patch `f8569a3a4f18`, METs from FORECAST_UTCI
  `7cb812a`, the 2026-10-26 runner (`eeb35d5`), 16 tiles. The WindCoeff are his exact rebuild of
  the old ones: bit-identical to all bands of our 20 statics as GLIDE-SOL reads them
  (`check_windcoeff.txt`).
  - Before running it he re-ran the 2026-08-08 cycle for 11 cities, and 2026-08-07 for Milano,
    with the same chain: all 16 rasters and 16 metfiles were bit-identical to the archive (his
    folder `wind_tables/`, `accept*_compare.txt`).
  - Output in `runs/<City>/2026_08_04_12__2026_08_06_12/`.
- **Its previous cycle is not stitched (declared).** The 2026-08-03 MET, from which the emulator
  takes the hours before the issue time, could not be stitched to its own previous run: the WRF
  of 2026-08-02 no longer exists.
  - Zonato measured the effect on 2026-08-10, building that MET with and without stitching. In
    the hours 00-11 UTC of the next day, the ones the emulator reads, only UHI_CYCLE changes: up
    to 0.80 K at Napoli and 0.58 K at Trento, at night. From step 24 on, everything is identical.
  - The file has 48 steps, from 13 UTC.
  - It is used as it is (`wind_tables/MET_20260803_senza_cucitura/`, to be copied into
    `data/`), so 2026-08-04 is not marked degraded. The difference is reported with the
    confirmatory run.
- **2026-09-06 is added as a sixth agreed cycle**, as a margin in case a cycle fails the
  verifier. Of the cycles still on disk, it is the only one that shares no UTC date with the other
  five (clarification of 2026-11-24) and was never scored in development (`check_overlap.txt`).
  Zonato runs it with the same chain, for the 12 cities on WRF-Italy and for the 8 reference cities
  on ERA5-Land, whose forcing is extended past 2026-09-03.
  - `MIN_CYCLES` stays 5: a city with five clean agreed cycles of the six is tested.
  - The thesis (b) rule of the second amendment of 2026-11-11 reads "every agreed cycle" as the
    six.
- **The wind of a MET rewritten on 2026-11-17 is s × U10_ORIGINAL.** That day the METs in `data/`
  were rewritten: U10/V10 became a potential wind, and U10_ORIGINAL/V10_ORIGINAL the raw WRF wind.
  - The runs read s × (U10_ORIGINAL, V10_ORIGINAL), with s the old rule's city factor. s is taken
    per MET from Zonato's `wind_tables/wind_scale_26oct.csv` (sha256 `53ed930c…5d656fc9`,
    132 rows).
  - Checked on our pre-rewrite copies of the 36 development METs: within 1.3·10⁻³ m/s
    (`check_wind.txt`).
  - This applies to the agreed cycles and to any cycle ingested from today's `data/`, and to the
    verifier's metfile comparison. The development cycles, ingested on 2026-11-11 before the
    rewrite, stay as they are.
  - The ERA5-Land 2026 forcing was not rewritten.
- **The ERA5-Land side's errors are scored against GLIDE-SOL forced by ERA5-Land.** Zonato's runs
  for the agreed cycles (`era5land_2026/runs/<CITY>/<cycle>/`, the reference chain with the old
  WindCoeff) are that side's targets. Until now, the side read the WRF-Italy targets.
  - The criteria of the forcing axis compare spreads, which use no target, so they do not change.
  - What changes is the errors of the ERA5-Land side (MAE, RMSE, bias, discard gap; secondary,
    no verdict) and its `hot` stratum, which is selected on the side's own reference.

Tag `preregistration-2026-12-01` marks the commit carrying this amendment.

**Clarification (2026-12-01, after the code review of the build).** The amendment above names
`wind_scale_26oct.csv` as the source of s. The 12 unstitched 2026-08-03 METs, the history of
2026-08-04, are rewritten files too, and their s is in a second table of Zonato's,
`wind_tables/wind_scale_20260803.csv`, with the same columns. That s equals the factor his
conversion wrote into the raw METs (`applied_z0_scale_in_raw`, `rel_diff` 0). Both tables are
read (`forecast_cycles.WIND_SCALE_TABLES`):
- a missing table stops the ingestion;
- a MET given two different factors is refused.

Checked on the 12 files: each passes the aligned-chain check with its declared waiver and is read
as issued at 12 UTC. The digest of the main table is recorded with every ingested cycle
(`cycle.json`, `wind_scale.tables_sha256`), not pinned: Zonato appends rows for new cycles
(2026-09-06), which changes the digest. No rule changes.

Tag `preregistration-2026-12-01b` marks the commit carrying this clarification.

## Note (2026-12-04): an SDE U-Net whose g learns novelty from a real city left out of F (issue #62, exploratory, post hoc)

Decided with the user on 2026-12-04, in the grilling of #62, before any code of this arm exists
and before it is trained. **All of it is post hoc and exploratory.**
- It was decided after the second round was read on the place axis (#56 step 4: g at its floor
  or ≈ 0 on every real input; `docs/research/issue56_round2/README.md`).
- It was also decided after the static-sensitivity probe (`docs/research/issue62_static_probe/`).
- The amendment of 2026-11-11 (second) says "no third round", so this arm is not one. It is not
  part of thesis (b), never becomes the delivered model, and changes no rule above.

**Why.** On real inputs, `sde_unet`'s g was 0.5 (its floor) everywhere and `sde_unet_free`'s was
≈ 0, so g never marked the held-out cities. Family 2 is trivially separable, and with families
1 and 3 dropped, g could not see static novelty. Two readings point to a real unseen city:
- LOCO's left-out member departs from the other members 1.6-5.2 times as much on the city it
  never saw, against a null of 0.95-1.08 (#56 step 4);
- static noise does not reproduce that novelty (the probe).

**Design (`sdeloco_fc_v5`).**
- **Members.** Five runs, members 0-4. Member k leaves out training city k (Napoli, Palermo,
  Bologna, Trento, Venezia-Mestre, LOCO's order), with seed k.
  - Each is an SDE U-Net whose F is trained on its four seen cities with the members' recipe:
    σ_min 0.01, λ_nll 0.1, StableAdamW β2 0.99, lr 1.5e-4, 50 epochs × 65,536 samples.
  - The frame is the shared `era5land_frame_v2`, the same declared leak of input statistics as
    LOCO's.
  - The checkpoint is chosen by `val/nll` on the four seen cities, 2021. F never sees the
    left-out city, in training or in selection.
- **g reads only the spatial input** (encoded statics, sky view factor, shadow bits), not the
  conditioning. This departs from the amendment of 2026-11-26, which needed the conditioning
  for family 2; here it removes the shortcut of recognising a city by its climate. g is free in
  (0, 1): no ReLU floor, as `sde_unet_free`. Noise, levels, σ 0.5 and Δt 0.8 are as in
  `sde_unet`.
- **No perturbation family.** g's targets:
  - **0** on every pixel of the four seen cities;
  - **a graded label** on the left-out city's pixels. The label is the pixel's static Mahalanobis
    distance from the four seen cities (2013-2020, refitted for each member), mapped linearly
    from 0 at that distribution's 50th percentile to 1 at its 99.9th, and clipped.

  Seen cities stay at 0 even where they are far, so g is not a function of distance alone. A g
  driven by the distance alone would make criterion 1, read at equal static distance, ≈ 1 by
  construction.
- **G step.** Per batch, after the F step: half from the four seen cities (target 0) and half
  from the left-out city (graded target), with equal weights. The loss is the BCE on g's logits,
  mean per level, summed over levels. F's and G's optimizers are as in `sde_unet`.
- **Validation** (diagnostic only) logs, each epoch, g's BCE and mean per level on the seen
  cities and on the left-out city, 2021. The left-out city is a training city, not a held-out
  one, so no verification population is read.
- **Inference.** The arm is the mixture of the five members with 6 noise samples each, 30
  components. This departs from `SDE_UNET_SAMPLES` = 16: 80 components would cost ~2.5 times
  MC dropout's scoring. 30 matches the dropout arms.
- **Hardware.** Leonardo, one A100 per run, `lprod`, like the second round. The machine effect
  is the one the control measured (#56 step 4). First a smoke run: Trento seen, Bologna left out,
  2018, 2 epochs. The five runs are launched only after the user has the smoke's timings.

**Reading, fixed now (place axis, daytime, 2022-2023).**
- **(a) g diagnostic, verdict.** For every member, the mean g on the held-out cities (Roma,
  Pescara, Torino) exceeds its mean g on its own four seen cities, test years, by at least 0.05
  at one or more levels. As a check that g learned at all, the same is reported for the
  member's left-out city in the test years. The arm "sees novelty" only if (a) holds for all
  five members.
- **(b) Criterion 2, verdict.** On the 30-component mixture, as registered: the discard gap
  against 0 in each held-out city, with the spread within σ classes beside it.
- **(c) Criterion 1, reported without a reading.** As for LOCO, the training cities' spread
  includes each member's left-out city, so the ratio is biased low by construction. The collapse
  floor is applied against `ens_fc_v5` as for every arm.
- **(d) Against LOCO**, the same split structure without SDE noise. `compare_arms.py` gives the
  paired MAE ratio and Brier skill, test and held-out; the two spreads are described beside it.

If (a) fails, g did not learn novelty that transfers to unseen cities, and that is reported as
the arm's result. If (a) holds and (b) fails, a novelty-gated spread does not rank errors better
than σ.

Tag `preregistration-2026-12-04` marks the commit carrying this note.

**Correction (2026-12-04, after the tag).** A typo in (a), "at one or more levels or more", is
read "at one or more levels". No rule changes.

## Correction (2026-12-14): days per city on the agreed cycles

The amendments of 2026-10-27 and 2026-11-11 (second) say "ten to twelve days per city" for five
49-hour cycles. A cycle issued at 12 UTC runs to 12 UTC two days later, so it spans three UTC
dates, each with daytime hours, and the agreed cycles share no date (clarification of
2026-11-24; `forecast_cycles.AGREED_CYCLES`). A city with five clean cycles therefore has 15
days, and 18 with the sixth (amendment of 2026-12-01). The count was a description of power,
not a rule: no rule changes. Found while drafting the manuscript's Methods
(`docs/cee_manuscript/manuscript_plan.md` §9).

## Declared deviation and note (2026-12-14): the sixth agreed cycle as delivered (issue #55)

Andrea Zonato delivered the 2026-09-06 12 UTC cycle on 2026-12-14 (email to the user, the same
day), before any emulator was run on an agreed cycle. Facts, scripts and outputs:
`<research notes>`.

**Checked, as allowed.** The verifier (`check_forecast_cycles.py`) passes 72/72 city-cycles:
the six agreed cycles in all 12 cities. The forcing axis has the 8 reference cities and the
new-city axis Bari, Catania, Firenze and Milano (`check_20261214.json`).

**Read beyond completeness and finiteness (declared deviation, as on 2026-11-23).**
- The extended ERA5-Land series was compared value by value with the earlier one on their
  common hours (08-03 00 → 09-03 23 UTC), which include the agreed cycles 08-04 … 09-01. Every
  variable is equal, with the same wind rule and cell as the training forcing.
- One attribute of each 09-06 run's MET as read by the solver was opened: `applied_z0_scale`
  of U10.
- No target, prediction, spread, error or score of an agreed cycle was computed or seen, and
  no decision was taken from these values.

**What the inputs are, as delivered after `preregistration-2026-12-01`.**
- **ERA5-Land series.** The continuous series is a new file,
  `era5-land_<CITY>_20260803_20260909.nc`, 912 hours without gaps, equal to the earlier one
  on its hours. The code now reads it (`layout.era5land_2026_paths`).
- **History of the 09-06 cycle in the new cities.** For Bari, Catania, Firenze and Milano,
  the 2026-09-05 METs were built by Zonato on 2026-12-14 with the same chain, so that the 09-06
  cycle is stitched as registered. Zonato reports that rebuilding Napoli's 09-05 MET the same
  way gave the file already in `data/`.
- **Wind table.** `wind_scale_26oct.csv` gained 16 rows: 09-06 for the 12 cities, and 09-05
  for the four new ones. The 132 earlier rows are unchanged.
- **Table factor against the run's.** The table's factor differs from the one the 09-06 runs
  applied by 2.6·10⁻⁸ to 1.2·10⁻⁴ relative (largest at Venezia). The earlier rows show the same
  gap in their `rel_diff`. Zonato reports the cause: the chain averages Z0 over the stitched
  72 h, the table over the saved MET. The registered rule reads the table, and is kept.
- **Earlier agreed cycles.** Zonato reports that he re-ran Pescara's 2026-08-04 cycle before
  starting and found it identical to the archived one (16 rasters, 16 metfiles), that the
  earlier agreed cycles were not touched, and that the 1372 files written that day are all new.
  The verifier's checks of those cycles pass as before.
- **ERA5-Land cell attributes.** The historical `_for_solweig_fc` file lost `z0_city_m` and
  `Z0_CITY` in the 2026-11-17 wind rewrite, so Zonato read the cell's attributes from the
  2026-11-11 series. The extended series' `wind_z0_scale` and cell equal the training
  forcing's (`compare_series.txt`), which ingestion checks.

The confirmatory report is to cite this deviation, together with that of 2026-11-23 and the
unstitched 2026-08-03 history (amendment of 2026-12-01). Nothing in the protocol changes.

Tag `preregistration-2026-12-14` marks the commit carrying this declaration.

## Outcome (2026-12-15): the confirmatory run (issue #55)

The run used `ens_fc_v5` (epoch-49 members) on the six agreed cycles, at commit `6497e07`, which
carries tag `preregistration-2026-12-14`. It went through with no failure. Every city qualifies,
with six clean cycles and 18 days each. Results and logs: `docs/research/issue55_confirmatory/`
(`verdict.json`, README).

- **Criterion 1 on the forcing axis: pass.** The spread under WRF-Italy exceeds the spread under
  ERA5-Land in all 8 reference cities, with ratios of 1.26-1.59. The lowest lower bound is 1.16
  (Torino).
- **Criterion 1 on the new-city axis: mixed.** Bari passes at 1.14 (1.04-1.27) and Catania at
  1.21 (1.08-1.37). Firenze, at 1.06 (1.00-1.13), and Milano, at 1.03 (0.94-1.14), have
  intervals that include 1.
- **Criterion 2 on the new cities: mixed.** Bari passes with a gap of +0.028 °C (0.004-0.056).
  The intervals of Catania, Firenze and Milano include 0.
- **Thesis (b) is not claimed**, by the rule of the second amendment of 2026-11-11: all three
  verdicts must pass.

The report is to cite the declared deviations of 2026-11-23 and 2026-12-14, and the unstitched
2026-08-03 history (amendment of 2026-12-01).
