# GLIDE_DL

A deep-learning emulator of GLIDE-SOL's high-resolution urban thermal comfort
output. It learns to reproduce GLIDE-SOL UTCI fields over Italian cities from
morphology and meteorology, at a fraction of the physical model's cost, and
reports per-pixel exceedance probabilities for the UTCI thermal-stress
thresholds.

## Language

### The emulation problem

**UTCI**:
Universal Thermal Climate Index, in degrees Celsius. The single production
target of this project.
_Avoid_: thermal comfort, heat index, apparent temperature

**MRT**:
Mean Radiant Temperature. A legacy target from before 2026-04, retained only in
older code identifiers and checkpoints. Not a target, metric, output,
calibration variable, or paper contribution.
_Avoid_: using it as a synonym or stand-in for UTCI

**GLIDE-SOL**:
The physical model whose UTCI output this project emulates: a GPU-accelerated
SOLWEIG workflow, described in Zonato et al. (2026, Geosci. Model Dev. 19,
7389-7413). Its runs are the source of every target field in the datasets.
_Avoid_: the simulator, the physics model, SOLWEIG (that is the radiation core
GLIDE-SOL is built on, not the system we emulate)

**Reference**:
A GLIDE-SOL UTCI field that the emulator is trained or verified against. It is
simulated, never measured — the evidence package has no observations. Code says
`reference` (`reference_binary`, `reference_frequency`); `src/` is checked for the
avoided words by `tests/unit/test_reference_vocabulary.py` (issue #1).
_Avoid_: ground truth, observation, truth, actual

**Station measurement**:
UTCI derived from a weather station's measured variables. Used only by the legacy
Dortmund validation (`src/evaluation/station_validation.py`); never a **Reference**
and not part of the evidence package.
_Avoid_: observation, observed

**Emulator**:
The trained neural model, understood as a cheap stand-in for GLIDE-SOL under
identical inputs.
_Avoid_: the network, the predictor

**Retrospective emulation**:
Reproducing GLIDE-SOL UTCI from reanalysis inputs for a past period. The
protocol behind every result currently in the evidence package.
_Avoid_: hindcast, forecast

**Operational forecast**:
Reproducing GLIDE-SOL UTCI from NWP inputs with explicit issue and lead times,
causal temporal context, and a GLIDE-SOL run on the identical inputs. A claim
reserved for work meeting all of those conditions.
_Avoid_: forecast (unqualified), prediction, real-time

**Forecast cycle**:
One run of the forecast chain, identified by its issue time, producing UTCI at
every lead of that run. The unit at which forecast data is organized, stored and
verified.
_Avoid_: run (unqualified), forecast (as a countable noun)

**Issue time**:
The time a forecast cycle was initialized. Every frame a cycle contains was
computable at this moment, which is what makes reading frames on both sides of a
timestep legitimate for a post-processor.
_Avoid_: init, analysis time, start time

**Lead time**:
Hours from issue time to the timestep being predicted. Distinct from the
timestep's own clock time, and the axis along which forecast skill degrades.
_Avoid_: forecast hour, horizon, step

**Forecast**:
Anything forced by WRF-Italy: forecast forcing, forecast cycles, forecast runs. The
reanalysis side is ERA5-Land.
_Avoid_: forecast for "prediction of the emulator" (that is a prediction)

**WRF-Italy**:
The operational numerical weather prediction chain forcing the forecast-side
GLIDE-SOL runs: WRF, domain 3, ~2.5 km, one cycle daily at 12 UTC out to 48
hours. The forecast-side counterpart of ERA5-Land.
_Avoid_: WRF (unqualified — other WRF products on shared storage belong to
unrelated work), the forecast model, ICON (an earlier chain, retired)

**Training chain**:
The GLIDE-SOL code and static rasters that produced the reference the emulator is
trained on. A forecast run counts as the same physics only if solved by this code.
_Avoid_: historical chain, the solver (unqualified)

**Aligned chain**:
The forecast side brought onto the training chain's conventions: forcing averaged over
the hour ending at each stamp, direct and diffuse light split as on the reanalysis side,
the previous cycle joined in front for the day-level terms, and solved by the training
chain's code. Only its forecast cycles are evidence; the operational chain's are not.
_Avoid_: corrected forecast, new forecast, rerun

**Agreed cycles**:
The forecast cycles fixed with the reference's author before any result, the same for
every city and chosen by a rule blind to the weather. Only these count on the forcing
and new-city axes, so no cycle can be chosen after seeing a score.
_Avoid_: test cycles, selected cycles, random cycles

### Study area

**City**:
One Italian urban area, and the unit at which datasets, normalization
statistics, and evaluation are organized. Canonical names are the human
spellings — `Napoli`, `Roma`, `Venezia-Mestre`. Filenames and command-line
arguments carry their own spellings of the same place (`Venezia_Mestre`,
`Venezia`); those are storage and CLI details, not domain terms.

**Input standardization**:
The per-variable z-scoring applied to every model input, with statistics fitted
once over the training cities and shipped with the checkpoint (the frozen frame).
No statistics are fitted to the city being run, so any city can be run as it is.
_Avoid_: normalization (unqualified — the target is not normalized; this is
inputs only), preprocessing, scaling

**Roughness-corrected wind**:
The 10 m wind as GLIDE-SOL consumes it: the forcing wind multiplied by a
per-city factor from the ratio of the city's roughness length to the forcing
model's. Both the reanalysis and the forecast forcing carry it, with the same
formula and different forcing-model roughness. Distinct from input
standardization — this transform sits upstream, in the data, so pooling
statistics does not reach it.
_Avoid_: wind, wind speed, 10 m wind (all unqualified — they suggest a raw
physical quantity, which this is not)

**Training city**:
A city whose data may enter training, validation, normalization fitting,
calibration, or model selection. Napoli, Palermo, Bologna, Trento,
Venezia-Mestre.

**Held-out city**:
A city excluded from every stage of fitting, used only for inference. Always
qualified:
_in-regime_ — Italian, Mediterranean-summer, same pipeline (Roma, Pescara,
Torino); the spatial-generalization evidence.
_out-of-regime_ — outside the training climate and season, requiring patched
input statistics (Dortmund); exploratory transfer, and never evidence for
Italian Mediterranean-summer performance.
_Avoid_: test city, unseen city, OOD city, zero-shot (implies no per-city
setup; a new city still needs its statics and its forcing built)

**New city**:
An Italian city in neither the training nor the held-out set, run on forecast forcing
with statics from the GLIDE-SOL preprocessor and nothing fitted to it. It has no
reanalysis reference; its only targets are forecast cycles run with the aligned chain.
_Avoid_: held-out city (that one has a reanalysis reference), unseen city, forecast city

**Computed input**:
An input a GLIDE-SOL run makes for itself — walls, wall aspect, the Sky View Factor, the
tiling and the shadow codes on it — recomputed here with GLIDE-SOL's own code at the
training chain's commit, for a new city that has statics but no run. Used only once it
has come out equal, bit for bit, to what GLIDE-SOL's runs made on cities that have both.
_Avoid_: derived static, synthetic input, approximated input

**User city**:
A city chosen by someone running the released emulator, with statics from the GLIDE-SOL
preprocessor and forcing from any reanalysis or NWP they supply, and no GLIDE-SOL run to
compare with. Its outputs are applications of the emulator, never verified results.
_Avoid_: new city (that one has forecast cycles to verify against), target city, test city

**Release**:
GLIDE-DL v1.0 as published with the paper: the code, the delivered ensemble's weights and
frame, and the results the paper cites, self-contained so that it runs without access to
any private repository or archive of this group.
_Avoid_: package (unqualified), the public repo, the deliverable

**ERA5-Land reference**:
The GLIDE-SOL runs over the 8 cities for MJJAS 2013-2023 forced by ERA5-Land at a
single grid point per city, so forcing is uniform inside each spatial domain. The
reference the emulator is trained on.
_Avoid_: the reanalysis (ambiguous with the forcing product itself), the new runs

**VHR-REA_IT**:
The former forcing of the reference runs, retired with the ERA5-Land reference. The CMCC very-high-resolution reanalysis for Italy that forces the reference
runs: ERA5 dynamically downscaled to ~2.2 km with COSMO-CLM, hourly. Its cells
are what the border-mask seams fall between.
_Avoid_: WRF (that is WRF-Italy, the forecast-side forcing, not this), the
reanalysis, ERA5 (that is the parent, not this — and note ERA5-Land, a different
product at a different resolution, is a candidate replacement forcing)

**MJJAS**:
May through September, the only months the reanalysis source covers and
therefore the only season any model here has seen.
_Avoid_: summer, warm season

**Spatial domain**:
The full pixel grid of one city. The geometric sense of "domain".
_Avoid_: extent, region, area

**Out-of-domain**:
Outside the distribution the model was trained on — a different climate,
season, or city. The distributional sense of "domain", unrelated to the
spatial sense above; keep the two apart in prose.

### The urban surface

**Roof mask**:
The pixels GLIDE-SOL produces no value for, because they sit on building roofs
rather than at pedestrian level. They are absent from every reference field and
excluded from every metric.
_Avoid_: NaN mask, invalid mask, null mask

**Border mask**:
Meaningful only on the retired VHR-REA_IT reference, whose forcing had cells; the
ERA5-Land reference has none. The pixels where the meteorological forcing changes discontinuously between
adjacent forcing cells. **Not applied** — every city is scored over its full
valid domain, seams included, so the seam artefact stays visible in the metrics
rather than being quietly removed.
_Avoid_: edge mask, boundary mask

**Sky View Factor**:
The fraction of the sky hemisphere visible from a point, between 0 and 1. A
static morphological feature governing radiative exchange.
_Avoid_: SVF spelled out inconsistently, openness, view factor

**Shadow fraction**:
Shadow intensity at a pixel for a given sun position, between 0 and 1. The one
morphological feature that varies in time.
_Avoid_: shading, shadow map

**Shadow code**:
The emulator's shadow input (ADR 0011): per pixel and hour, two bits from GLIDE-SOL's
own shadowing on its own tiles — lit by buildings, lit by vegetation. By day 1 =
vegetation shadow, 2 = building shadow, 3 = sunlit; 0 = sun down. Precomputed for every
hour; replaces the shadow fraction of the previous datasets. The emulator takes the
codes of the predicted hour and of the two before it, because the reference's ground
memory is per pixel.
_Avoid_: shadow map, shadow mask

**Landuse**:
The surface-cover class of a pixel: paved/impervious/buildings, vegetation,
water, or sand/barren. The stratification axis for error reporting.
_Avoid_: land cover, surface type

### Uncertainty and thermal stress

**Threshold**:
One of the UTCI thermal-stress category boundaries in degrees Celsius. The
standard set is nine, from −40 to 46; the production configuration models the
five that carry signal in Italian summer (9, 26, 32, 38, 46).
_Avoid_: cutoff, level, bin edge

**Exceedance**:
The probability that UTCI at a pixel and time is above a given threshold. The
probabilistic deliverable, alongside the median UTCI field.
_Avoid_: alert probability, risk, breach

**Scale**:
The per-pixel spread parameter of the predictive distribution, in degrees
Celsius. With the median it defines the whole predictive distribution, from
which exceedance is read analytically.
_Avoid_: sigma spelled out inconsistently, error, variance

**Residual scale**:
The scale σ of a member's predictive distribution: the error the member expects on
inputs like its training data. The reference is deterministic and the emulator receives
almost all its inputs, so it is mostly the emulator's approximation error, with a small
irreducible part (the reference's quantization, the truncated ground memory). Emulation
uncertainty, not physical uncertainty.
_Avoid_: aleatoric uncertainty (implies irreducible noise in the data, false here),
surrogate residual uncertainty, noise, error bars

**Epistemic uncertainty**:
The emulator's own ignorance: the disagreement between equally trained models,
which should grow on inputs unlike training. A spread counts as epistemic only if
it passes both pre-registered criteria in confirmatory verdicts: it grows along the axes of
unseenness and it ranks the emulator's errors better than the residual scale does.
_Avoid_: model uncertainty, confidence, out-of-distribution score

**Ensemble spread**:
The standard deviation of the members' medians at a pixel and hour: what the ensemble
measures, whatever it turns out to mean. It is the usual estimate of epistemic
uncertainty, but it only sees the disagreement the training procedure produces, and with
few members it is noisy pixel by pixel. It is called epistemic uncertainty only once it
has passed both pre-registered criteria.
_Avoid_: epistemic spread, epistemic uncertainty (before the criteria pass), model spread

**Axes of unseenness**:
The three directions along which an ensemble spread must grow to count as epistemic: **place** (training
cities in the test years, then held-out cities in the same years, same reanalysis
forcing), **forcing** (the same city and valid hours, ERA5-Land forcing then forecast
forcing) and **new city** (training cities, then new cities, both on the same forecast
cycles). They are not one ordered ladder: each is unseen differently.
_Avoid_: ladder of unseenness (the former name), OOD levels, generalization tiers

**Confirmatory verdict**:
A verdict on data that no model had been run on and no decision had been informed by when
the rule judging it was fixed. Only confirmatory verdicts decide a thesis. A verdict on
data already seen is **exploratory**: reported, never decisive.
_Avoid_: final verdict, primary result (primary names a stratum or statistic, not this)

**Evaluation sample**:
The pixels every score and criterion is computed on: for each city and hour, a few
patches at positions fixed in advance, scored on their central part only. Every arm and
every axis of unseenness reads the same pixels. Each pixel counts by the inverse of how
often a core covers it, so the sample stands for the city's domain without its outer
192 m, which no core reaches. Whole-city maps are made only for figures.
_Avoid_: test set (that is the years 2022-2023), full-domain evaluation, validation sample

**Distance from the training data**:
How unlike the training cities' inputs an hour's meteorology or a pixel's surface is,
measured in units of the training data's own spread (a Mahalanobis distance). A
description of where the emulator stands, never itself a measure of its error.
_Avoid_: out-of-distribution score, novelty, OOD-ness

**Sample climatology**:
How often the reference exceeds a threshold over the verified period: per city and hour
of the day (the primary reference of the Brier skill score), or per pixel and hour of
the day (the secondary one, which already knows where the shade usually lies).
_Avoid_: climatology (unqualified, which suggests decades of observations), base rate

**Cycles' reanalysis climatology**:
How often the reference exceeds a threshold in the reanalysis (2013-2023), per calendar month
and hour of the day: the Brier skill score's reference on the forecast cycles, which are too
few for a sample climatology of their own (ADR 0017). Read per city over the population
(standing in for the sample climatology) or per pixel. Only the reference cities have one.
_Avoid_: climatology (unqualified), sample climatology (it is not computed on the verified days)

**Arm**:
One way of producing a predictive distribution that the protocol scores: the deep
ensemble, MC dropout, the bottleneck SDE, the single-member arm, the ridge baseline (and,
decided for the second round, not built: concrete dropout, the SDE U-Net and the
leave-one-city-out ensemble, ADR 0008). Only an arm with a spread (an ensemble spread or a
comparator's) can be judged on the criteria. An arm whose daytime spread on the training
cities is below a tenth of the delivered ensemble's is **collapsed**, and none of its
verdicts is read.
_Avoid_: model (each arm may be several models), method, variant (a variant is a
reference run)

**Mixture size**:
M, the number of components of an arm's predictive mixture: one per member for the
ensemble and the single-member arm, one per sample drawn for a comparator (30 MC-dropout
passes, 16 SDE samples), 1 for the ridge. Recorded in each scored run's `meta.json`
(`mixture_size`) by the run that drew it, never re-derived from the arm's name.
_Avoid_: ensemble size (unless the arm is the ensemble), number of models

**Leave-one-city-out ensemble**:
An ensemble whose members each leave out a different training city, so that every training
city is unseen by one member.
_Avoid_: city-bagging (bagging resamples, this excludes). Abbreviated LOCO once defined.

**Spread at equal distance**:
A city's ensemble spread compared with the training cities' at the same distance from the
training data (the "within" factor). It removes what a city's mix of near and far pixels
does to a pooled mean, such as a coastal city's large share of sea. Criterion 1's primary
statistic on the place and new-city axes (ADR 0017, revision of 2026-11-11), on the static
distance, with a day-block bootstrap interval.
_Avoid_: within (alone, in prose), normalized spread, corrected R_c

**Perturbed input**:
An input made from training-city data and moved away from it in a physically plausible way,
at a set distance from the training data, so that the SDE U-Net's noise has something to
learn against. It is never drawn from a held-out or new city.
_Avoid_: OOD sample, fake input, noisy input (white noise is what it replaces)

**Meteorological conditioning**:
The forcing and solar geometry the reference uses for the predicted hour: the hours
just before it, and terms of the whole day (some from later hours of the same day,
because the reference uses them). It enters the emulator as a vector per timestep
rather than as maps, because the ERA5-Land reference has no spatial forcing structure
inside a domain.
_Avoid_: meteo maps, meteo channels

### Attribution

**Attribution**:
The share of an emulator output, at one pixel, credited to one input group, relative to
a stated reference input. It explains the emulator, not GLIDE-SOL.
_Avoid_: feature importance (unqualified, it mixes "used by the model" with "needed by
it"), saliency, explanation

**Input group**:
A set of input channels that only make physical sense together (the 12 wind
coefficients; shadow at t, t−1, t−2; wall height and aspect; the lags of one forcing
series). The unit attributions are given for.
_Avoid_: feature, channel (a group has several)

**Morphological class**:
A set of pixels sharing an urban condition, at street scale (open field, street canyon,
under canopy, water, against a wall, courtyard) or at neighbourhood scale (a Local
Climate Zone). Attributions are aggregated over a class, wherever its pixels lie.
_Avoid_: context, stratum (a stratum is a time or temperature subset of the evaluation
sample), patch type
