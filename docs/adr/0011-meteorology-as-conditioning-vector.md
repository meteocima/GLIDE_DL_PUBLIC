# Meteorology enters as a per-timestep conditioning vector, not as maps

On the reference, forcing is one scalar per variable per hour for the whole
domain. Feeding it as constant maps — as the current models do, T frames deep —
reads and convolves millions of identical numbers and was the main cost in a
dataloader that already made epochs 5-7 h long. Instead:

- the **spatial input** is static morphology plus the shadow map at the predicted
  hour. GLIDE-SOL computes shadows internally and never saves them, so they are
  recomputed **on the fly per patch on the GPU**, with GLIDE-SOL's own shadowing
  function and sun position (t − 30 min), and with GLIDE-SOL's tile layout and its
  10-px halo: the shadow of a pixel sees exactly the obstacles GLIDE-SOL's tile saw,
  so the input carries the same tile truncation as the target (ADR 0014 keeps the
  seams). The patch's context window is therefore its tile window plus that halo.
  Precomputing them would cost ~1 byte/pixel/hour, ~9 TB for 8 cities over 11
  seasons; if the on-the-fly cost measured in the store prototype is too high, the
  fallback is precomputing daytime hours only. Letting the network infer shadows
  from the DSM was rejected: shadow is the dominant control on radiant temperature
  and long cast shadows are hard for a CNN;
- **meteorology and solar geometry** over an asymmetric window around the
  predicted hour (provisionally −6 h to +2 h; fixed in the prototype) go through a
  small dense network that emits a per-channel scale and shift for each U-Net level
  (FiLM). The window leans backward because surface thermal state depends mostly
  on past hours; at forecast leads the frames after t are part of the same cycle;
- the output is a **single frame**, and the temporal attention over maps goes away.

## Consequences

Forecast forcing is gridded (WRF d03 interpolated bilinearly, ~9×11 cells over
Napoli), unlike training. Inference on forecast is per patch, each patch
conditioned on its local forcing: a patch (~0.4 km at 128 px) is far smaller than
a WRF cell (2.5 km), so forcing is near-uniform inside it. Within-domain forcing
variability is an extrapolation the model never saw in training; it is declared as
such and is one of the things the epistemic spread (ADR 0008) is expected to flag.

## Amendment (2026-10-12): shadows are precomputed, every hour, not computed per patch

Measured on an L40S with GLIDE-SOL's own function (`scripts` benchmark, Napoli and
Trento tiles): the loop costs ~0.3 ms per iteration per Mpx, and iterates until the
ray clears the tile's highest point (`amaxvalue`, an absolute height: 471 m at Napoli,
982-1260 m at Trento) or leaves the tile. Shadows are local, so a patch can be shaded
exactly from a crop of patch + reach, where reach = relief / (tan h · 3 m); the crop
gives results identical to the whole tile (max |diff| = 0 at every sun height tested).
But even that minimal crop costs, per 256-px patch, 3.5 s at 5° sun, 0.5 s at 10°,
0.16 s at 20°, 0.03 s at 60° — orders of magnitude above the milliseconds a training
sample may cost. On the fly is rejected; the fallback becomes the plan, widened to
every hour:

- `scripts/precompute_shadows.py` runs GLIDE-SOL's `shadowingfunction_wallheight_23`,
  loaded from GLIDE-SOL's source at run time (not copied; source commit and function
  SHA-256 recorded in every file), on each city-year's GLIDE-SOL tiles with the 10-px
  halo clipped at the domain edge, and writes each core into the city mosaic, so the
  seams are the target's. Inputs are read as GLIDE-SOL reads them; the sun is
  GLIDE-SOL's: stamp − 30 min, lower-left corner of each tile core, 3 m altitude (or
  the median DEM if ≤ 0), zenith capped at 89°, azimuth unrotated.
- Each pixel-hour is a 2-bit code (bit 0 lit by buildings `sh`, bit 1 lit by
  vegetation `vegsh`); by day the codes are 1, 2, 3 (GLIDE-SOL clears vegetation shadow
  under building shadow), 0 means sun down. One 24-band uint8 GeoTIFF per city-day,
  256² tiles, zstd: ~1 bit/px by day, ~0.35 bit/px over 24 h (Trento: 5.9 MB/day).
  Shadows depend only on the rasters and the sun, which both reference variants share,
  so they are written once (`era5land_store/shadows/`). *(Changed 2026-10-13, see
  below: the `fc` re-run has its own statics, so shadows are per variant.)*
- Cost, from the measured per-iteration rate and each tile's `amaxvalue` and the
  season's sun: **129 GPU-h** for 8 cities × 11 seasons on one L40S (Napoli 31, Torino
  23, Roma 18, Palermo 16, Bologna 14, Pescara 12, Trento 8, Venezia 6), ~32 h on 4
  GPUs (Trento measured: 20 s per city-day); **~0.4 TB** in total from Trento's measured
  0.35 bit/px over 24 h (at most ~0.7 TB at 1 bit/px over daylight hours), instead of
  the ~9 TB estimated above at 1 byte/px.
- Check, since GLIDE-SOL never saved its shadows: at 12 UTC the reference UTCI is
  ~4 °C higher on pixels coded sunlit than on shaded ones (Trento, May 2018), and the
  gap is largest with GLIDE-SOL's sun: moving it to the stamp, to t − 60 min, or 10° in
  azimuth lowers it at every hour tested (Trento 2018-07-15, 06-15 UTC; at 06 UTC 3.63
  °C against 3.26-3.41, and 0.87 with the azimuth reversed).
  *(2026-10-28: the check now leaves water out. Over all pixels sunlit sea, cooler than
  shaded streets, made it negative at Napoli and Venezia (medians −0.60 and −0.27 °C);
  on land and per landuse class it is positive. `scripts/check_shadow_sun.py` repeats
  the shifted-sun comparison on land; results in `docs/research/shadow_sun_check/`.)*

The ~0.0006° difference between our SPA sun and GLIDE-SOL's `sun_position.py` moves a
100 m building's shadow tip by ~0.14 m at 5° sun, under a 3 m pixel.

**2026-10-13:** the `fc` re-run uses 16 tiles in every city and year. Shadows are
computed per reference variant (they depend on its statics), with the tiles read from
the run's own `metfile_{r0}_{r1}_{c0}_{c1}.txt` names, which must partition the domain;
the first delivery keeps its table (its ROMA 2013/2022 directories mix two layouts).

## Amendment (2026-10-15): the window is −3..0 h plus three day-level terms

The provisional −6..+2 h window is replaced by **exactly the forcing GLIDE-SOL uses
for an hour**, read from its source rather than fitted: GLIDE-SOL commit
`48228836` (2026-10-13, working tree clean for these files; SHA-256 `solweig.py`
`26444bd7…`, `utci_process.py` `0e0c9836…`, `sun_position.py` `d8dc9e41…`).

What carries information across hours in a GLIDE-SOL run with the flags of the
reference (research §6):

| mechanism | where | reach |
|---|---|---|
| ground-emission delay filter `TsWaveDelay_2015a` | `solweig.py:451-478` | hourly step: `weight1 = exp(−33.27/24) = 0.25`, so at steady state hour t−k weighs 0.75·0.25^k: 75 % t, 19 % t−1, 4.7 % t−2, 1.2 % t−3, 0.3 % t−4. Reset at night (`firstdaytime = 1`, `solweig.py:2252`): the first sunlit hour has no memory (`Tgmap1 = Tgmap0`, :462-463) and the second weighs t−1 by 25 % (the `else` branch, :474-476, does not update `Tgmap1`); the steady weights hold from the third sunlit hour |
| ground-temperature wave | `solweig.py:2128-2130` | `Tgamp = TgK·altmax + Tstart`, phase `(UTC hour − SNUP)/(TmaxLST − SNUP)`: needs the **day's maximum sun altitude** `altmax` (`sun_position.py:948-968`: 15-min steps from 10:15 UTC while the sun rises) and the **sunrise** `SNUP = 12 − DAYL/2` (`solweig.py:60-80`, solar time, mixed with the UTC hour as written) |
| water temperature | `utci_process.py:1839-1848`, active with `landcover = 1` (research §6 flags) | water pixels emit at the **mean forcing Ta of the whole UTC date**, updated at 00 UTC: hours after t enter the hour t |
| day of year `jday` | `solweig.py:983-989` (seasonal table of the clearness index, hence the Reindl split), `:1362-1363` (Perez day angle, extraterrestrial irradiance) | read every sunlit hour; dates mirrored about the solstice have nearly the same sun, so neither elevation nor `altmax` identifies it *(added after the spec review of 2026-10-15)* |
| night clearness index | `solweig.py:2273` (kept at night), `utci_process.py:1885-1918, 1963` (at the start of a run, computed from the first sunlit hour, i.e. a look-ahead) | both only set sky emissivity when longwave is not external; the reference runs with `--use-ldown-forcing true` (research §6), so neither enters |

Nothing else reads the **forcing** of an hour other than t: in the `fc` and `uhi`
variants the instantaneous fields are already averaged with t−1 h in the forcing file
(research §10), so the window's t entry carries that. The +1/+2 h entries had no
physical role. The water temperature uses the metfile's `Td` column (`COL_TA`, not the
DEM/UHI-corrected `Ta_mat`), which equals the forcing T2M (checked: Napoli `fc`
2018-05-01 00 and 01 UTC, 15.659 and 14.883 °C in both), and the metfiles hold whole
dates (`metfiles_..._YYYY_05_01_0__YYYY_09_30_23`), so the emulator's day mean over
`forcing.nc` is GLIDE-SOL's.

**Spatial memory: past shadows are inputs.** The delay filter's state is per pixel: the
ground emission at t−1 depends on the shadow map of t−1, and weighs 19 % in the
emission at t (4.7 % for t−2; steady-state weights, see the table). Found by the spec review of 2026-10-15; decided the same
day with the user: the spatial input carries the precomputed shadow codes of t, t−1
and t−2 (6 channels, `shadows.LAGGED_CHANNELS`), read from the same day file. An hour
before 00 UTC is in the previous day's file, which may not be in the store (1 May); it
is 22-23 UTC, night over Italy in MJJAS, so it is zero, and the sampler raises if the
forcing's sun is up there rather than assuming it (checked on Trento 2018, base: of 400
samples drawn with `PatchDataset(store_paths("base").root, Split("train", ("TRENTO",),
(2018,)), 400, patch=256, seed=0, require_uhi=False, shadow_root=...shadows)`, 35 fell at
00-01 UTC and none raised; 147 daytime samples had sunlit pixels at t−1). t−3 (1.2 %) is left out. The emulator has 30 input
channels: 23 encoded statics, SVF, 6 shadow bits. Cost: the three hours come from one
read of the day file; single-process sampling on Trento 2018 (base, 256 px, warm
cache, same 1,000 patches, three repeats) goes from 337-353 to 308-313 patch/s,
~11 %, against a GPU that consumes ~38 patch/s. Checkpoints from before the 2026-10-15
amendment (the smoke run `emulator_runs/smoke_20261012`: 108 conditioning entries, 2
shadow channels) no longer load.

Decision: the conditioning vector is the 12 per-hour entries (9 forcing series, sun
elevation, sun azimuth sin/cos) at t−3, t−2, t−1, t, then three day-level terms of
t's UTC date: `t2m_day_mean_c`, `sun_max_elevation_day`, `hours_since_sunrise`
(UTC hour − GLIDE-SOL's `SNUP`, reproducing its mixing of UTC hour and solar-time
sunrise rather than fixing it), `day_of_year_sin`/`_cos` (angle 2π·doy/365.25).
53 entries instead of 108. `src/era5land/forcing.py`
computes them; the tests check `altmax` and `SNUP` against values produced by
GLIDE-SOL's own `Solweig_2015a_metdata_noload` and `daylen` (70.54703° and
4.665869 h for 2018-07-15 at 40.9 N 14.3 E). The frozen frame is refitted, and
`Frame.require_conditioning` refuses a frame fitted on another vector.

The day mean of T2M is information from after t. It is used because GLIDE-SOL uses
it: an emulator should see what the emulated model saw, no more and no less. Whether
a longer statistical window helps anyway (the network might exploit correlations the
physics does not use) is an experiment, not a default: the −6..+2 window is a planned
comparison arm, **not built** — `WINDOW` is a module constant read by the sampler and
the frame fit, so the arm needs a window option through `PatchDataset`,
`fit_era5land_frame.py` and `train_emulator.py`, and its own frame.

**Edges.** On the reference the forcing is a continuous hourly series from
2013-01-01 00 UTC to 2023-12-31 23 UTC (96 408 steps, no gaps, checked on
`era5land_store/base/TRENTO/forcing.nc`), so t−3 at 00 UTC on 1 May is 30 April
21 UTC and every MJJAS hour has its full window and full day. On forecast cycles
(00/06/12/18 UTC, +48 h) two things differ, both deferred to the forecast inference
code and recorded in ADR 0014: (1) at leads 0-2 the hours before the cycle are not in
it; GLIDE-SOL itself starts cold (`firstdaytime = 1` at the start of the loop,
`utci_process.py:1335`, so `Tgmap1 = Tgmap0` at the first sunlit hour), and the
emulator repeats the cycle's first hour in the missing positions, which matches that
cold start; the network never sees repeated hours in training, so the effect on the
first sunlit leads is to be measured; (2) GLIDE-SOL computes the day mean over the
hours of the date inside the run, so the emulator must do the same there.

## Amendment (2026-10-29): the shadows were computed with the wrong vegetation (issue #36)

The precomputed shadow codes were wrong until 2026-10-29. GLIDE-SOL's shadow function
names its vegetation parameters `vegdem, vegdem2` (`solweig.py:1167`), but GLIDE-SOL
passes `vegdsm = tree + Building_DSM` and `vegdsm2 = tree/4 + Building_DSM`, both 0
where there is no tree (`utci_process.py:1244-1247`, call at `:2161-2183`, GLIDE-SOL
`4822883`); only `bush` and `amaxvalue` come from `tree + DEM`. `shadows.py` passed
`tree + DEM`, which codes open ground as vegetation shadow wherever the terrain rises toward
the sun: at Bologna, 12 UTC, sun 69° high, 19 % of pixels came out lit instead of 85 %.
The shifted-sun check exposed it (the reversed azimuth won around midday in four cities);
with the fix the reversed sun loses at every hour in all eight cities and the sunlit-minus-
shaded gap is larger at every hour, mornings included (12 UTC: Roma 1.03 → 4.42 °C) (`docs/research/shadow_sun_check/README.md`
§5). Decision: `TileInputs` hands the function GLIDE-SOL's `vegdsm`/`vegdsm2`; the shadow
store and its checks are recomputed before any training uses them. The emulator's other
inputs are not affected (the trees enter the statics on their own, `frame.static_features`).

## Amendment (2026-11-11): the conditioning on WRF forecast cycles (issue #44)

Decided with the user on 2026-11-11 in the grilling of issue #44 (map #39). It replaces the
two deferred points of "Edges" above. Facts behind it are in the #44 resolution comment,
"Facts found" (https://github.com/meteocima/GLIDE_DL/issues/44): the aligned forecast METs span 49 h (12 UTC d → 12 UTC d+2) on the
WRF grid (Napoli 9 × 11 cells), and their lead 0 is already taken from the previous forecast
cycle (Napoli 2026-08-08, lead 0 SWDOWN 912.6 W/m², the same as the 2026-08-07 cycle's
+24 h). Corrected the same day after the code review (tag `preregistration-2026-11-11c`):
sources, vocabulary, the cold start.

- **Spatial forcing:** the WRF field is interpolated as GLIDE-SOL's `_MetTileGrid` does,
  then averaged over the patch's 128² core. On the ERA5-Land side the forcing is uniform
  over the domain, as in training.
- **Hours estimated:** every hour the forcing covers, leads 0..48, whatever the issue time.
  No spin-up hours are discarded. The horizon is +48 h, WRF-Italy's today. A 72 h WRF is
  another forcing: it needs its own aligned, verified and agreed cycles, and is registered
  as an extension with its own lead band (+49-72 h).
- **History before the issue time:** t−1..t−3 at leads 0-2, and the earlier hours of the
  first UTC date, come from the most recent previous forecast cycle available at the issue
  time. This replaces "repeat the cycle's first hour". Reason: it keeps the inputs inside
  the training distribution, and the spread verdict needs no reference. Consequence,
  declared in ADR 0014 (amendment of the same day): the reference still starts cold
  (`firstdaytime = 1`, `utci_process.py:1335`), so at the first leads the emulator is given
  a history that the reference did not have.
- **Day mean of T2M:** on the first UTC date it is the full-day mean, completed from the
  previous forecast cycle. On the last, incomplete date it is the mean of the last 24
  forecast hours (leads 25..48), one value for all of that date's hours. The same rule
  holds for 00 and 12 UTC issue times and for a future 72 h horizon. GLIDE-SOL uses the
  partial-date mean instead (water temperature, ADR 0014, amendment of the same day).
- **Previous forecast cycle missing in operation:** fall back to the rule of "Edges"
  (repeat the first hour, partial-date mean), and flag the estimates as degraded.
