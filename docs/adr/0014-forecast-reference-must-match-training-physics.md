# The forecast reference is re-run with the training physics before it supports a claim

The forecast-side GLIDE-SOL runs differ from the reanalysis ones in physics, not only
in forcing (`docs/research/era5land_reference.md` §7): the sun is placed 30 min before
the stamp while WRF radiation is instantaneous (up to 5.7° elevation and 22° azimuth at
Napoli; the reanalysis is self-consistent because ERA5-Land radiation is an hour-ending
mean); the diffuse fraction is a fixed 20% instead of the Reindl split; SOLWEIG's air
temperature is the corrected field in multi-cell mode and the raw forcing in
single-cell mode; the instantaneous fields are at t on the forecast side but averaged
over (t−1 h, t] in the UHI re-run; the UHI cycle is computed on the 48 h run window
instead of the full series; the wind-coefficient sector comes from the nearest
cell's scalar direction; the static rasters differ (Building_DSM by up to 81 m at
Palermo, measured on the central 1024² window). Against those runs the "forcing effect"
cell of the measurement design would mix WRF with configuration differences the
emulator was never meant to reproduce.

Decision: the existing cycles (250 cycle directories under
`<forecast archive>/runs/`, 30 cities, 22 issue days, counted 2026-10-12) are
used for development, with the differences declared; the paper's forecast numbers come
only from cycles re-run by the reference's author with a chain aligned to the training
physics on every point above. The static set is whichever the author confirms correct;
the emulator then uses the statics of the run it emulates (ADR 0013). The raw WRF d03
files for all 22 issue days are still on the NAS
(`<forecast archive>/data/rg_wrfita_d03-*.nc`), so no data is missing: the
re-run needs the chain changes and GPU time. The forecast GLIDE-SOL copy is not
readable from this account, so the changes are the author's to make.

## Also decided here, about the training target

- **There is no season spin-up to exclude** (measured 2026-10-12; first decided as
  "measure and exclude"). Each season starts from a zero ground-temperature state on
  May 1 00 UTC, but that state is never read: at night `Lup` is computed directly from
  Ta with no delay filter, every night resets `timeadd = 0, firstdaytime = 1`
  (`solweig.py:2213-2252`), and the first daytime step sets the filter state to the
  current value (`solweig.py:462-463`). The delay filter itself has a one-hour weight
  of exp(−33.27/24) = 0.25. In the data, night-time TMRT − Ta on May 1 differs from May 2
  by no more than May 3 does (Napoli 2015/2018, Trento 2018, Palermo 2021). The only
  cross-hour state, the water temperature, is a daily mean of T2M. No day is dropped.
- **Tile seams are kept.** GLIDE-SOL computes each domain in tiles with a 30 m halo, and
  the target shows discontinuities at the tile boundaries (Roma 2013/2022, run on 16
  tiles instead of 4, differ from other years' SVF on 1.6% of pixels, up to 0.13, all
  within 220 px of a 16-tile boundary). Truncated shadow/SVF context is the likely
  cause, not yet confirmed by the author. The
  emulator reproduces the reference as it is, seams included, and the paper declares
  them; the re-run is asked to use the same tiling for every year.

## Amendment (2026-10-13)

The two chains now share the solver and the statics (ADR 0007 amendment), which removes
the statics difference and the single/multi Ta difference (both run multi). Six forecast
cycles (2026-08-06, 08-17, 08-30, 09-03, 09-04, 09-06) × 8 cities were re-run with the new
solver, but without correcting the half-hour sun/radiation mismatch, the fixed 0.2
diffuse split or the 49 h UHI window — the three correctable differences. Those cycles
therefore measure the forcing effect *with* the residual physics differences; the paper's
forecast numbers still need a re-run with those three corrected, or must declare them.

## Amendment (2026-10-15): two more forecast-side differences from the conditioning window

Found while fixing the conditioning vector (ADR 0011 amendment of the same date):

- **Water temperature on a partial day.** GLIDE-SOL sets water pixels to the mean
  forcing Ta of the UTC date over the hours the run holds (`utci_process.py:1839-1848`,
  mask `jday == day` over the run's Ta). In a reanalysis season every date is
  complete; in a forecast cycle the first and last dates are partial (a 12 UTC cycle's
  first date averages 12-23 UTC only, warmer than the full-day mean the emulator was
  trained on). [Superseded on forecast cycles by the amendment of 2026-11-11 below.] The emulator computes the day mean as GLIDE-SOL does on each side, so it
  emulates the reference; the train/apply difference in the physics remains and is
  declared, like the 49 h UHI window. It disappears if the forecast chain completed the
  first date from the previous cycle: a question for the reference's author.
- **No history before the cycle.** GLIDE-SOL's forecast run starts with no ground
  memory (`firstdaytime = 1`, `utci_process.py:1335`). The emulator's t−1..t−3 entries
  at leads 0-2 repeat the first lead (ADR 0011 amendment). Only the first sunlit leads
  of a cycle are affected; the memory weighs 19 % at t−1 and 5 % at t−2.

## Amendment (2026-10-26): the forecast re-run of 2026-10-15 corrects the three points

Checked after both chains finished (`docs/research/era5land_reference.md` §11). The
forecast cycles re-run on 2026-10-15 (FORECAST_UTCI `7cb812a`, GLIDE-SOL
`4822883`, the historical `fc` chain's code) fix all three correctable differences: every
WRF field is averaged with t−1 h (SW centroid +0.50 h after solar noon, as ERA5-Land), no
fixed diffuse split (Reindl on both sides), and the previous cycle is stitched in front
(first-night UHI exact, second-night residual ~0.1 K, max 0.55 K). The 12 UTC start step
now carries radiation. Statics are byte-identical copies of the historical `fc` ones. With
the two forcing-independent differences already declared (water temperature on partial
dates, +1…+2 K on the first date; cold start of the ground memory), these cycles meet the
condition above for the paper's forecast numbers.

Except six of them: Napoli 08-07, 08-11, 08-28, 09-03, 09-04 and Roma 08-07 were solved
with another cycle's metfiles (Napoli: the 09-05 cycle; Roma: the 08-11 cycle), measured
by matching each metfile to the METs. They are excluded until re-run. That leaves 42
aligned cycles: 6 per city except Roma (5) and Napoli (1), so under ADR 0017's
five-cycle rule Napoli's forcing axis is described, not tested, until its cycles are
re-run.

## Amendment (2026-10-29): the alignment checked item by item (issue #37)

Each difference listed above, against both finished re-runs (historical `fc`, forecast
cycles of 2026-10-15 and 2026-10-26):

| difference | status | evidence |
|---|---|---|
| statics | **identical** except one: 24 of 25 tifs byte-identical by md5 in all 8 cities. `HGT_minus_DEM.tif` differs (median \|Δ\| per city 8 m Roma … 294 m Trento): the forecast runner never copies it (`run_forecast_rerun.py:50`, `FORCING_TIED_STATICS`) and the solver builds it from the nearest met cell's HGT at each tile centre (`runtime.py:560-605`) | `docs/research/forecast_cycles/statics_md5_20261029/` (md5sum of `{CITY}_for_solweig_fc/*.tif` and `data/{City}_for_solweig/*.tif`); Δ measured with rasterio, same grids |
| SOLWEIG air temperature | **same**: same solver (`4822883`), same flags `--met-forcing-grid multi --use-windcoeff true --use-uhi-cycle true --use-dem-t-correction true --use-ldown-forcing true`. In `multi` mode the DEM correction uses the met grid's interpolated HGT − DEM, with the tif only as fallback (`utci_process.py:2037-2043, 2064-2068`): on the historical side the two coincide (one ERA5-Land cell, research §11), on the forecast side they do not | `<reference archive>/logs/master_fc_forward_20261013.log` (historical command); `<forecast archive>/run_forecast_rerun.py:138-155` (forecast `solver_command`) |
| sun/radiation timing | **aligned**: SW centroid +0.50 h after solar noon, as ERA5-Land | research §11; verifier, 60/60 agreed cycles |
| direct/diffuse split | **aligned**: Reindl on both | research §11; verifier |
| UHI cycle window | **aligned** up to the second-night residual (median max 0.06-0.12 K, max 0.55 K) | research §11 |
| instantaneous fields | **aligned**: mean of t−1 h and t on both | research §11; verifier |
| water temperature on partial dates | **remains**, declared: GLIDE-SOL still averages Ta over the run's hours of each UTC date (`_update_twater`, `utci_process.py:1839-1848` at `4822883`), and the solver's metfiles start at the issue hour (49 rows; Bologna 2026-08-04 12 UTC cycle, every tile), so the stitched previous cycle does not reach it; question 15 to the author still open | read by Claude 2026-10-29 |
| cold start | **remains**, declared: `firstdaytime = 1` at the start of each run (`utci_process.py:1335`), metfiles from the issue hour; question 16 still open | read by Claude 2026-10-29 |

So the forecast-vs-reanalysis comparison measures the forcing, plus these two
forecast-intrinsic edges. **Consequence for the emulator (open):** ADR 0013 takes
`HGT_minus_DEM` as a static channel and ADR 0018 says forecast runs use forecast statics.
On the forecast side the tif is not the field the solver used, so at forecast inference
the channel must be the MET's interpolated HGT minus the DEM, as GLIDE-SOL computes it;
question 18g to the author (`<research notes>`, update of 2026-10-29).

**Built (2026-10-29, issue #38):** `src/era5land/forecast_height.forecast_statics(statics_tif,
met_nc)` returns the `load_statics` stack with `hgt_minus_dem` replaced by the MET's HGT,
interpolated as `_MetTileGrid` does (pixel centres to lon/lat by pyproj, bilinear, weights
clipped at the outermost cells), minus the DEM clamped at 0. It refuses a MET whose HGT
changes over the cycle, one without a time axis or not finite, and a single-cell MET (where
GLIDE-SOL drops the MET's HGT, `utci_process.py:65, 226-230`, and the shape check at `:2037`, `:2065` then
takes the tif); axes are taken by name, as GLIDE-SOL
transposes a (lon, lat) field (`:187-188`). The DEM is clamped at 0 as the solver clamps it
(`:612`). Statics for it are built with `build_statics(..., hgt_from_met=True)`, which does
not read the tif (its band NaN; `load_statics` refuses such a file unless told so, as
`forecast_statics` does): the forecast tifs of Bari, Palermo and Pescara carry nodata −9999 on
1,225,312, 1,039,378 and 3,610,228 pixels, the other nine forecast cities on none (count of
`== -9999` in `UTCI_FORECAST_GLIDESOL_PRIVATE/data/{City}_for_solweig/HGT_minus_DEM.tif`,
`rasterio` band 1 unmasked, 2026-10-29). Checked against GLIDE-SOL's own class, compiled from
its source, on all 16 padded tiles of Trento's 2026-08-04 12 UTC cycle: equal within 0.001 m
(`uv run pytest tests/integration/test_forecast_height.py -m integration`). Not wired yet:
forecast inference does not exist.

## Amendment (2026-11-11): two declared differences on forecast cycles (issue #44)

Decided with the user on 2026-11-11 (issue #44, map #39); corrected the same day after the
code review (tag `preregistration-2026-11-11c`). On forecast cycles the emulator's inputs
now follow ADR 0011's amendment of the same day, which supersedes "the emulator computes
the day mean as GLIDE-SOL does on each side" (2026-10-15 above). Two differences from the
reference follow. Both are declared, and neither changes the rule.

- **Water temperature.** The emulator's day-mean T2M is the full-day mean on the first UTC
  date, completed from the previous forecast cycle, and the mean of the last 24 forecast
  hours (leads 25..48) on the last date. GLIDE-SOL averages Ta over the cycle's own hours
  of each date (`_update_twater`, `utci_process.py:1839-1848` at `4822883`;
  `solweig.py:2240`). The size of the gap was measured on ERA5-Land T2M, MJJAS 2018, in
  four cities, not on the cycles (`docs/research/era5land_reference.md:610-614`): the
  12-23 UTC mean minus the daily mean is +1.1…+2.0 K (p90 up to +2.9 K) on a first date,
  and the 00-12 UTC mean minus the daily mean is −0.8…−1.6 K on a last date. It touches
  only water pixels and their neighbours, so errors on water pixels are reported apart,
  at every lead (secondary, no verdict).
- **Cold start.** The reference starts its ground memory cold at the issue time
  (`firstdaytime = 1`, `utci_process.py:1335`; table of the amendment of 2026-10-29). The
  emulator is given the hours before the issue time from the previous forecast cycle. At the
  first sunlit leads the two may differ for that reason alone, which the lead strata of ADR
  0017 (0-24 h) make visible.

## Amendment (2026-12-01): the cold start is confined to the first sunlit hours of a cycle

The amendment of 2026-11-11 declared a "cold start": the reference starts its ground memory cold
at the issue time. Andrea Zonato's answer of 2026-11-26, checked on the solver at the targets'
commit `48228836`, narrows it.

- **The memory never spans a night, in either chain.** The delay filter's state
  (`firstdaytime`, `timeadd`) is carried from hour to hour by the caller
  (`utci_process.py:2121-2135`). It is reset to 1 and 0 at every night-time step
  (`solweig.py`, night branch, `firstdaytime = 1`), not only at the start of a run (`:1334-1335`).
- **So the two chains differ only in the first sunlit hours of a cycle.** The cycle starts at
  12 UTC in daylight, with no memory: no memory at lead 0, and t−1 weighing 25 % at lead 1 (ADR
  0011, delay-filter row). The reference has its memory from that morning. From the first night
  on, both start each day the same way.
- **Size:** Zonato judges the difference negligible: at most 25 % of an hour's weight on one
  outgoing longwave term. It was not measured here.

The declaration stands, narrowed to leads 0-1 of the first date. The lead strata of ADR 0017
(0-24 h) still contain it.
