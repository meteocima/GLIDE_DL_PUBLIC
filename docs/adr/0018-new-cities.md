# The emulator runs on any Italian city the GLIDE-SOL preprocessor covers

*Decided with the user 2026-10-26 (grilling after the `fc` and forecast re-runs). Amends
ADR 0013 and 0016 on one channel. ADR 0017's third axis was registered on 2026-10-27,
when the cycles had arrived and passed the checks (ADR 0017, amendment of that date;
report `docs/research/forecast_cycles/check_20261027.json`).*

The emulator is meant to run on cities it was never trained on, starting with the 31
cities of the operational forecast (`<forecast archive>/data/`), of which 23 are
neither training nor held-out cities. Nothing in the design is per city: one frozen frame
(ADR 0005) standardizes every input, the target is in °C (ADR 0001), and the network is
never told which city it is looking at (`src/era5land/frame.py:3-5`, no city input in
`src/era5land/emulator.py`). This ADR records the scope that makes that claim checkable
and the one input that contradicted it.

**Scope: Italian cities in the WRF-Italy domain, MJJAS, with statics from the GLIDE-SOL
preprocessor.** Not any city in the world: the training covers Italian Mediterranean
summers and the statics of one preprocessor. Measured 2026-10-26 on the 31 forecast
cities: terrain (DEM p95 up to 461 m, max 839 m at Genova) and forcing height (5-279 m)
lie inside the training cities' range (DEM up to 1,244 m at Trento, forcing height −26 to
864 m). The operational forecast statics are the files the emulator is trained on: md5
identical for DEM, Building_DSM, Trees, Landuse, WindCoeff_dir240 and Walls at Napoli,
Roma and Torino against `{CITY}_for_solweig_fc/`.

**The absolute terrain height is dropped as a channel.** `dem` entered z-scored (frame
v1: mean 70 m, std 116 m). In GLIDE-SOL the absolute height acts only through other
inputs the emulator already receives: the temperature correction through
`hgt_minus_dem`, terrain shading through the shadow channels, the sky through the SVF;
the sun is placed at 3 m regardless (`era5land_reference.md` §5.1). Within the training
cities, only Trento lies above ~450 m (Palermo p95 416 m), so the channel identifies a
city more than it describes a pixel, and a hilly new city (Genova, Catania, Terni, up to
~840 m) would look like Trento. `DEM.tif` is still read, to form the building height
(ADR 0016); it is just not emitted. `hgt_minus_dem` stays; on a forecast cycle it is the
MET's interpolated HGT minus the DEM, as GLIDE-SOL uses it, not the cycle's tif
(`forecast_height.forecast_statics`, ADR 0014 amendment of 2026-10-29, issue #38).

**Inputs of a new city come from the GLIDE-SOL chain.** For now every new city is assumed
to have what the reference provides: the preprocessor's statics, `Walls`/`Aspect`, the
SVF and the tiling of a GLIDE-SOL run (the shadows are computed on it, ADR 0011
amendment). A city missing any of them (Forlì today: 22 rasters, no Walls/Aspect, no
run) is out of scope until that case is designed; when it is, the computed inputs must
equal GLIDE-SOL's on a city that has both.

**Native UTM in whatever zone.** ADR 0010 holds unchanged: Lecce is in EPSG 32634, a zone
no training city uses, and its meridian convergence (about −1.8°) is the size of
Bologna's (+1.6°), which is in training.

**Verification on new cities** is a third axis of ADR 0017, "new city with WRF
forcing": GLIDE-SOL forecast cycles run with the aligned chain of 2026-10-15 on cities
that are neither training nor held-out. Andrea Zonato re-ran the forecast cities on
2026-10-26 (the 8 reference cities plus Milano, Firenze, Bari and Catania); on 2026-10-27
all 60 agreed cycles passed the checks, and ADR 0017 was amended with the lists. The axis takes cities by a
rule fixed before any result, not by choice: **every new city with at least 5 aligned
forecast cycles that pass the checks of `era5land_reference.md` §11** (chain commit,
previous cycle stitched, no fixed split, metfiles matching their own MET). ADR 0017 was
amended with the resulting lists on 2026-10-27, before any training.

The checks, as built in `src/era5land/forecast_cycles.py` (`check_cycle`): solver at the
training chain's commit `4822883`, compared on the full hash, clean or with a patch read
and judged physics-neutral (only `f8569a3a4f18`, which makes the solver read the forcing
file it was given); MET built by FORECAST_UTCI `7cb812a`, averaged with t−1 h, without a
fixed direct/diffuse split, and stitched to the cycle of the day before; metfiles present
and cut where the training chain cuts the domain (GLIDE-SOL's own rule,
`shadows.training_chain_split`, `docs/research/glide_sol_tiling.md`: 16 tiles, 4 × 4 or 8
× 2 at Trento), so the tile seams are the target's, each metfile matching its own MET's
hours and one of its cells; UTCI bands covering exactly the cycle's 49 hours.
`qualifying_cities` returns two lists: the reference cities (training and held-out, any
spelling) for the forcing axis, every other city for the new-city axis.

**The forecast cycles, fixed 2026-10-26 and sent to Andrea Zonato**, who re-runs every
forecast city from scratch on them with the aligned chain: the same five 12 UTC cycles for
every city (the 8 reference cities and every new one), so differences between cities are
not differences between days. Drawn by a rule blind to the weather: of the 22 cycles
archived in `<forecast archive>/data/`, the 19 whose previous-day cycle is also
archived (needed for the stitch); of all sets of five at least 3 days apart (709; 48 h
windows then share no date, so days stay independent for the day-block bootstrap), one
drawn with `random.Random(20261026).choice` over the sets in `itertools.combinations`
order: **2026-08-04, 08-08, 08-11, 08-28, 09-01**. These replace the six cycles of
2026-10-15 (three of which overlapped). Five is exactly ADR 0017's minimum: a city with a
failed cycle leaves the forcing and new-city axes unless it is re-run.

## Considered options

- *Keep `dem`, rely on the epistemic spread to flag hilly cities.* Rejected: the spread
  is what we are testing, not a guard to lean on, and the channel adds no physics the
  other inputs lack.
- *A relative terrain channel (DEM minus a local mean).* Not needed: the terrain's
  effects reach the emulator through shadows, SVF and `hgt_minus_dem`.

## Consequences

The frame v1 carried `dem`; it is removed, and frame v2
(`configs/norm_stats/era5land_frame_v2.yaml`, fitted on the `fc` statics and forcing) is the
training frame. The change is in `src/era5land/frame.py` (`static_features` and
`FrameEncoder`); every checkpoint after it has 22 static channels, not 23. Done
2026-10-26: a frame whose static channels are not the ones the encoder emits (the v1 file,
and any checkpoint built on it) is refused at load with "refit the frame"
(`Frame.__post_init__`; tests in `tests/unit/test_era5land_frame.py`). The training store
stays on local `/scratch` (ADR 0015's read cost was measured there; ~1.9 TB of targets +
~0.4 TB of shadows, rebuildable from the reference); checkpoints, frames and evaluations go
to the NAS.

## Amendment of 2026-12-16: new cities without a GLIDE-SOL run (issue #24)

*Amended in turn by ADR 0020 (2026-12-16, issue #63): for the release, inference and forcing
on a city without a run are in scope, and bit-identity is recorded, not enforced.*

*Decided with the user 2026-12-16 (grilling).* The deferred case above is designed. A new
city that has the preprocessor's statics but no GLIDE-SOL run gets the inputs a run would
have made — walls, wall aspect, the Sky View Factor, the tiling and the shadow codes — as
**computed inputs** (`CONTEXT.md`):

- **GLIDE-SOL's own code, read from git at `TRAINING_CHAIN_COMMIT`**, never copied: walls and
  aspect as `runtime._precompute_walls_aspect` makes them (whole domain, `walls_aspect.py`),
  the Sky View Factor as `utci_process.compute_utci` makes it (`shadow.svf_calculator` on each
  tile with its 10-px halo, core kept), the tiling by `shadows.training_chain_split` (16
  tiles), the shadows as for the reference (ADR 0011). The constants they read (`walllimit`,
  `SOLWEIG_*` defaults of `config.py`) are read at the same commit.
- **Equal means bit-identical**, float32 for float32, on the GPU model the reference runs
  used (L40S): `svf_calculator` runs its 3-D matrices in bf16 on CUDA, so another GPU model
  can round differently. Checked on the 8 `fc` cities and the 4 new forecast cities (walls,
  aspect) and on every tile of Trento, Napoli and one Bari cycle (Sky View Factor). On another
  GPU model the check is redone and any tolerance declared before use.
- **The rule is enforced in code**: preparing a city requires the verification record, and
  refuses it unless it holds every check of the coverage above, all bit-identical, and its
  fingerprint equals the current one: commit, SHA-256 of every GLIDE-SOL function run and of
  the two whose steps we reproduce, SHA-256 of our own reproduction (so editing it voids the
  record), the constants, GPU model, torch and CUDA versions. The shadow codes are not in the
  record: GLIDE-SOL's shadow function, its inputs and the tiling were checked bit for bit in
  issues #36 and #53, and walls and aspect, their one new input here, are.
- **Store**: the forecast variant's layout (`wrf_italy/{CITY}/statics.tif`), so nothing that
  reads it changes. Walls and aspect are written to `wrf_italy/{CITY}/computed/` with
  `computed_inputs.json` (provenance) and enter `statics.tif` and the shadows through an
  overlay (`computed_dir`) over the archive's rasters, which stay read only. The Sky View
  Factor is written once per city (`wrf_italy/{CITY}/SVF.tif`: it depends on the statics
  and the tiling only); no reader takes it yet, since inference on such a city is out of
  scope. Shadows go where a cycle's would (`shadows/{CITY}/{YYYYMMDDHH}/`), with
  `tile_source: "rule"` and no check against a target.
- **The height band is left empty** (NaN, `hgt_from_met`): on the forecast side it comes from
  a cycle's MET, and no cycle of such a city is ingested.
- **First city: Forlì** (`FORLI`; archive `UTCI/data/Forl_for_solweig/`, 22 rasters, no Walls,
  Aspect or HGT_minus_DEM), shadows for the dates of its one operational MET (2026-08-17..19,
  cycle 2026-08-17 12 UTC). Genova lacks the same files but its statics come from another
  preprocessor commit (`41d5793`, `PROVENANCE.txt`): a provenance question, not this one.
- **Out of scope**: the MET and forcing of a city without a WRF/GLIDE-SOL run (Forlì's MET is
  from the operational chain and `check_cycle` cannot check it), inference and scores on such a
  city (no target), the reanalysis-side height band, GLIDE-SOL's `ComputeMask`, and the
  provenance of preprocessor statics built at another commit.

**Outcome (2026-12-16):** 27 checks, 27 bit-identical — walls and aspect in all 12 cities,
the Sky View Factor on all 16 tiles of Trento, Napoli and Bari (GLIDE-SOL `4822883`, L40S,
torch 2.10.0+cu128). Forlì prepared in 1 min 40 s; its Sky View Factor, wall share and noon
sunlit share lie inside the reference cities' range. Results, commands and sources:
`docs/research/issue24_computed_inputs/`.
