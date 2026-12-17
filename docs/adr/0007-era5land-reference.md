# The emulator is retrained on the ERA5-Land GLIDE-SOL reference, and it becomes the paper's model

The training reference moves from the VHR-REA_IT runs (2.2 km forcing, 2×2 cells
per city, EPSG:4326 after reprojection) to the GLIDE-SOL re-run forced by
ERA5-Land at one grid point per city (`<reference archive>/`,
8 cities × MJJAS 2013-2023, native UTM 3 m). The emulator built on it is the model
of the paper: the CEE manuscript, written around `v3_utci_dist_studentt` on the old
reference, is rewritten rather than published alongside it. The old reference
had no epistemic component and forcing-cell seams, and the re-run was requested
(retrain plan §7) precisely to replace it.

## Status of the reference

The re-run as delivered on 2026-10-12 is **not** the final training target. Its
preparation step found no `UHI_CYCLE` in the ERA5-Land source and wrote zeros, so
`--use-uhi-cycle true` had no effect on any of the 88 city-years — while the
forecast runs carry a non-zero UHI term (0-4.74 K on Napoli). Training on it would
teach the emulator a GLIDE-SOL configuration that the forecast side does not run,
and the reanalysis-vs-WRF cell of the measurement matrix would confound a physics
change with a forcing change. The run's author is re-running all 8 cities with a
valid UHI source; there is no deadline pressure.

Work proceeds on the current re-run in the meantime (research, store design,
ingestion, development training), assuming the re-run keeps the layout. Only
target ingestion is repeated when it lands, and the final training is on the
re-run.

We assume the historical and forecast runs use the same GLIDE-SOL code. No log
records the commit for either, and the forecast copy is not readable from this
account; this assumption is the user's, recorded here so it is not mistaken for a
verified fact.

## Consequences

The forcing is spatially uniform inside every reanalysis domain, so there are no
seams and the border mask question disappears; all within-city structure comes
from morphology and GLIDE-SOL's parametrisations. This shapes the architecture
(ADR 0011). Downwelling radiation now matches the forecast side without
conversion. Superseded where they conflict: ADR 0004's list of held-out cities
(see ADR 0012).

## Amendment (2026-10-13): the training reference is the `fc` re-run

The UHI re-run of 2026-10-12 is superseded before finishing. The reference's author
relaunched the historical chain from scratch with the forecast chain's code (GLIDE-SOL-
private `07117d2164` + patch `9273cb5b6184`) and statics: `{CITY}_for_solweig_fc/` and
`runs_fc/`, 16 tiles everywhere, UHI cycle on, instantaneous fields averaged with t−1 h,
expected around 2026-10-21. Final ingestion, shadows, frame and training use variant
`fc` (`src/era5land/layout.py`, now the default). Statics differ from the first
delivery's (Napoli DEM on 70% of pixels, up to 79 m), so what was built on the first
delivery is development material. Facts: `docs/research/era5land_reference.md` §10.
