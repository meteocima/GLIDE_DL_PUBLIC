# The emulator's inputs are GLIDE-SOL's inputs, standardized in one frozen frame

Every raster and forcing variable GLIDE-SOL consumes is an input, and nothing it
does not consume is. The alternative — choosing inputs by predictive value — invites
inputs GLIDE-SOL never saw, which cannot help emulate it and may carry city identity.

The list, from `docs/research/era5land_reference.md` §6:

- **Rasters:** `Building_DSM`, `DEM`, `Trees`, `Landuse`, `Walls`, wall `Aspect`, the
  12 directional `WindCoeff`, `HGT_minus_DEM` (forcing height minus terrain; drives a
  dry-adiabatic temperature correction of ~+6 K in Trento, ~+2 K in Palermo). Derived
  from them: the shadow map (ADR 0011) and the Sky View Factor.
- **Forcing:** T2M, RH, **PSFC** (read by the clearness index, the direct/diffuse
  split and the moist branch of the temperature correction — so it stays, contrary to
  the old input recipe that dropped it), SWDOWN, LWDOWN, the **roughness-corrected**
  wind (speed and direction; it is what GLIDE-SOL reads, on both reanalysis and
  forecast sides), UHI_CYCLE once the re-run carries it, and the solar geometry.
- **Not inputs:** SKT, the uncorrected wind, `LCZ`, `Buildings`, `Vegetation`, `Water`.

When the emulator runs on forecast, the rasters come from the forecast side's own
static set, even though it differs from the historical one for the same city
(Building_DSM by up to 81 m at Palermo): the emulator must see what the GLIDE-SOL run
it emulates saw.

The frozen frame of ADR 0005 extends to the meteorological vector of ADR 0011:
statistics fitted once on the training cities and shipped with the checkpoint, none
per city.

**2026-10-13:** forecast and historical chains now share the same statics (the forecast
preprocessor's), so "forecast runs use forecast statics" no longer implies a different
static set between training and application.
