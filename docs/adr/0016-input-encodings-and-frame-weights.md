# Static encodings and frame weights of the emulator

*Proposed 2026-10-12, accepted by the user 2026-10-13. The v1 frame file was fitted on
the first delivery; the training frame is refitted on the `fc` re-run (ADR 0007
amendment) with these same rules.*

ADR 0013 fixed the emulator's inputs as GLIDE-SOL's; ADR 0005 fixed that one frozen
frame standardizes them. Neither says how each raster becomes a channel, nor how the
cities are pooled. This changes encodings only: every input of ADR 0013 still enters,
and each channel is a lossless function of GLIDE-SOL's rasters. `src/era5land/frame.py`
decides:

- **Building height, not the building DSM.** `Building_DSM` is absolute: it carries
  the terrain (181-1,245 m at Trento). Z-scored across cities, its spread would be the
  terrain's, and the few metres separating a street from a roof would sit in the third
  decimal. The channel is `Building_DSM − DEM`; nothing is lost, because DEM is its own
  channel. Measured: DSM ≥ DEM at every pixel of all 8 cities (no NaN, no negative
  DSM), so the height is never negative; a stack where it would be raises.
- **Wall aspect as (sin, cos), zero where there is no wall.** It is an angle (0° and
  359° are neighbours), and its raster uses 0 for "no wall". Same reason as the wind
  direction in the previous frame (issue #10).
- **Unscaled:** landuse one-hot, every sine/cosine; the shadow code is binary and is
  not a frame input. **Z-scored:** everything else, including each directional wind
  coefficient separately.
- **Cities pooled with the sampler's weights** — valid pixels × hours, the frequency
  with which `PatchDataset` draws them (Napoli ≈ 7.6× Trento) — so the statistics
  describe what the network is trained on. The fit counts valid pixels as Buildings ≤ 0
  (the roof mask ingestion validates) and hours over the reference days present; none
  is missing in the training years, recorded per city in the frame's provenance. ADR 0005's predecessor pooled cities
  equally because its sampler did. Within a city every pixel counts (roofs included:
  statics are read everywhere) and every hour of the season (night included).
- **One statistic per conditioning series**, shared by every lag of the window, so a
  lag carries no offset of its own; refitted if the window changes (ADR 0011 keeps it
  provisional).
- Fitted on the UHI re-run's forcing (the final training forcing, ADR 0007), training
  cities and years only (ADR 0012).

**The Sky View Factor passes through unscaled.** ADR 0013 lists it among the inputs
derived from the rasters. GLIDE-SOL saves it, unlike the shadows: `SVF_static.tif` per
city-year, the total of buildings and vegetation (`svf_bldg − (1 − svf_veg)(1 − 0.03)`),
finite on roofs, in [0, 1] (measured on all 88 city-years, all on the city grid). Ingestion copies it exactly, one file per city-year because
it follows the tiling (ROMA 2013 and 2022 differ), and the sample carries it as `svf`.
Bounded in [0, 1] like the shadow code, it needs no statistics. GLIDE-SOL's UHI term
uses the building-only SVF, which is not saved; the network has the total SVF and the
tree heights.

## Consequences

The frame is part of the checkpoint (ADR 0005): after the first training run, a change
here means retraining. A scaled channel with zero spread raises instead of producing
NaNs. Statics fitted on a 1-in-4 pixel subsample (`--spatial-stride 4`).
