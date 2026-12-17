# Each city stays on its native UTM grid; nothing is reprojected

The reference is delivered at 3 m in the UTM zone of each city — EPSG:32632 for
Bologna, Torino and Trento, EPSG:32633 for the other five. Every store keeps the
city's native grid and records its CRS as metadata. The previous pipeline
reprojected to EPSG:4326, and unifying all cities on one CRS was considered.

Reprojection resamples the **target**, and with fixed thresholds at 38 and 46 °C a
resampling that smooths peaks moves exceedance probabilities directly — an error
the emulator would then learn. A convolutional network needs only a constant pixel
size and a north-up grid, which every UTM grid provides. The one physical effect
of the zone is meridian convergence (at most ~1.5°, Bologna). GLIDE-SOL does **not**
correct for it — it applies the geographic solar azimuth directly as a grid
direction (`docs/research/era5land_reference.md` §5.1) — so the emulator does the
same: it emulates the reference, not the physics the reference approximates. The forecast domains of the six
cities on both sides are pixel-identical to the reanalysis grids, which only
native grids preserve.
