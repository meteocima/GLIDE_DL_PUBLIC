# Notices

## Code

GLIDE-DL is distributed under the GNU General Public License, version 3 or later (`LICENSE`).

- `src/era5land/physics/` is GLIDE-DL's own implementation of steps of **GLIDE-SOL**
  (Copyright (C) 2025-2026 Andrea Zonato and GLIDE-SOL contributors; GPL-3.0-or-later;
  Zonato et al. 2026, Geosci. Model Dev. 19, 7389-7413, doi:10.5194/gmd-19-7389-2026) and of its
  forecast chain FORECAST_UTCI (Copyright (C) 2025-2026 Andrea Zonato), written to give the
  same numbers bit for bit as GLIDE-SOL at commit `48228836e7b914cc97fa39008abab6ddc283a0fc`. Its
  solar, shadow, sky-view and wall code derives from **SOLWEIG-GPU** (Copyright (C) 2022-2025
  Harsh Kamath and Naveen Sudharsan; GPL-3.0-or-later; https://github.com/nvnsudharsan/SOLWEIG-GPU),
  which extends **SOLWEIG** as distributed with **UMEP**: cite their publications too.
- `preprocessor/` is GLIDE-SOL's statics preprocessor at that commit, distributed with its
  author's agreement, with its own `LICENSE` and `NOTICE.md`; its only change is stated at its top.
  It was published under the same licence in GLIDE-SOL 0.1.1 (doi:10.5281/zenodo.18671812). Some of
  its parameters and choices (tree, water and building-height defaults, building-height source
  order, land-use stacking) follow **URBANSCAPE**, an unpublished tool by M. Demuzere,
  A. Zonato and J. Blancke (B-Kode VOF); no URBANSCAPE file or data is distributed here.

## Data used to train the weights, and to run the preprocessor

- **ERA5-Land**: Muñoz Sabater, J. (2019), ERA5-Land hourly data from 1950 to present, Copernicus
  Climate Change Service (C3S) Climate Data Store, doi:10.24381/cds.e2161bac, CC BY 4.0.
  Generated using Copernicus Climate Change Service information 2026. Neither the European
  Commission nor ECMWF is responsible for any use that may be made of the Copernicus information
  or data it contains.
- **OpenStreetMap**: the preprocessor's land-cover, water and building layers derive in part from
  OpenStreetMap data, © OpenStreetMap contributors, available under the Open Database License
  (ODbL 1.0); the weights were trained on rasters derived from them. Predictions made with the
  model are not themselves covered by the ODbL (OSMF Attribution Guidelines, "Machine learning
  models").
- Other layers the preprocessor reads, each under its provider's terms: TINITALY DEM (INGV,
  CC BY 4.0, doi:10.13127/tinitaly/1.1), ESA WorldCover 2020 (CC BY 4.0), Meta/WRI canopy height
  (CC BY 4.0), WUDAPT Local Climate Zones, Global Building Atlas (polygons ODbL; heights and LoD1
  CC BY-NC 4.0), Microsoft building footprints, Overture Maps buildings (ODbL), GHS-OBAT (JRC,
  CC BY 4.0).
- **Natural Earth** (the paper's map): public domain.
