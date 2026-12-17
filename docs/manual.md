# GLIDE-DL v1.0 — user manual

This manual takes a city from nothing to hourly UTCI maps. It covers the city's rasters, its
meteorology, the two commands, the outputs and the limits of the model. The model card
(`MODEL_CARD.md`) says what the outputs mean and how they were verified: read it first.

A **user city** is any city the model is applied to by its user, with inputs that did not come
from a GLIDE-SOL run.

## 1. What the model needs

For every hour, GLIDE-DL reads:

| input | what it is | made by |
|---|---|---|
| urban rasters | building DSM, DEM, trees, land use, 12 wind coefficients, on one 3 m UTM grid | GLIDE-SOL's preprocessor (§2) |
| computed inputs | walls and their aspect, the sky view factor, the shadows of every hour | `prepare_user_city.py` (§4) |
| meteorology | 2 m temperature and humidity, surface pressure, shortwave and longwave down, 10 m wind, the urban heat island cycle | `prepare_user_city.py` from ERA5-Land or a numerical weather prediction (NWP) run (§3) |

It needs no GLIDE-SOL output. GLIDE-SOL itself is not needed to run the model: the steps of it
that the model needs (walls, sky view factor, shadows, the forcing) are in
`src/era5land/physics/`. They give the same values as GLIDE-SOL bit for bit, at the commit
that made the training data (`4822883`).

## 2. The city's rasters: GLIDE-SOL's preprocessor

`preprocessor/` holds GLIDE-SOL's statics preprocessor, as it was at the commit of the training
reference. The only changes are a header and the default paths of its author's machines, which
were replaced by placeholders (the header of each file says so). It builds a city's rasters
from open data:
- land cover from ESA WorldCover;
- canopy height;
- the DEM: TINITALY in Italy;
- buildings from GBA and OpenStreetMap, among the footprint and height sources it lists.

It has its own dependencies, which GLIDE-DL does not install: among them Google Earth Engine,
with an account and a project (give it in `EE_PROJECT_ID`), and GDAL. Run it in its own
environment:

```bash
python preprocessor/scripts/preprocessor_glide_sol.py --lat 44.2225 --lon 12.0408 --city Forli \
    --base-folder data/ --start-date 2022-07-01 --end-date 2022-07-31 --met-source era5-land
```

OpenStreetMap layers come from a local extract if the environment variable `OSM_PBF_PATH`
names one (for example Geofabrik's `italy-latest.osm.pbf`), otherwise from the Overpass API.
Either way they are today's OpenStreetMap, not the snapshot the training rasters were built
from.

Its output folder (`data/Forli_for_solweig/` or similar) is what `prepare_user_city.py
--rasters` reads. It must hold `Building_DSM.tif`, `DEM.tif`, `Trees.tif`, `Landuse.tif`,
`Buildings.tif` and `WindCoeff_dir000.tif` … `WindCoeff_dir330.tif`, all on the grid of
`Buildings.tif`. `prepare_user_city.py` computes the walls, their aspect and `HGT_minus_DEM`
itself.

**The wind coefficients depend on the forcing's roughness.** The preprocessor scales them with
the roughness `Z0` of the forcing it downloads, as `z0_ref`. Without a `Z0` it uses 0.03 m,
and it says so in its log. The training rasters were made with the mean roughness of WRF-Italy
(Trento: 0.828 m). With ERA5-Land's (Trento: 0.816 m) the coefficients differ from the
training ones by at most 0.013 on Trento. Keep `--met-source era5-land` (the default) or give
it a forcing that carries `Z0`.

The preprocessor also writes a forcing file. GLIDE-DL does not use it: `prepare_user_city.py`
builds its own (§3). Do not use it in its place either. When the CDS answer arrives as dask
arrays, the preprocessor's `era_cds` writes an urban heat island cycle of zero at every hour,
without a warning.

## 3. The meteorology

`prepare_user_city.py` takes the meteorology in one of four forms:

| option | source | the model sees |
|---|---|---|
| `--era5land` | downloads ERA5-Land's time series at the cell nearest the domain's centre from the Copernicus Climate Data Store (CDS) | one cell for the whole city, as in training |
| `--forcing f.nc` | a single-cell forcing in ERA5-Land's form, already built | the same |
| `--nwp run.nc [--nwp-previous run_before.nc]` | an hourly NWP run on a regular lat/lon grid, in WRF's names | the run's cells under each 128-px patch core |
| `--met MET.nc [--met-previous MET_before.nc]` | a MET already built by GLIDE-SOL's forecast chain | the same |

**ERA5-Land** needs a CDS account. Accept the ERA5-Land licence on the CDS website, write the
key to `~/.cdsapirc` (mode 600), and install the extra: `uv sync --extra forcing`. Single-cell
requests are quick, but the CDS queue can take hours. The forcing is built as GLIDE-SOL builds
it:
- instantaneous fields averaged with the hour before;
- radiation per second;
- relative humidity from the dew point;
- 10 m wind scaled from ERA5's roughness to the city's;
- the nighttime urban heat island cycle (`UHI_CYCLE`), which is GLIDE-SOL's term, not an
  ERA5-Land field.

**A single-cell forcing** (`--forcing`) is a NetCDF with dimensions `time` (hourly, UTC),
`lat`, `lon` (one value each, the cell's position) and these variables:

| variable | unit |
|---|---|
| `T2M` | K |
| `RH2M` | % |
| `PSFC` | Pa |
| `SWDOWN`, `LWDOWN` | W m⁻², mean over the hour ending at the stamp |
| `U10M`, `V10M` | m s⁻¹, already scaled to the city's roughness |
| `UHI_CYCLE` | K |

**An NWP run** (`--nwp`) is an hourly NetCDF in WRF's names on a regular lat/lon grid:
- `T2`;
- one of `RH2`, `Q2` or `TD2`;
- `PSFC`, `SWDOWN`, `GLW`, `U10`, `V10`, `HGT`;
- `ZNT`, or the roughness given as `z0_ref`.

The builder fails if the roughness or the humidity is missing. Give the run of the day before
with `--nwp-previous`: the model reads the three hours before each hour and the day's mean
temperature, and without it the first hours are estimated (with a warning). The model was
trained on ERA5-Land and verified on WRF-Italy (3 km). Any other model is outside the domain it
was verified on.

**Dates.** `--start` and `--end` are UTC dates, both included. Ask for one day before the first
hour you want mapped: each hour reads the three hours before it and the day's mean temperature.

## 4. Preparing a city

```bash
uv run python scripts/prepare_user_city.py --name FORLI --rasters data/Forli_for_solweig \
    --start 2022-07-19 --end 2022-07-22 --era5land --out cities/FORLI
```

It writes into `--out`:

| file | content |
|---|---|
| `computed/Walls.tif`, `computed/Aspect.tif`, `computed/HGT_minus_DEM.tif` | the computed rasters |
| `statics.tif` | the urban rasters and the computed ones in the model's order |
| `SVF.tif` | the sky view factor |
| `shadows/SHADOW_YYYYMMDD.tif` | the shadows of every hour of every date: 24 bands, bit 0 lit by buildings, bit 1 lit by vegetation, 0 with the sun down |
| `forcing.nc` or the MET | the meteorology |
| `user_city.json` | the inputs' paths and digests, the scope warnings, the code's fingerprint |

A directory prepared from other rasters is refused. The sky view factor and the shadows take a
GPU minute or two for a 6-Mpixel city (`--device cuda`, the default when a GPU is visible). The
CPU also works, and is slower.

**Bit-identity.** The sky view factor computed on a GPU other than an NVIDIA L40S may differ in
the last bits from training's, since it runs in bfloat16 on CUDA. The script warns about it. The
difference is recorded, not refused. On an L40S the computed inputs were checked equal, bit for
bit, to GLIDE-SOL's in 27 checks over 12 cities.

## 5. Applying the model

Download `glide_dl_v1.0_data.zip` from the weights and data record (doi:10.5281/zenodo.25324504) and unzip it
at the repository's root, which gives `weights/`: four members as safetensors, their configs and
`MANIFEST.json`. Then:

```bash
uv run python scripts/apply_emulator.py --weights weights/ --city-dir cities/FORLI \
    --start 2022-07-20T09:00 --end 2022-07-20T15:00 --out maps/FORLI
```

| option | |
|---|---|
| `--window ROW COL H W` | a part of the domain only, in pixels |
| `--thresholds` | the exceedance thresholds, °C (default 9 26 32 38 46: the UTCI stress categories the model was verified on) |
| `--device`, `--batch-size`, `--threads` | GPU or CPU, patches per forward, threads for the mixture (default ≤ 16) |
| `--outside-scope` | run outside Italy or outside May-September (§7) |

The four inputs can also be given one by one (`--name --statics --svf --shadows --forcing`)
instead of `--city-dir`.

On an L40S a full hour of a 6-Mpixel city takes about 30 s, with a peak of 4.7 GB of memory and
4.5 GB on the GPU.

## 6. Outputs

One GeoTIFF per UTC hour, `GLIDE-DL_{CITY}_{YYYYMMDDHH}.tif`, on the grid of `statics.tif`,
float32, NaN on roofs. Bands:

| band | |
|---|---|
| `median` | median UTCI of the ensemble mixture, °C |
| `residual_scale` | the members' mean Student-t scale, °C: how far GLIDE-SOL may be from the median under the same inputs |
| `ensemble_spread` | the standard deviation of the members' medians, °C: how much the members disagree |
| `p_exceed_τ` | P(UTCI > τ) from the mixture, one band per threshold |

The tags record the hour, the ensemble, the weights' digests, every input's digest (statics,
sky view factor, shadow day, meteorology), device, torch and CUDA, and any scope warning.

The model is not exact. On the cities and years it was tested on, by day, the median's mean
absolute error against GLIDE-SOL is 0.07-0.12 °C under ERA5-Land forcing and 0.19-0.30 °C under
WRF-Italy forcing. The model card gives the numbers and the verdicts.

## 7. Scope

The model was trained on five Italian cities in May-September, 2013-2020, under ERA5-Land
forcing. It was verified:
- on three held-out Italian cities;
- under WRF-Italy forcing;
- on four cities with no training data.

`prepare_user_city.py` and `apply_emulator.py` refuse a city outside Italy (latitude 35-47.5°N,
longitude 6-19°E) or a date outside May-September. `--outside-scope` runs anyway and writes the
reason into every output's tags. Outside that scope nothing was verified, and the emulation
uncertainty the model reports is not known to hold.

## 8. Reproducing the paper

The verification protocol, the scripts that compute every number and figure of the paper, the
training code and the design decisions (`docs/adr/`, with their vocabulary in `CONTEXT.md`) are
code release 1.0.1 (doi:10.5281/zenodo.25333022), not this repository, which from release 1.1.0
holds the model only. They need the training store, which is not published: its targets are
GLIDE-SOL's output over eight cities and eleven summers, about 2.3 TB. The result JSONs, the
figures' data and the weights are in the weights and data record (doi:10.5281/zenodo.25324504).
