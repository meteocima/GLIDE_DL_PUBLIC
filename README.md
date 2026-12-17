# GLIDE-DL v1.0

A deep-learning emulator of [GLIDE-SOL](https://doi.org/10.5194/gmd-19-7389-2026)'s
street-scale (3 m) Universal Thermal Climate Index (UTCI) for Italian cities. For every pixel
and hour it returns a predictive distribution of UTCI — the median, the probability of
exceeding each heat-stress threshold, a residual scale and the spread of a four-member ensemble
— from the city's urban rasters and hourly meteorology, in one forward pass per member.

> **Read the [model card](MODEL_CARD.md) before using the outputs.** The uncertainty it gives is
> *emulation* uncertainty: how far the emulator may be from GLIDE-SOL under the same inputs. It
> is not the physical uncertainty of the meteorology, which an ensemble of forcings would give.
> Outputs are applications of the emulator, not verified results.

## What is here

| | |
|---|---|
| `src/era5land/` | the emulator, its inference, verification protocol and training code |
| `src/era5land/physics/` | GLIDE-DL's own implementation of the GLIDE-SOL steps it needs (walls, sky view factor, shadows, forcing), equal bit for bit to GLIDE-SOL at the commit that made the training data |
| `scripts/prepare_user_city.py`, `scripts/apply_emulator.py` | from a city's rasters and meteorology to maps |
| `preprocessor/` | GLIDE-SOL's statics preprocessor, which builds a city's rasters from open data |
| `docs/manual.md` | the user manual: inputs, commands, outputs, scope |
| `docs/adr/`, `CONTEXT.md` | the design decisions and the vocabulary |
| `MODEL_CARD.md` | training data, evaluation, intended use and limitations |

The weights of the four members, the normalization frame and the results the paper reports are
archived on Zenodo: [DOI to be assigned].

## Install

Python 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                    # the emulator
uv sync --extra forcing    # also downloading ERA5-Land from the Copernicus Climate Data Store
```

A CUDA GPU is recommended (an L40S: about 30 s per hour of a 6-Mpixel city); the CPU works.

## A worked example

```bash
# 1. the city's rasters: GLIDE-SOL's preprocessor (preprocessor/, see the manual)
# 2. the weights: download the release's weights/ from Zenodo
# 3. its inputs, with ERA5-Land forcing (a CDS account in ~/.cdsapirc)
uv run python scripts/prepare_user_city.py --name FORLI --rasters data/Forli_for_solweig \
    --start 2022-07-19 --end 2022-07-22 --era5land --out cities/FORLI
# 4. maps, one GeoTIFF per hour
uv run python scripts/apply_emulator.py --weights weights/ --city-dir cities/FORLI \
    --start 2022-07-20T09:00 --end 2022-07-20T15:00 --out maps/FORLI
```

Each GeoTIFF holds the median UTCI, the residual scale, the ensemble spread (°C) and
P(UTCI > τ) for τ = 9, 26, 32, 38, 46 °C, with the inputs' and weights' digests in its tags.

## Citation and licences

Cite the paper ([to be completed]) and this release ([Zenodo DOI to be assigned]); see
`CITATION.cff`. The code is under the GNU General Public License, version 3 or later
(`LICENSE`): it contains code derived from GLIDE-SOL and SOLWEIG-GPU (`NOTICE.md`). The weights
and data on Zenodo are under CC BY 4.0. Training used ERA5-Land (Copernicus Climate Change
Service) and rasters derived in part from OpenStreetMap (`NOTICE.md`).
