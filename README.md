<div align="center">

# GLIDE-DL v1.0

**Street-scale heat stress for Italian cities, with its exceedance probabilities, in about thirty seconds an hour.**

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code GPL-3.0-or-later](https://img.shields.io/badge/code-GPL--3.0--or--later-blue)](LICENSE)
[![Weights and data CC BY 4.0](https://img.shields.io/badge/weights%20%26%20data-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25324340-1682D4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25324340)
[![Weights and data DOI](https://img.shields.io/badge/weights%20%26%20data%20DOI-10.5281%2Fzenodo.25324504-1682D4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25324504)
<br>
[![Emulates GLIDE-SOL](https://img.shields.io/badge/emulates-GLIDE--SOL-e6662e)](https://doi.org/10.5194/gmd-19-7389-2026)
[![Forcing ERA5-Land](https://img.shields.io/badge/forcing-ERA5--Land-0b6aa2)](https://doi.org/10.24381/cds.e2161bac)
[![Forcing WRF-Italy](https://img.shields.io/badge/forcing-WRF--Italy-0b6aa2)](#scope)
[![Resolution 3 m](https://img.shields.io/badge/resolution-3%20m-2ea44f)](#what-it-gives-you)
[![HPC CINECA LEONARDO](https://img.shields.io/badge/HPC-CINECA%20LEONARDO-6f42c1)](#acknowledgements)

[Quick start](#quick-start) | [User manual](docs/manual.md) | [Model card](MODEL_CARD.md) | [Outputs](#what-it-gives-you) | [Scope](#scope) | [Citation](#citation) | [Issues](https://github.com/meteocima/GLIDE_DL_PUBLIC/issues)

</div>

GLIDE-DL is a deep-learning emulator of [GLIDE-SOL](https://doi.org/10.5194/gmd-19-7389-2026)'s
street-scale (3 m) Universal Thermal Climate Index (UTCI). From a city's urban rasters and its
hourly meteorology it returns, for every pixel and hour, a predictive distribution of UTCI:
the median, the probability of exceeding each heat-stress threshold, a residual scale and the
spread of a four-member ensemble. One forward pass per member, no physical simulation at run
time.

> [!CAUTION]
> **Read the [model card](MODEL_CARD.md) before using the outputs.** The uncertainty GLIDE-DL
> gives is *emulation* uncertainty: how far the emulator may be from GLIDE-SOL under the same
> inputs. It is not the physical uncertainty of the meteorology, which an ensemble of forcings
> would give. Outputs are applications of the emulator, not verified results.

> [!NOTE]
> GLIDE-DL v1.0 names the model (the four delivered members); this is code release 1.1.0.
> From code release 1.1.0 this repository holds **the model only**: the two commands that take a
> city from its rasters and meteorology to maps, the code they need, GLIDE-SOL's statics
> preprocessor and their tests. The code of the paper's results (training, the verification
> protocol, scoring, the figures, the design decisions) is code release 1.0.1,
> [doi:10.5281/zenodo.25333022](https://doi.org/10.5281/zenodo.25333022).

## Quick start

```bash
# 1. install (Python 3.13, uv)
git clone https://github.com/meteocima/GLIDE_DL_PUBLIC.git && cd GLIDE_DL_PUBLIC
uv sync --extra forcing          # --extra forcing: ERA5-Land from the Copernicus CDS

# 2. a city's rasters: GLIDE-SOL's preprocessor (preprocessor/, see the manual)
# 3. the weights and the paper's data: unzip glide_dl_v1.0_data.zip from doi:10.5281/zenodo.25324504 here

# 4. the city's inputs, with ERA5-Land forcing (a CDS account in ~/.cdsapirc)
uv run python scripts/prepare_user_city.py --name FORLI --rasters data/Forli_for_solweig \
    --start 2022-07-19 --end 2022-07-22 --era5land --out cities/FORLI

# 5. maps, one GeoTIFF per hour
uv run python scripts/apply_emulator.py --weights weights/ --city-dir cities/FORLI \
    --start 2022-07-20T09:00 --end 2022-07-20T15:00 --out maps/FORLI
```

> [!TIP]
> This is the worked example the release was checked on: Forlì in the July 2022 heat wave,
> seven hourly maps with a domain median UTCI of 35.6-39.1 °C. The [user manual](docs/manual.md)
> explains every input, option and output.

## Contents

- [Quick start](#quick-start)
- [What it gives you](#what-it-gives-you)
- [What it needs](#what-it-needs)
- [How close it is to GLIDE-SOL](#how-close-it-is-to-glide-sol)
- [Scope](#scope)
- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Licences](#licences)

## What it gives you

One GeoTIFF per UTC hour, `GLIDE-DL_{CITY}_{YYYYMMDDHH}.tif`, on the city's 3 m grid, NaN on roofs:

| Band | Meaning | Unit |
|---|---|---|
| **`median`** | median UTCI of the four-member ensemble mixture | °C |
| **`residual_scale`** | the members' mean Student-t scale: how far GLIDE-SOL may be from the median under the same inputs | °C |
| **`ensemble_spread`** | the standard deviation of the members' medians: how much they disagree | °C |
| **`p_exceed_9`** … **`p_exceed_46`** | probability that UTCI exceeds 9, 26, 32, 38 and 46 °C, the boundaries of the UTCI stress categories | 0-1 |

Every file records in its tags the hour, the ensemble, the digests of the weights and of every
input, the device, torch and CUDA, and any scope warning.

## What it needs

| Input | What it is | Made by |
|---|---|---|
| **urban rasters** | building DSM, DEM, trees, land use, 12 wind coefficients, on one 3 m UTM grid | GLIDE-SOL's preprocessor, from open data (`preprocessor/`) |
| **computed inputs** | walls and aspect, sky view factor, the shadows of every hour | `prepare_user_city.py` |
| **meteorology** | 2 m temperature and humidity, pressure, shortwave and longwave down, 10 m wind, the urban heat island cycle | `prepare_user_city.py`, from ERA5-Land (CDS), a single-cell forcing, an NWP run or a GLIDE-SOL MET |
| **weights** | four ensemble members (safetensors), their configs and `MANIFEST.json` | the [weights and data record](https://doi.org/10.5281/zenodo.25324504) |

GLIDE-SOL itself is not needed: the steps of it the model uses live in `src/era5land/physics/`,
written to give the same numbers bit for bit as GLIDE-SOL at the commit that made the training
data.

## How close it is to GLIDE-SOL

Daytime mean absolute error of the median against GLIDE-SOL, from the paper's pre-registered
protocol (details in the [model card](MODEL_CARD.md)):

| Where | Forcing | MAE |
|---|---|---|
| training cities, test years 2022-2023 | ERA5-Land | **0.071-0.108 °C** |
| held-out cities (Roma, Pescara, Torino), 2022-2023 | ERA5-Land | **0.085-0.121 °C** |
| 2026 forecast cycles | ERA5-Land | **0.08-0.12 °C** |
| 2026 forecast cycles, GLIDE-SOL forced by the same WRF | WRF-Italy | **0.19-0.30 °C** |

Brier skill against the hourly sample climatology: 0.96-0.99 at 26-38 °C in every city,
held-out cities included. The model card reports the protocol's verdicts on the uncertainty,
which are mixed.

## Scope

| Use | Status |
|---|---|
| Italian cities, May-September, ERA5-Land forcing | ![evaluated](https://img.shields.io/badge/-evaluated-2ea44f) |
| Cities not seen in training | ![evaluated](https://img.shields.io/badge/-evaluated-2ea44f) three held-out cities, and four new cities on WRF-Italy |
| WRF-Italy forecast forcing, up to +48 h | ![evaluated](https://img.shields.io/badge/-evaluated-2ea44f) larger errors, table above |
| Another NWP model | ![not evaluated](https://img.shields.io/badge/-not%20evaluated-e3b341) |
| Outside Italy (lat 35-47.5 °N, lon 6-19 °E) or outside May-September | ![refused by default](https://img.shields.io/badge/-refused%20by%20default-d73a49) `--outside-scope` runs anyway and records why |

> [!WARNING]
> Computed inputs equal GLIDE-SOL's bit for bit on an NVIDIA L40S. On another GPU the sky view
> factor may differ in its last bits; every output records the device.

## Installation

Python 3.13 and [uv](https://docs.astral.sh/uv/). `pyproject.toml` pins the direct dependencies
to the versions GLIDE-DL was trained and verified with, and `uv.lock` resolves the rest.

```bash
uv sync                    # the emulator
uv sync --extra forcing    # also downloading ERA5-Land from the Copernicus Climate Data Store
```

A CUDA GPU is recommended: on an L40S a full hour of a 6-Mpixel city takes about 30 s, with a
peak of 4.7 GB of memory and 4.5 GB on the GPU. The CPU works.

## Repository layout

| Path | Content |
|---|---|
| **`src/era5land/`** | the emulator, its full-domain inference and the preparation of a city's inputs |
| **`src/era5land/physics/`** | GLIDE-DL's own implementation of the GLIDE-SOL steps it needs: walls, sky view factor, shadows, forcing |
| **`scripts/prepare_user_city.py`**, **`scripts/apply_emulator.py`** | from a city's rasters and meteorology to maps |
| **`preprocessor/`** | GLIDE-SOL's statics preprocessor, which builds a city's rasters from open data |
| **`docs/manual.md`** | the user manual: inputs, commands, outputs, scope |
| **`MODEL_CARD.md`** | training data, evaluation, intended use and limitations |
| **`tests/unit/`** | the tests of all this that need no data |

Docstrings cite the design decisions (ADRs), the vocabulary (`CONTEXT.md`) and research notes
(`docs/research/`): they are in code release 1.0.1.

## Tests

```bash
uv sync --group dev --extra forcing
uv run pytest tests/unit -m "not gpu and not integration"
```

On a machine with no site configuration and no GPU: 169 passed. The checks against GLIDE-SOL
itself (bit-for-bit physics, the maps of a training city) need GLIDE-SOL's code and the training
store; they are in code release 1.0.1.

## Citation

Cite the paper (in preparation), this code ([doi:10.5281/zenodo.25324340](https://doi.org/10.5281/zenodo.25324340)) and, when you
use the weights or the paper's results, the weights and data record
([doi:10.5281/zenodo.25324504](https://doi.org/10.5281/zenodo.25324504)); the code of the paper's
results is release 1.0.1 ([doi:10.5281/zenodo.25333022](https://doi.org/10.5281/zenodo.25333022)); see [`CITATION.cff`](CITATION.cff). Authors: Luca Monaco, Andrea Zonato, Massimo Milelli (CIMA
Research Foundation). Cite GLIDE-SOL too: Zonato et al. (2026), *Geosci. Model Dev.* 19,
7389-7413, [doi:10.5194/gmd-19-7389-2026](https://doi.org/10.5194/gmd-19-7389-2026).

## Acknowledgements

We acknowledge ISCRA for awarding this project (`IscrC_GLIDE-DL`) access to the LEONARDO
supercomputer, owned by the EuroHPC Joint Undertaking, hosted by CINECA (Italy). LEONARDO trained
the comparator arms and the ablations of the verification (the four delivered members were
trained on an NVIDIA L40S): CINECA, "LEONARDO: A Pan-European Pre-Exascale Supercomputer for HPC
and AI applications", *Journal of large-scale research facilities* 8, A186 (2024),
[doi:10.17815/jlsrf-8-186](https://doi.org/10.17815/jlsrf-8-186).

## Licences

| What | Licence |
|---|---|
| **code** | GNU General Public License, version 3 or later ([`LICENSE`](LICENSE)); it contains code derived from GLIDE-SOL and SOLWEIG-GPU ([`NOTICE.md`](NOTICE.md)) |
| **weights and data** ([Zenodo](https://doi.org/10.5281/zenodo.25324504)) | CC BY 4.0 |
| **inputs** | ERA5-Land (Copernicus Climate Change Service, CC BY 4.0) and rasters derived in part from OpenStreetMap (ODbL) and other open layers, each under its provider's terms ([`NOTICE.md`](NOTICE.md)) |
