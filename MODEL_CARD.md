# Model card: GLIDE-DL v1.0 (`ens_fc_v5`)

## What it is

An ensemble of four U-Nets (59.4 M parameters each) that emulates GLIDE-SOL's hourly UTCI at
3 m. Each member reads 29 spatial channels — 22 encoded statics (building height, terrain
relative to the forcing, trees, land use, walls and their aspect, 12 directional wind
coefficients), the sky view factor and building/vegetation shadow codes at t, t−1, t−2 h — and
a 53-entry meteorological vector (t−3..t h of temperature, humidity, pressure, short- and
long-wave radiation, wind speed and direction, the urban heat island cycle, the sun; the day's
mean temperature, maximum sun elevation, hours since sunrise and day of year), applied by FiLM.
Each member predicts a Student-t per pixel (median, scale, one global shape ν); the ensemble's
predictive distribution is their equal-weight mixture. Delivered per pixel and hour:

- **median** — the mixture's median, °C;
- **exceedance** — P(UTCI > τ) from the mixture's survival, any τ (outputs: 9, 26, 32, 38, 46 °C);
- **residual scale** — the members' mean σ: how far the emulator may be from GLIDE-SOL;
- **ensemble spread** — the standard deviation of the members' medians.

## Training data

GLIDE-SOL forced by ERA5-Land (the `fc` re-run of 2026-10-13: GLIDE-SOL at commit `4822883`,
the forecast chain's statics, 16 tiles, the urban heat island on), May-September, all hours,
native UTM grids at 3 m. Training cities Napoli, Palermo, Bologna, Trento, Venezia-Mestre,
years 2013-2020; validation 2021; test 2022-2023. Held out of every fitting step: Roma,
Pescara, Torino. Training commit `7a2020f`; members at epoch 49 (the best validation NLL);
weights' and checkpoints' digests in `MANIFEST.json` of the weights. The training and verification code is code
release 1.0.1 (doi:10.5281/zenodo.25333022); this repository, from release 1.1.0, holds the model
only.

## Evaluation (paper, pre-registered protocol; sources in the [weights and data record](https://doi.org/10.5281/zenodo.25324504))

| | daytime MAE vs GLIDE-SOL |
|---|---|
| validation 2021, training cities (per member, epochs 39-49) | 0.084-0.086 °C |
| test 2022-2023, training cities | 0.071-0.108 °C |
| 2022-2023, held-out cities (Roma, Pescara, Torino) | 0.085-0.121 °C |
| 2026 forecast cycles, ERA5-Land forcing | 0.08-0.12 °C |
| 2026 forecast cycles, WRF-Italy forcing (GLIDE-SOL forced by the same WRF) | 0.19-0.30 °C |

Brier skill against the hourly sample climatology: 0.96-0.99 at 26-38 °C in every city,
held-out cities included; 0.89-0.99 at 9 °C.
The exceedance probabilities are not recalibrated. The protocol's recalibration check fires
at every threshold on the 2021 validation year, although the reliability term is small (at most
1.9e-4): its null distribution is far narrower than any term of that size.

**Is the ensemble spread epistemic uncertainty?** The paper tested it on criteria fixed in
advance. The spread grows when the forcing changes from ERA5-Land to WRF-Italy (all eight
reference cities). It grows at two of four new cities (Bari, Catania; not distinguishable from
no growth at Firenze, Milano). It does not rank errors better than the residual scale, except
at Bari. Read it as a warning that the inputs differ from training, not as a measure of the
error.

## Intended use and scope

- **Italian cities**, May-September, with statics from GLIDE-SOL's preprocessor (included). The
  code refuses a city outside Italy or hours outside May-September unless told
  `--outside-scope`, which records the reasons in every output.
- **Forcing**: ERA5-Land as in training, or a gridded NWP. Forecasts from WRF-Italy are 2-3
  times further from GLIDE-SOL than reanalysis (table above). Another NWP model has not been
  evaluated and is out of the tested domain.
- **Not** a measurement of thermal comfort: it reproduces a model (GLIDE-SOL), whose own errors
  against observations it inherits (Zonato et al. 2026, GMD).

## Limitations

1. The uncertainty is emulation uncertainty under identical forcing, not physical uncertainty.
2. Uniform forcing inside a city's domain with ERA5-Land (one cell), as in GLIDE-SOL's runs.
3. Trained on Mediterranean summers of five Italian cities; terrain and forcing heights of the
   31 forecast cities lie inside the training range, other places may not.
4. GLIDE-SOL's tile seams are in the targets and reproduced.
5. A ~0.15 °C noise floor from the reference's compression.
6. Four members; checked on member subsets.
7. Computed inputs (walls, aspect, sky view factor, shadows) equal GLIDE-SOL's bit for bit on an
   NVIDIA L40S (27 of 27 checks); on another GPU the sky view factor may differ in its last
   bits. Every output records the device.
8. **Wind coefficients**: the training statics' were made with WRF's mean roughness as the
   reference (`z0_ref`). The preprocessor run with an ERA5-Land forcing uses ERA5's: on Trento
   the coefficients then differ by up to 0.013.
9. Some building-height layers the preprocessor uses (Global Building Atlas heights) are
   licensed CC BY-NC; the weights are released under CC BY 4.0 (`NOTICE.md`).
10. **The preprocessor's own forcing** is not what the model reads: `prepare_user_city.py` builds
    its own. GLIDE-SOL's `era_cds` (in `preprocessor/src/`, unchanged) can write an urban heat
    island cycle of zero at every hour without a warning when the CDS answer arrives as dask
    arrays. GLIDE-DL reads the answer into memory first.

## Acknowledgements

We acknowledge ISCRA for awarding this project (`IscrC_GLIDE-DL`) access to the LEONARDO supercomputer, owned by the EuroHPC Joint Undertaking, hosted by CINECA (Italy). The comparator arms and the retraining ablations ran there; the four delivered
members were trained on an NVIDIA L40S. CINECA, "LEONARDO: A Pan-European Pre-Exascale Supercomputer for HPC and AI applications", Journal of large-scale research facilities 8, A186 (2024), doi:10.17815/jlsrf-8-186.

## Licences

Code GPL-3.0-or-later; weights and data CC BY 4.0. Attribution for the inputs: `NOTICE.md`.
