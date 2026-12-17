# The release is self-contained: GLIDE-SOL copied in, GPL, any user city on any forcing

*Decided with the user 2026-12-16 (grilling of issue #63, decisions D1-D19 in
`docs/research/issue63_publication/README.md`, with the facts and sources behind each).
Amends ADR 0018 on two points, below.*

GLIDE-DL v1.0 is published as a **release** (`CONTEXT.md`) that runs without any private
repository or archive of this group: a new public repository, `meteocima/GLIDE_DL_PUBLIC`,
with fresh history, exported from a commit of this repository (which stays private and
the source), tagged `v1.0.0` and archived by the Zenodo–GitHub integration. The paper goes
to CEE first and to GMD if CEE rejects it, so the release meets GMD's code and data policy
(a DOI archive of the exact version at preprint submission, no embargo, an Open Source
Definition licence, a user manual).

- **GLIDE-SOL is copied in, not read from git.** Our code reads GLIDE-SOL's functions from
  the private `GLIDE-SOL` at `4822883` (ADR 0011, ADR 0018 amendment of
  2026-12-16), which no reader of the paper can reach. The release copies GLIDE-SOL's
  solver, its ERA5 forcing builder (`era_cds`, `uhi`) and its statics preprocessor, and
  FORECAST_UTCI's WRF MET builder, with their notices; Andrea Zonato agreed (user,
  2026-12-16). `load_functions` stays the only executor of the solver functions, pointed
  at the copied tree, and a test asserts that their digests equal those at
  `TRAINING_CHAIN_COMMIT`, so the bit-for-bit checks of #24, #36 and #53 carry over.
- **Licences: code GPL-3.0-or-later, weights and data CC BY 4.0.** GLIDE-SOL is
  GPL-3.0-or-later as a combined work, because its solver derives from SOLWEIG-GPU (its
  `NOTICE.md`; Zenodo 0.1.1), although its `LICENSE` at `4822883` still read MIT; code
  that contains it is GPL too. The weights were trained on statics that include OSM-derived
  (ODbL) and GBA (CC BY-NC) layers: the model card states both, with the Copernicus
  attribution for ERA5-Land.
- **Weights are exported, not the checkpoints.** The `.ckpt` files hold optimizer state
  and private paths (`hyper_parameters.run`, callback state). Each member is published as
  `safetensors` plus a `config.json` (frame and model), with a manifest binding each file
  to the sha256 of the `.ckpt` the verdict JSONs cite, and a test that the export gives
  bit-identical outputs.
- **A user city on any forcing.** A user picks an Italian city, builds its statics with
  the preprocessor, supplies hourly forcing from any reanalysis or NWP in a documented
  schema, and gets maps of the median, residual scale, ensemble spread and exceedance
  probabilities. Built here: target-free inference and a forcing builder (ERA5-Land as a
  single-cell series, as in training; a gridded NWP as the MET the forecast path reads),
  each checked against what the reference chain made. Outside Italy or May-September the
  code refuses unless told `--outside-scope`, which writes the warning into the output.
  Another NWP than ERA5-Land and WRF-Italy is out of domain, stated in the model card.
- **The store is not published** (2.3 TB, beyond Zenodo's 200 GB per record; the targets
  are Zonato's); reviewers get confidential access if asked. The worked example has the
  user download its inputs, so no mixed-licence rasters are redistributed.

## Amendments to ADR 0018

- **Inference on a city without a GLIDE-SOL run is in scope** for the release (the user
  city), where ADR 0018's amendment of 2026-12-16 left it out. Its outputs are
  applications, not verification.
- **The forcing of such a city is in scope too**: the release's forcing builder makes it
  from the user's reanalysis or NWP, where ADR 0018's amendment left "the MET and forcing
  of a city without a WRF/GLIDE-SOL run" out.
- **The preprocessor's commit** that the release copies is the one that built the training
  statics, established when it is copied (slice 6) and stated in the model card; ADR 0018
  set Genova apart for statics from another commit, and a user city built with another
  commit is out of domain in the same way.
- **Bit-identity is not enforced in the release.** The research code keeps refusing a
  computed input whose fingerprint differs from the verified one. The release records the
  fingerprint (GPU, versions, digests) in each output, warns off the L40S, and the model
  card states that bit-identity was verified on the L40S only (27 of 27 checks): a user
  cannot redo the checks, which need GLIDE-SOL's own run outputs. The maps carry the device,
  the torch and CUDA versions and the sha256 of the weights and of every input instead.

## Considered options

- *Ask Zonato to archive `4822883` and read it from there.* Rejected by the user: the
  release must be self-contained.
- *Publish the research repository as a mirror.* Rejected: its history holds internal
  paths, notes about third parties and the legacy pipeline.
- *MIT or Apache-2.0 for the code.* Not available once GPL code is copied in.
