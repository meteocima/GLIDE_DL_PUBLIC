# GLIDE-SOL licensing and provenance notice

GLIDE-SOL is distributed as a combined work under the GNU General Public
License, version 3 or later (`GPL-3.0-or-later`).

The radiative, solar-geometry, shadow, wall/aspect, and graphical-interface
implementations include code derived from SOLWEIG-GPU:

- SOLWEIG-GPU: https://github.com/nvnsudharsan/SOLWEIG-GPU
- Copyright (C) 2022-2025 Harsh Kamath and Naveen Sudharsan
- Upstream licence: GNU General Public License, version 3 or later

The affected GLIDE-SOL modules include at least:

- `src/solweig.py`
- `src/sun_position.py`
- `src/shadow.py`
- `src/walls_aspect.py`
- `src/glide_sol_gui.py`

SOLWEIG-GPU extends the SOLWEIG model distributed through UMEP. Scientific
credit for SOLWEIG and UMEP remains with their respective authors and
contributors. Users should cite the relevant SOLWEIG, UMEP, SOLWEIG-GPU, and
GLIDE-SOL publications described in the project documentation.

Original GLIDE-SOL workflow code and subsequent modifications are Copyright
(C) 2025-2026 Andrea Zonato and GLIDE-SOL contributors.

The GLIDE-SOL v0.1.0 archive previously contained an MIT-only licence notice.
That notice did not reflect the GPL-licensed upstream code included in the
combined distribution. Version 0.1.1 corrects the package licence and restores
the upstream copyright and provenance notices.
