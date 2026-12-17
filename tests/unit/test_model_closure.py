"""The delivered model runs without the research modules (ADR 0020, amendment of 2026-12-17;
issue #64): the public repository holds the user's commands and what they import, nothing else.

Each test runs in a fresh interpreter where the research modules cannot be imported, as in the
public tree, where they are absent. `RESEARCH_MODULES` grew with slices 1-5 of #64; the
model-only release leaves them all out (slice 6 cuts `release/allowlist.yaml`).
"""

import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Research modules the delivered model must not need.
RESEARCH_MODULES = (
    # slice 1: the comparator architectures and their sampling (ADR 0017)
    "src.era5land.sde_unet",
    "src.era5land.comparators",
    "src.models.components.concrete_dropout",
    "src.models.components.stochastic_residual",
    # slice 2: the verification protocol's scoring
    "src.era5land.evaluation",
    "src.era5land.protocol",
    # slice 5: the training sampler, the cycles' verifier, the CEE protocol, GLIDE-SOL's code
    # (the parity oracle) and a new city's way into the store
    "src.era5land.sampling",
    "src.era5land.forecast_cycles",
    "src.utils.cee_protocol",
    "src.era5land.glide_sol_code",
    "src.era5land.glide_sol_oracle",
    "src.era5land.new_city_store",
)

_BLOCK = """
import importlib.abc, sys

class _Absent(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in {blocked!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None

sys.meta_path.insert(0, _Absent())
"""


def run_without_research(code: str) -> subprocess.CompletedProcess:
    """`code` in a new interpreter at the repository root, the research modules unimportable."""
    script = _BLOCK.format(blocked=set(RESEARCH_MODULES)) + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, timeout=300
    )


def test_the_users_commands_import_without_the_research_modules():
    done = run_without_research(
        """
        import scripts.apply_emulator, scripts.prepare_user_city
        """
    )
    assert done.returncode == 0, done.stderr


def test_the_delivered_member_builds_and_predicts_without_the_research_modules():
    done = run_without_research(
        """
        import torch
        from src.era5land.emulator import Emulator
        from tests.unit.test_era5land_emulator import batch, small_frame

        model = Emulator(small_frame(), model_channels=16, channel_mult=(1, 2),
                         num_res_blocks=1).eval()
        with torch.no_grad():
            out = model(batch())
        assert out["median"].shape == out["sigma"].shape == (2, 1, 32, 32)
        """
    )
    assert done.returncode == 0, done.stderr


def test_a_comparator_arm_outside_the_research_tree_names_the_papers_code():
    done = run_without_research(
        """
        from src.era5land.emulator import Emulator
        from tests.unit.test_era5land_emulator import small_frame

        for arm in ({"sde": True}, {"concrete_dropout": True}, {"sde_unet": True}):
            try:
                Emulator(small_frame(), model_channels=16, channel_mult=(1, 2),
                         num_res_blocks=1, **arm)
            except ImportError as e:
                assert "v1.0.1" in str(e) and next(iter(arm)) in str(e), str(e)
            else:
                raise AssertionError(f"{arm} built without its module")
        """
    )
    assert done.returncode == 0, done.stderr
