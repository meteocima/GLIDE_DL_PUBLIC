"""Input attribution of the emulator (ADR 0019, issue #23; exploratory).

Group Shapley values per output pixel by permutation sampling: the players are the
physical input groups of `docs/research/issue23_attribution/expectations.yaml`, absent
groups take a reference drawn from other patch-hours of the same stratum, and every
evaluation is one forward pass returning the whole output map. Orderings come in
antithetic pairs (an ordering and its reverse on the same reference).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


def antithetic_orderings(n_groups: int, n_pairs: int, rng) -> list:
    """`2·n_pairs` `(ordering, reference index)`: each pair a random permutation of the
    groups and its reverse, sharing reference `k` (the pair's index)."""
    out = []
    for k in range(n_pairs):
        perm = rng.permutation(n_groups)
        out += [(perm, k), (perm[::-1].copy(), k)]
    return out


def group_shapley(value, n_groups: int, orderings: list):
    """Shapley value of each group for every output element, averaged over `orderings`.

    `value(coalitions, ref)` gets a boolean `[n, n_groups]` array (True = the group takes
    the sample's value, False = the reference's) and the reference index, and returns the
    outputs `[n, ...]` (numpy or torch). Along an ordering the coalition grows one group
    at a time from empty to full, and each group is credited with the change it makes:
    `n_groups + 1` evaluations per ordering, in one call. Per ordering the values sum to
    v(all) − v(none), so their mean does too. Returns `[n_groups, ...]`."""
    phi = None
    for perm, ref in orderings:
        coalitions = np.zeros((n_groups + 1, n_groups), dtype=bool)
        for j, g in enumerate(perm):
            coalitions[j + 1 :, g] = True
        outs = value(coalitions, ref)
        steps = outs[1:] - outs[:-1]  # step j credits group perm[j]
        credit = steps[np.argsort(perm)]
        phi = credit if phi is None else phi + credit
    return phi / len(orderings)


# Encoded static channels (the frame's names, used by the expectations file) and the
# raw channels of `statics.channel_names()` they are computed from (`frame.static_features`).
_RAW_OF_ENCODED = {
    "building_height": ("building_dsm", "dem"),
    "wall_aspect_sin": ("wall_aspect",),
    "wall_aspect_cos": ("wall_aspect",),
}


@dataclass(frozen=True)
class Group:
    """A player: its name, its family (`static` or `conditioning`) and the channels it
    owns in each batch key (`static` raw channels, `svf`, `shadow`, `conditioning`)."""

    name: str
    family: str
    channels: dict


def load_groups(path) -> list:
    """The groups of the expectations file (ADR 0019 §16), static first, in file order."""
    from src.era5land.forcing import conditioning_names
    from src.era5land.shadows import LAGGED_CHANNELS
    from src.era5land.statics import channel_names

    spec = yaml.safe_load(Path(path).read_text())["groups"]
    raw, cond = channel_names(), conditioning_names()
    # shadow_t_bit0 ... shadow_t-2_bit1, in the sample's order (`shadows.LAGGED_CHANNELS`)
    shadow = [f"shadow_t{'' if lag == 0 else lag}_bit{b}" for lag in (0, -1, -2) for b in (0, 1)]
    if len(shadow) != len(LAGGED_CHANNELS):
        raise ValueError("shadow channels changed: update load_groups")
    groups = []
    for name, members in spec["static"].items():
        channels = {}
        for m in members:
            if m == "svf":
                channels["svf"] = (0,)
            elif m in shadow:
                channels["shadow"] = channels.get("shadow", ()) + (shadow.index(m),)
            else:
                idx = tuple(raw.index(r) for r in _RAW_OF_ENCODED.get(m, (m,)))
                channels["static"] = tuple(dict.fromkeys(channels.get("static", ()) + idx))
        groups.append(Group(name, "static", channels))
    for name, series in spec["conditioning"].items():
        idx = tuple(
            i for i, c in enumerate(cond) if any(c == s or c.startswith(f"{s}_") for s in series)
        )
        if not idx:
            raise ValueError(f"group {name}: no conditioning entry matches {series}")
        groups.append(Group(name, "conditioning", {"conditioning": idx}))
    return groups


def compose(sample: dict, reference: dict, coalitions, groups: list) -> dict:
    """The composite inputs of one sample against one reference (each a batch of one,
    torch tensors), one per row of `coalitions` `[n, len(groups)]`: a group in the
    coalition gives its channels from the sample, every other channel from the
    reference. Keys other than the inputs are not carried."""
    import torch

    coalitions = torch.as_tensor(np.asarray(coalitions), device=sample["static"].device)
    out = {}
    for key in ("static", "svf", "shadow", "conditioning"):
        n_channels = sample[key].shape[1]
        owner = torch.full((n_channels,), -1, dtype=torch.long, device=coalitions.device)
        for gi, g in enumerate(groups):
            idx = list(g.channels.get(key, ()))
            if (owner[idx] >= 0).any():
                raise ValueError(f"{key}: a channel of group {g.name} is in two groups")
            owner[idx] = gi
        if (owner < 0).any():
            raise ValueError(
                f"{key}: channels {torch.nonzero(owner < 0).flatten().tolist()} in no group"
            )
        take = coalitions[:, owner]  # [n, C]
        shape = take.shape + (1,) * (sample[key].dim() - 2)
        out[key] = torch.where(take.view(shape), sample[key], reference[key])
    return out


class SurvivalTable:
    """P(Y > τ) for a Student-t of dof `nu` on any torch device (ADR 0019 §19): torch has no
    Student-t CDF, so `scipy.stats.t.sf` is tabulated on z ∈ [−60, 60], step 1e-3, and
    interpolated linearly. Beyond |z| = 60 the tail follows the Student-t's power law,
    sf(z) ≈ sf(60)·(60/z)^ν, continuous with the table (relative error O(z⁻²))."""

    Z_MAX, STEP = 60.0, 1e-3

    def __init__(self, nu: float):
        from scipy.stats import t

        self.nu = float(nu)
        z = np.arange(-self.Z_MAX, self.Z_MAX + self.STEP / 2, self.STEP)
        self._values = t.sf(z, self.nu)
        self._cache = {}

    def _on(self, ref):
        import torch

        key = (ref.device, ref.dtype)
        if key not in self._cache:
            self._cache[key] = torch.as_tensor(self._values, device=ref.device, dtype=ref.dtype)
        return self._cache[key]

    def __call__(self, mu, sigma, tau: float):
        import torch

        values = self._on(mu)
        z = (tau - mu) / sigma
        zc = z.clamp(-self.Z_MAX, self.Z_MAX)
        pos = (zc + self.Z_MAX) / self.STEP
        lo = pos.floor().clamp(max=len(values) - 2)
        frac = pos - lo
        lo = lo.long()
        inside = torch.lerp(values[lo], values[lo + 1], frac)
        tail = values[-1] * (self.Z_MAX / z.abs().clamp(min=self.Z_MAX)) ** self.nu
        out = torch.where(z > self.Z_MAX, tail, inside)
        return torch.where(z < -self.Z_MAX, 1 - tail, out)


_INPUT_KEYS = ("static", "svf", "shadow", "conditioning")


def expected_gradients(fn, sample, references, groups, regions, n_draws, rng, weight=None):
    """Expected gradients (Erion et al. 2021) of region sums, per group (ADR 0019 §21).

    For each of `n_draws` draws a reference from `references` and α ~ U(0, 1), and takes
    the gradient of each region's (optionally `weight`-ed) output sum at r + α(x − r) times
    (x − r), summed over the group's channels and every input pixel. `fn(batch)` returns
    `[B, O, H, W]`; `regions` is a boolean `[R, H, W]` (a dense output is attributed by
    region, as Vinogradova et al. 2020 do). Draws run as one batch, so a region costs one
    backward pass per output. Returns `[R, O, len(groups)]`, the mean over draws."""
    import torch

    picks = rng.integers(len(references), size=n_draws)
    alphas = rng.uniform(size=n_draws)
    device = sample["static"].device
    x = {k: sample[k].expand(n_draws, *sample[k].shape[1:]) for k in _INPUT_KEYS}
    r = {k: torch.cat([references[i][k] for i in picks]).to(device) for k in _INPUT_KEYS}
    delta = {k: x[k] - r[k] for k in _INPUT_KEYS}
    a = torch.as_tensor(alphas, dtype=x["static"].dtype, device=device)
    z = {
        k: (r[k] + a.view(-1, *([1] * (x[k].dim() - 1))) * delta[k]).detach().requires_grad_()
        for k in _INPUT_KEYS
    }
    out = fn(z)
    if weight is not None:
        out = out * torch.as_tensor(weight, dtype=out.dtype, device=out.device)
    regions = torch.as_tensor(regions, device=out.device)
    n_regions, n_outputs = regions.shape[0], out.shape[1]
    result = torch.zeros(n_regions, n_outputs, len(groups), dtype=torch.float64)
    leaves = [z[k] for k in _INPUT_KEYS]
    for ri in range(n_regions):
        for o in range(n_outputs):
            total = out[:, o][:, regions[ri]].sum()
            grads = torch.autograd.grad(total, leaves, retain_graph=True, allow_unused=True)
            per_channel = {}
            for k, g in zip(_INPUT_KEYS, grads):
                if g is None:
                    g = torch.zeros_like(z[k])
                prod = (g * delta[k]).double()
                per_channel[k] = prod.sum(dim=tuple(d for d in range(prod.dim()) if d != 1))
            for gi, grp in enumerate(groups):
                result[ri, o, gi] = sum(
                    per_channel[k][list(idx)].sum() for k, idx in grp.channels.items()
                )
    return result / n_draws


def cascade_randomize(model, k: int, seed: int = 0):
    """A copy of `model` whose last `k` parameterised modules, counted from the output side
    (reverse registration order), are re-initialised (Adebayo et al. 2018, cascading
    randomization). The original is left untouched."""
    import copy

    import torch

    model = copy.deepcopy(model)
    layers = [m for m in model.modules() if any(True for _ in m.parameters(recurse=False))]
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in layers[::-1][:k]:
            for p in m.parameters(recurse=False):
                fan_in = p[0].numel() if p.dim() > 1 else max(p.numel(), 1)
                p.copy_(torch.randn(p.shape, generator=gen) / np.sqrt(fan_in))
    return model


@dataclass(frozen=True)
class Cell:
    """One class × stratum × output (× city) of one member: the coverage-weighted mean
    |φ| and mean φ of each group over the cell's pixels, and how many patches and pixels
    it holds (ADR 0019 §20, §23)."""

    group_names: list
    mean_abs: np.ndarray
    mean_signed: np.ndarray
    patches: int
    pixels: int

    def share(self, names) -> np.ndarray:
        """Each named group's mean |φ| over the named groups' total (a family's share)."""
        idx = [self.group_names.index(n) for n in names]
        values = self.mean_abs[idx]
        with np.errstate(invalid="ignore", divide="ignore"):  # all zero: NaN, not evaluated
            return values / values.sum()

    def meets(self, patches: int, pixels: int) -> bool:
        return self.patches >= patches and self.pixels >= pixels


class ClassSums:
    """Coverage-weighted sums of φ per class × stratum × city for one member, filled one
    patch at a time. Classes are the morphology codes (`morphology.NAMES`, roofs left out),
    plus `deep_canyon` and `all` (every non-roof pixel); strata are the patch's and `all`."""

    def __init__(self, group_names, outputs, class_names=None):
        from src.era5land.morphology import NAMES

        self.group_names, self.outputs = list(group_names), list(outputs)
        self.class_names = list(class_names or NAMES)
        self._sums = {}

    def _entry(self, key):
        if key not in self._sums:
            g, o = len(self.group_names), len(self.outputs)
            self._sums[key] = {
                "abs": np.zeros((o, g)),
                "signed": np.zeros((o, g)),
                "weight": 0.0,
                "pixels": 0,
                "patches": 0,
            }
        return self._sums[key]

    def add(self, phi, codes, deep, weight, city: str, stratum: str, pool: bool = True) -> None:
        """`phi` `[groups, outputs, h, w]`, `codes`/`deep`/`weight` `[h, w]` on the same
        pixels (the scored core). `pool=False` keeps the stratum out of `all` (the per-pixel
        `hot` stratum, whose pixels the patch's own stratum already counts)."""
        phi = np.asarray(phi, dtype=np.float64)
        codes, deep, weight = np.asarray(codes), np.asarray(deep), np.asarray(weight)
        scored = (codes > 0) & (weight > 0)
        masks = {"all": scored, "deep_canyon": scored & deep}
        for code in np.unique(codes[scored]):
            masks[self.class_names[code]] = scored & (codes == code)
        for cls, mask in masks.items():
            if not mask.any():
                continue
            w = weight[mask]
            values = phi[:, :, mask]  # [G, O, n]
            abs_sum = (np.abs(values) * w).sum(axis=-1).T
            signed_sum = (values * w).sum(axis=-1).T
            for s in {stratum, "all"} if pool else {stratum}:
                e = self._entry((cls, s, city))
                e["abs"] += abs_sum
                e["signed"] += signed_sum
                e["weight"] += float(w.sum())
                e["pixels"] += int(mask.sum())
                e["patches"] += 1

    def cities(self) -> list:
        return sorted({k[2] for k in self._sums})

    def cell(self, cls, stratum, output, city=None) -> Cell:
        """The cell of one city, or pooled over cities (`city=None`). KeyError if empty."""
        keys = [k for k in self._sums if k[:2] == (cls, stratum) and city in (None, k[2])]
        if not keys:
            raise KeyError((cls, stratum, city))
        o = self.outputs.index(output)
        entries = [self._sums[k] for k in keys]
        weight = sum(e["weight"] for e in entries)
        return Cell(
            self.group_names,
            sum(e["abs"][o] for e in entries) / weight,
            sum(e["signed"][o] for e in entries) / weight,
            sum(e["patches"] for e in entries),
            sum(e["pixels"] for e in entries),
        )

    def merge(self, other: "ClassSums") -> None:
        for key, e in other._sums.items():
            mine = self._entry(key)
            for name in ("abs", "signed"):
                mine[name] += e[name]
            for name in ("weight", "pixels", "patches"):
                mine[name] += e[name]


def select_patches(cities, times, k: int, per_hour: int, seed: int = 0) -> list:
    """Indices into an `EvaluationDataset` (laid out city, hour, slot; `k` slots per hour)
    of `per_hour` patches per city and UTC hour (ADR 0019 §18), drawn without replacement
    among that city's hours at that UTC hour and their slots, from a generator keyed by
    `(seed, city, hour)`. `times` gives each city's hours in dataset order."""
    import zlib

    out, start = [], 0
    for city, t in zip(cities, times):
        utc_hour = np.asarray(t, dtype="datetime64[h]").astype(np.int64) % 24
        key = zlib.crc32(city.encode())
        for hour in range(24):
            hour_idx = np.flatnonzero(utc_hour == hour)
            candidates = (hour_idx[:, None] * k + np.arange(k)).ravel()
            rng = np.random.default_rng([seed, key, hour])
            out += (start + rng.choice(candidates, per_hour, replace=False)).tolist()
        start += len(t) * k
    return sorted(out)


OUTPUTS = ("median", "sigma", "exceedance_32", "exceedance_38")  # ADR 0019 §1


def emulator_outputs(model, batch, survival, core: int, autocast: bool = True):
    """The four explained outputs on the patch core, `[B, 4, core, core]` float32: the
    member's median and residual scale σ, and its P(UTCI > 32 °C), P(> 38 °C)."""
    import torch

    device_type = batch["static"].device.type
    with torch.autocast(
        device_type, dtype=torch.bfloat16, enabled=autocast and device_type == "cuda"
    ):
        out = model(batch)
    p = out["median"].shape[-1]
    c = slice((p - core) // 2, (p + core) // 2)
    mu, sigma = out["median"][:, 0, c, c].float(), out["sigma"][:, 0, c, c].float()
    return torch.stack([mu, sigma, survival(mu, sigma, 32.0), survival(mu, sigma, 38.0)], dim=1)


def attribute_patch(model, survival, sample, references, groups, n_pairs, seed, core=128):
    """Group Shapley values of one patch, `[groups, 4 outputs, core, core]` (ADR 0019 §17):
    `n_pairs` antithetic pairs of orderings, pair k against `references[k]` (each a batch
    of one on the model's device). Seeded by `seed` alone, so every member sees the same
    orderings and references."""
    import torch

    rng = np.random.default_rng(seed)
    orderings = antithetic_orderings(len(groups), n_pairs, rng)

    def value(coalitions, ref):
        with torch.no_grad():
            composite = compose(sample, references[ref], coalitions, groups)
            return emulator_outputs(model, composite, survival, core)

    return group_shapley(value, len(groups), orderings)


YEARS = (2022, 2023)  # ADR 0017's test years: training cities `test`, held-out `held_out`


def attribution_sample(
    paths, require_uhi, per_hour, seed=0, cities=None, max_patches=None, workers=8
):
    """The patches of the study (ADR 0019 §18), loaded once: `[(stage, index, sample)]`,
    `per_hour` per city and UTC hour of ADR 0017's evaluation sample, training cities on the
    `test` stage and held-out cities on `held_out`, 2022-23. `cities` and `max_patches`
    (per stage) narrow a development run."""
    from torch.utils.data import DataLoader, Subset

    from src.era5land.evaluation import EvaluationDataset
    from src.era5land.sampling import stage_split, store_city

    out = []
    for stage in ("test", "held_out"):
        split = stage_split(stage, years=list(YEARS))
        if cities:
            wanted = {store_city(c) for c in cities}
            keep = [c for c in split.cities if c in wanted]
            if not keep:
                continue
            split = stage_split(stage, cities=keep, years=list(YEARS))
        ds = EvaluationDataset(
            paths.root, split, require_uhi=require_uhi, shadow_root=paths.shadows
        )
        idx = select_patches(
            [c.name for c in ds.cities], [c.hours.times for c in ds.cities], ds.k, per_hour, seed
        )
        if max_patches:
            idx = idx[:max_patches]
        loader = DataLoader(
            Subset(ds, idx),
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="forkserver" if workers else None,
        )
        out += [(stage, i, sample) for i, sample in zip(idx, loader)]
    return out


def stratum_of(sample) -> str:
    """`daytime` when the conditioning's sun (placed at t − 30 min, as GLIDE-SOL places
    it) is above the horizon, else `night` (ADR 0017's primary stratum)."""
    from src.era5land.forcing import conditioning_names

    sun_now = conditioning_names().index("sun_elevation_+0h")
    return "daytime" if float(sample["conditioning"][sun_now]) > 0 else "night"


def reference_draws(j: int, strata: list, n: int, key) -> list:
    """`n` references for patch `j`: other patches of its stratum (ADR 0019 §17), drawn
    without replacement (with, if the stratum holds fewer) from a generator keyed by
    `key`, so every member and every method draws the same ones for the same key."""
    pool = [q for q, s in enumerate(strata) if s == strata[j] and q != j]
    if not pool:
        raise ValueError(f"patch {j}: no other patch in stratum {strata[j]}")
    rng = np.random.default_rng(key)
    return rng.choice(pool, n, replace=len(pool) < n).tolist()


def patch_key(seed: int, stage: str, index: int) -> tuple:
    """The generator key of one patch of the study: its orderings and references depend on
    it alone, so every member and every method draws the same ones."""
    return (seed, 1 if stage == "held_out" else 0, index)


def input_batch(sample: dict, device) -> dict:
    """A sample's model inputs as a batch of one on `device`."""
    import torch

    return {k: torch.as_tensor(sample[k])[None].to(device) for k in _INPUT_KEYS}


# What a resumed run must share with the shards already written (`attribute_inputs.py`).
RUN_IDENTITY = (
    "checkpoint_sha256",
    "expectations_tag",
    "groups",
    "outputs",
    "core",
    "patch",
    "n_patches",
    "selection",
)


ABLATION_MARGIN = 0.03  # ADR 0019 §22: above the hardware gap measured in #56 (+1.2-3.5 %)


def ablation_verdicts(mae: dict, control: str, margin: float = ABLATION_MARGIN) -> dict:
    """For each ablated run, its MAE over the control's and whether the removed group is
    *needed* (the MAE worsens by more than `margin`), ADR 0019 §22."""
    base = mae[control]
    return {
        name: {"mae": value, "ratio": value / base, "needed": value / base > 1 + margin}
        for name, value in mae.items()
        if name != control
    }
