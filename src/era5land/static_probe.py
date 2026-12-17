"""The static-sensitivity probe (issue #62, exploratory and post hoc). It asks whether the
emulator's sensitivity to its static inputs grades novelty.

A member is run K times on the same patch, each time with a different spatially correlated
perturbation of a group of static channels. The spread of μ across those runs is how strongly
the member reacts to the statics at that pixel. It is read like any arm's spread: at equal
static distance from the training data, held-out cities against training cities
(`verify_protocol.py`). The distance stays that of the unperturbed statics."""

import torch


def correlated_field(shape, length: float, generator: torch.Generator) -> torch.Tensor:
    """`[..., H, W]` Gaussian noise of unit variance whose correlation between two pixels r
    apart is exp(-r² / (2 length²)): white noise filtered in Fourier space by a Gaussian of
    standard deviation length/√2 (periodic, so the field wraps at the patch edges)."""
    *lead, h, w = shape
    white = torch.randn(shape, generator=generator)
    s = length / 2**0.5
    fy = torch.fft.fftfreq(h)[:, None]
    fx = torch.fft.rfftfreq(w)[None, :]
    kernel = torch.exp(-2 * (torch.pi * s) ** 2 * (fx**2 + fy**2))
    field = torch.fft.irfft2(torch.fft.rfft2(white) * kernel, s=(h, w))
    # the filtered variance of unit white noise: the kernel's energy, per pixel
    variance = torch.fft.irfft2(kernel**2, s=(h, w))[0, 0]
    return field / variance.sqrt()


# Each group maps a quantity to the raw channels that share one field, and to the encoded
# channel whose frame σ sets the amplitude. Landuse and wall aspect are never perturbed.
WINDCOEFF = tuple(f"windcoeff_{d:03d}" for d in range(0, 360, 30))
GROUPS = {
    # Terrain: these channels do not drive shadows or the sky view factor, so the perturbed
    # input stays consistent with them.
    "terrain": {
        "hgt_minus_dem": (("hgt_minus_dem",), "hgt_minus_dem"),
        "windcoeff": (WINDCOEFF, "windcoeff_000"),
    },
    # Morphology: perturbed only where the object exists (no new building, wall or tree),
    # kept ≥ 0, so a low object can vanish (a wall at 0 also zeroes its aspect in the
    # encoder). Shadows and SVF are not recomputed, so the input is no longer consistent
    # with them: acceptable for a sensitivity probe, not for training g.
    "morphology": {
        "building_height": (("building_dsm",), "building_height"),
        "walls": (("walls",), "walls"),
        "trees": (("trees",), "trees"),
    },
}
# GLIDE-SOL floors the coefficients at 0.2 (ingestion), and buildings sit exactly there, so
# on buildings the shift is one-sided. One field and windcoeff_000's σ serve all twelve
# directions (their σ differ by 2 %, frame v2).
WINDCOEFF_FLOOR = 0.2


class StaticNoise:
    """`noise(static [B, C, H, W], generator) -> [B, C, H, W]`: the raw static batch (in
    `load_statics` order) with each quantity of `group` shifted by amplitude · σ · field,
    σ the frame's for that quantity, one `correlated_field` per quantity and sample. The
    input is not modified."""

    def __init__(self, frame, group: str, amplitude: float, length: float):
        if group not in GROUPS:
            raise ValueError(f"unknown group {group!r}: one of {sorted(GROUPS)}")
        self.group, self.amplitude, self.length = group, amplitude, length
        raw = {n: i for i, n in enumerate(frame.raw_static_names)}
        encoded = {n: i for i, n in enumerate(frame.static_names)}
        self._raw = raw
        self._quantities = [
            ([raw[c] for c in channels], float(frame.static_std[encoded[scale]]), name)
            for name, (channels, scale) in GROUPS[group].items()
        ]

    def __call__(self, static: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        out = static.clone()
        b, _, h, w = static.shape
        for channels, sigma, name in self._quantities:
            shift = self.amplitude * sigma * correlated_field((b, h, w), self.length, generator)
            shift = shift.to(static)
            for c in channels:
                out[:, c] = self._shifted(name, static, c, shift)
        return out

    def _shifted(self, name, static, c, shift):
        x = static[:, c]
        if name == "building_height":
            dem = static[:, self._raw["dem"]]
            height = x - dem
            return dem + torch.where(height > 0, (height + shift).clamp_min(0.0), height)
        if name in ("walls", "trees"):
            return torch.where(x > 0, (x + shift).clamp_min(0.0), x)
        if name == "windcoeff":
            return (x + shift).clamp_min(WINDCOEFF_FLOOR)
        return x + shift


def static_probe_samples(model, batch: dict, noise: StaticNoise, n: int, generator) -> dict:
    """`n` forward passes of a deterministic `model`, each on the batch with its statics
    perturbed by `noise`, stacked on a leading axis like `emulator.predictive_samples`
    (`nu` once per sample, so the samples read as the members of a mixture). The batch is
    not modified. The noise is drawn on the CPU from `generator`, so a run is reproducible
    whatever the device."""
    outs = []
    for _ in range(n):
        static = noise(batch["static"].cpu(), generator).to(batch["static"].device)
        outs.append(model({**batch, "static": static}))
    return {k: torch.stack([o[k] for o in outs]) for k in ("median", "sigma", "nu")}
