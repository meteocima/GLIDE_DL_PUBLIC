"""The frozen input frame of the emulator (ADR 0005, extended by ADR 0013 and 0016).

One set of statistics, fitted once on the training cities and shipped with the
checkpoint, standardizes every scaled input in training, evaluation and inference;
no input is ever standardized per city.

Static channels first go through `static_features`: the building DSM becomes the
building height above ground (the DSM is absolute and includes the terrain, 181-1,245 m
at Trento, so standardized across cities it would flatten the few metres that separate
a street from a roof), and the wall aspect becomes (sin, cos), zero where there is no
wall (it is circular, and 0 means "no wall" there). One-hot and sine/cosine channels
pass through unscaled; everything else is z-scored. Shadow codes are binary and are
not frame inputs.

Cities are pooled with weights valid pixels × hours, the sampler's (`sampling.
PatchDataset`), so the statistics describe the distribution the network is trained
on; within a city, pixels (roofs included: the statics are read everywhere) and hours
count equally. The conditioning vector gets one statistic per series, shared by every
lag of the window; a day-level term (no lag suffix) is its own series.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

PASSTHROUGH_STATIC = {
    "landuse_1", "landuse_2", "landuse_3", "landuse_4", "wall_aspect_sin", "wall_aspect_cos",
}  # fmt: skip
# series names (`_series`): a lagged series, or a day-level term
PASSTHROUGH_CONDITIONING = {
    "wind_dir_sin",
    "wind_dir_cos",
    "sun_azimuth_sin",
    "sun_azimuth_cos",
    "day_of_year_sin",
    "day_of_year_cos",
}


def static_features(stack: np.ndarray, names: list) -> tuple:
    """The static channels the network sees, before scaling, and their names. `stack`
    is one city's (or patch's) `[C, H, W]` in `names` order."""
    stack = np.asarray(stack, dtype="float32")
    if stack.ndim != 3 or stack.shape[0] != len(names):
        raise ValueError(f"expected a [{len(names)}, H, W] static stack, got {stack.shape}")
    x = dict(zip(names, stack))
    out, out_names = [], []
    for name in names:
        if name == "building_dsm":
            height = x["building_dsm"] - x["dem"]
            # Measured: DSM >= DEM at every pixel of every reference city.
            if (height < -1e-3).any():
                raise ValueError("building DSM below the DEM: building height is undefined")
            out.append(np.maximum(height, 0.0))
            out_names.append("building_height")
        elif name == "wall_aspect":
            wall = x["walls"] > 0
            angle = np.radians(x["wall_aspect"])
            out += [np.where(wall, np.sin(angle), 0.0), np.where(wall, np.cos(angle), 0.0)]
            out_names += ["wall_aspect_sin", "wall_aspect_cos"]
        elif name == "dem":
            # Read for the building height only: as a channel it identifies a city
            # more than it describes a pixel (ADR 0018).
            continue
        else:
            out.append(x[name])
            out_names.append(name)
    return np.stack(out).astype("float32"), out_names


_LAG = re.compile(r"_[+-]\d+h$")


def _series(name: str) -> str:
    """`t2m_c_-3h` -> `t2m_c`: the series a conditioning entry belongs to. An entry with
    no lag suffix (a day-level term) is its own series."""
    return _LAG.sub("", name)


@dataclass
class Frame:
    raw_static_names: list  # what `encode_static` accepts, in `load_statics` order
    static_names: list  # what it returns
    static_mean: np.ndarray
    static_std: np.ndarray
    conditioning_names: list
    conditioning_mean: np.ndarray
    conditioning_std: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        # A frame fitted under other encoding rules (before ADR 0018 it standardized
        # `dem` too) would misalign every channel after the first difference.
        n = len(self.raw_static_names)
        _, expected = static_features(np.zeros((n, 1, 1), dtype="float32"), self.raw_static_names)
        if list(self.static_names) != expected:
            raise ValueError(
                f"the frame's static channels {list(self.static_names)} are not the ones the "
                f"encoder emits {expected}: refit the frame (scripts/fit_era5land_frame.py)"
            )

    def encode_static(self, stack: np.ndarray, names: list = None) -> np.ndarray:
        if names is not None and list(names) != self.raw_static_names:
            raise ValueError("static channels are not in the frame's channel order")
        feats, _ = static_features(stack, self.raw_static_names)
        mean, std = self.static_mean[:, None, None], self.static_std[:, None, None]
        return ((feats - mean) / std).astype("float32")

    def require_conditioning(self, names: list) -> None:
        """Refuse a conditioning vector whose entries are not the ones the frame was fitted
        on, in the same order."""
        if list(names) != list(self.conditioning_names):
            raise ValueError(
                "the conditioning vector does not match the frame's: refit the frame "
                "(scripts/fit_era5land_frame.py) after changing the window or its entries"
            )

    def encode_conditioning(self, vector: np.ndarray) -> np.ndarray:
        return ((vector - self.conditioning_mean) / self.conditioning_std).astype("float32")

    def to_dict(self) -> dict:
        """Plain values, for a checkpoint's hyperparameters."""
        return {
            "raw_static_names": list(self.raw_static_names),
            "static_names": list(self.static_names),
            "static_mean": [float(v) for v in self.static_mean],
            "static_std": [float(v) for v in self.static_std],
            "conditioning_names": list(self.conditioning_names),
            "conditioning_mean": [float(v) for v in self.conditioning_mean],
            "conditioning_std": [float(v) for v in self.conditioning_std],
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Frame":
        arrays = ("static_mean", "static_std", "conditioning_mean", "conditioning_std")
        return cls(**{k: np.asarray(v) if k in arrays else v for k, v in d.items()})

    def save(self, path: Path, provenance: dict = None) -> None:
        def channels(names, mean, std):
            return [
                {"name": n, "mean": float(m), "std": float(s)} for n, m, s in zip(names, mean, std)
            ]

        doc = {
            "_description": (
                "Frozen input frame of the ERA5-Land emulator (src/era5land/frame.py; ADR 0005, "
                "0013, 0016). Unscaled channels carry mean 0, std 1."
            ),
            "provenance": {**self.provenance, **(provenance or {})},
            "raw_static_names": list(self.raw_static_names),
            "static": channels(self.static_names, self.static_mean, self.static_std),
            "conditioning": channels(
                self.conditioning_names, self.conditioning_mean, self.conditioning_std
            ),
        }
        Path(path).write_text(yaml.safe_dump(doc, sort_keys=False))

    @classmethod
    def load(cls, path: Path) -> "Frame":
        doc = yaml.safe_load(Path(path).read_text())
        st, co = doc["static"], doc["conditioning"]
        return cls(
            raw_static_names=doc["raw_static_names"],
            static_names=[c["name"] for c in st],
            static_mean=np.array([c["mean"] for c in st]),
            static_std=np.array([c["std"] for c in st]),
            conditioning_names=[c["name"] for c in co],
            conditioning_mean=np.array([c["mean"] for c in co]),
            conditioning_std=np.array([c["std"] for c in co]),
            provenance=doc.get("provenance", {}),
        )


def _pool(moments, weights):
    """Mean and std of the mixture whose components have these (mean, mean of squares)."""
    w = np.asarray(weights, dtype="float64") / np.sum(weights)
    mean = sum(wi * m for wi, (m, _) in zip(w, moments))
    square = sum(wi * q for wi, (_, q) in zip(w, moments))
    return mean, np.sqrt(np.maximum(square - mean**2, 0.0))


def fit_frame(cities: list, raw_static_names: list, conditioning_names: list, spatial_stride=4):
    """Fit the frame. Each city is a dict: `static` (`load_statics` stack), `conditioning`
    (`[hours, M]`, the vectors of its training hours), `valid_pixels`, `hours`."""
    weights = [c["valid_pixels"] * c["hours"] for c in cities]

    static_moments, static_names = [], None
    for c in cities:
        feats, static_names = static_features(
            c["static"][:, ::spatial_stride, ::spatial_stride], raw_static_names
        )
        f = feats.reshape(len(static_names), -1).astype("float64")
        static_moments.append((f.mean(axis=1), (f**2).mean(axis=1)))
    s_mean, s_std = _pool(static_moments, weights)
    scaled = np.array([n not in PASSTHROUGH_STATIC for n in static_names])

    series = [_series(n) for n in conditioning_names]
    keys = sorted(set(series))
    cond_moments = []
    for c in cities:
        v = np.asarray(c["conditioning"], dtype="float64")
        per_series = {k: v[:, [s == k for s in series]] for k in keys}
        cond_moments.append(
            (
                np.array([per_series[k].mean() for k in keys]),
                np.array([(per_series[k] ** 2).mean() for k in keys]),
            )
        )
    k_mean, k_std = _pool(cond_moments, weights)
    c_mean = np.array([k_mean[keys.index(s)] for s in series])
    c_std = np.array([k_std[keys.index(s)] for s in series])
    c_scaled = np.array([s not in PASSTHROUGH_CONDITIONING for s in series])

    for names, std, mask in ((static_names, s_std, scaled), (conditioning_names, c_std, c_scaled)):
        constant = [n for n, s, m in zip(names, std, mask) if m and not s > 1e-6]
        if constant:
            raise ValueError(f"constant scaled channels cannot be standardized: {constant}")
    return Frame(
        raw_static_names=list(raw_static_names),
        static_names=static_names,
        static_mean=np.where(scaled, s_mean, 0.0),
        static_std=np.where(scaled, s_std, 1.0),
        conditioning_names=list(conditioning_names),
        conditioning_mean=np.where(c_scaled, c_mean, 0.0),
        conditioning_std=np.where(c_scaled, c_std, 1.0),
    )


class FrameEncoder(torch.nn.Module):
    """The frame on the model side: `Frame.encode_static` and `encode_conditioning` in
    torch, batched, with the statistics as buffers so they are saved in the checkpoint
    (ADR 0005). Takes the sampler's raw arrays: `static` `[B, C, H, W]` in `load_statics`
    order and `conditioning` `[B, M]`."""

    def __init__(self, frame: Frame):
        super().__init__()
        self.frame_static_names = list(frame.raw_static_names)
        index = {n: i for i, n in enumerate(self.frame_static_names)}
        self._index = index
        self.register_buffer("static_mean", torch.tensor(frame.static_mean, dtype=torch.float32))
        self.register_buffer("static_std", torch.tensor(frame.static_std, dtype=torch.float32))
        self.register_buffer(
            "conditioning_mean", torch.tensor(frame.conditioning_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "conditioning_std", torch.tensor(frame.conditioning_std, dtype=torch.float32)
        )

    def forward(self, static: torch.Tensor, conditioning: torch.Tensor) -> tuple:
        x = {n: static[:, i] for n, i in self._index.items()}
        channels = []
        for name in self.frame_static_names:
            if name == "building_dsm":
                # `static_features` raises on DSM < DEM, measured never to occur; here
                # (per batch, on the GPU) the same height is clamped instead.
                channels.append((x["building_dsm"] - x["dem"]).clamp_min(0.0))
            elif name == "wall_aspect":
                wall = x["walls"] > 0
                angle = torch.deg2rad(x["wall_aspect"])
                zero = torch.zeros_like(angle)
                channels += [
                    torch.where(wall, angle.sin(), zero),
                    torch.where(wall, angle.cos(), zero),
                ]
            elif name == "dem":
                continue  # read for the building height only (ADR 0018)
            else:
                channels.append(x[name])
        feats = torch.stack(channels, dim=1)
        feats = (feats - self.static_mean[None, :, None, None]) / self.static_std[
            None, :, None, None
        ]
        cond = (conditioning - self.conditioning_mean) / self.conditioning_std
        return feats, cond
