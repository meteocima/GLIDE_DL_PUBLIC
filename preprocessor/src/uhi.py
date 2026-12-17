# GLIDE-SOL's src/uhi.py, copied from GLIDE-SOL at commit
# 48228836e7b914cc97fa39008abab6ddc283a0fc, the commit of the training reference, with its
# author's agreement. Copyright (C) 2025-2026 Andrea Zonato and GLIDE-SOL contributors; derived
# in part from SOLWEIG-GPU (Kamath and Sudharsan); GNU General Public License, version 3 or
# later (preprocessor/LICENSE, preprocessor/NOTICE.md).
# Modified for GLIDE-DL v1.0 on 2026-12-16: this header added; any default path of its
# author's machines, his e-mail address in the start-up banner and his default Earth Engine
# project (set yours in EE_PROJECT_ID) replaced by placeholders (GLIDE-DL's
# scripts/build_release.py, SCRUB); no other change.
"""Nighttime urban heat island cycle shared by every GLIDE-SOL forcing path.

The forecast preprocessor and the ERA5 family both add UHI_CYCLE with these
functions, so the model sees the same diurnal profile whichever source drives it.
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def _night_sine_profile(sw_values, amp_values, night_ids,
                        *, extension_before=4,
                        extension_after=2):
    """
    Return a simple sine-shaped UHI profile:
    - starts 4h before sunset, ends 2h after sunrise
    - amplitude = nightly UHI maximum
    - zero in daytime
    - builds at most one peak per night_id group (night_id = floor(time - 12h))
    """
    sw_arr = np.asarray(sw_values, dtype=float)
    amp_arr = np.asarray(amp_values, dtype=float)
    nid_arr = np.asarray(night_ids)

    n = sw_arr.size
    out = np.zeros_like(sw_arr, dtype=float)
    if n == 0 or amp_arr.shape != sw_arr.shape or nid_arr.shape != sw_arr.shape:
        return out

    valid = np.isfinite(sw_arr) & np.isfinite(amp_arr) & np.isfinite(nid_arr)
    if not np.any(valid):
        return out

    base_night = valid & (sw_arr <= 0)
    if not np.any(base_night):
        return out

    # Build at most one contiguous sine per night_id (night_id groups a full night noon-to-noon)
    unique_nights = np.unique(nid_arr[valid])
    for nid in unique_nights:
        idx_all = np.flatnonzero(nid_arr == nid)
        if idx_all.size == 0:
            continue

        night_idx = idx_all[base_night[idx_all]]
        if night_idx.size == 0:
            continue

        # Span the whole night window (can be split across midnight) to keep a single peak
        s = int(max(0, night_idx.min() - extension_before))
        e = int(min(n, night_idx.max() + 1 + extension_after))
        tgt = np.arange(s, e, dtype=int)
        if tgt.size == 0:
            continue

        seg_amp = amp_arr[idx_all]
        seg_amp = seg_amp[np.isfinite(seg_amp)]
        if seg_amp.size == 0:
            continue
        A = float(np.mean(seg_amp))
        if A <= 0:
            continue

        x = np.linspace(0, np.pi, tgt.size)
        profile = np.maximum(np.sin(x), 0.0)
        out[tgt] = A * profile

    return out


def add_uhi_indicator(ds, RHO_CP = 1.225 * 1005.0, wind_speed_ts=None):
    """Add UHI-based metrics derived from meteo variables to the dataset."""
    UHI_SW_NIGHT_THRESHOLD = 5.0

    needed = {"SWDOWN", "T2M", "U10M"}
    if not needed <= set(ds.data_vars):
        return ds

    # Ensure incoming shortwave radiation is non-negative before further use
    ds["SWDOWN"] = ds["SWDOWN"].clip(min=0)

    sw = ds["SWDOWN"].astype(float)
    t2m = ds["T2M"].astype(float)

    # Build 10 m wind speed (or use an externally provided reference wind field)
    if wind_speed_ts is None:
        if "V10M" in ds.data_vars:
            ws10 = xr.apply_ufunc(
                np.hypot,
                ds["U10M"].astype(float),
                ds["V10M"].astype(float),
                dask="allowed",
            )
        else:
            ws10 = np.abs(ds["U10M"].astype(float))
    else:
        ws10 = wind_speed_ts.astype(float)
        if "time" in ws10.dims:
            ws10 = ws10.reindex(time=ds.time)
    ws10 = ws10.clip(min=0.5)

    night_mask = sw <= UHI_SW_NIGHT_THRESHOLD
    day_mask = ~night_mask

    # Convert SWDOWN to kinematic units and aggregate daily diagnostics
    sdown_daily = (sw / RHO_CP).resample(time="1D").mean()
    tmax_daily = t2m.resample(time="1D").max()
    tmin_daily = t2m.resample(time="1D").min()
    dtr_daily = tmax_daily - tmin_daily

    ws_night = ws10.where(night_mask)
    ws_day = ws10.where(day_mask)
    wind_night_sum = ws_night.resample(time="1D").sum(min_count=1)
    wind_day_sum = ws_day.resample(time="1D").sum(min_count=1)
    wind_night_count = ws_night.resample(time="1D").count()
    wind_day_count = ws_day.resample(time="1D").count()
    wind_count_total = wind_night_count + wind_day_count
    wind_mean_daynight = (wind_night_sum + wind_day_sum) / wind_count_total.where(wind_count_total > 0)
    wind_daily_fallback = ws10.resample(time="1D").mean()
    wind_mean_daynight = wind_mean_daynight.where(np.isfinite(wind_mean_daynight), wind_daily_fallback)
    wind_mean_daynight = wind_mean_daynight.where(
        (wind_mean_daynight >= 0.5) & np.isfinite(wind_mean_daynight), 0.5
    )

    base_num = sdown_daily * dtr_daily**3
    numerator = (base_num / wind_mean_daynight).where(np.isfinite(base_num / wind_mean_daynight), 0).clip(min=0)
    uhi_max_daily = numerator ** 0.25
    uhi_max_daily = uhi_max_daily.fillna(0)

    uhi_max_ts = uhi_max_daily.reindex(time=ds.time, method="ffill").fillna(0)
    night_id = ((ds["time"] - np.timedelta64(12, "h")).dt.floor("1D").astype("datetime64[D]").astype("int64"))
    sw_for_night = xr.where(night_mask, -1.0, sw)

    uhi_cycle = xr.apply_ufunc(
        _night_sine_profile,
        sw_for_night,
        uhi_max_ts,
        night_id,
        input_core_dims=[["time"], ["time"], ["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="allowed",
        kwargs={
            "extension_before": 4,
            "extension_after": 2,
        }
    )
    uhi_cycle = uhi_cycle.fillna(0)

    uhi_cycle = uhi_cycle.transpose("time", "lat", "lon", ...) if "lat" in uhi_cycle.dims else uhi_cycle

    uhi_cycle = uhi_cycle.rename("UHI_CYCLE")

    uhi_max_ts.attrs.update({"units": "K", "long_name": "Daily maximum urban heat island intensity"})
    uhi_cycle.attrs.update({
        "units": "K",
        "long_name": "Nighttime urban heat island intensity (asymmetric SWDOWN-based, wind-normalized)",
        "standard_name": "urban_heat_island_intensity",
    })

    ds["UHI_CYCLE"] = uhi_cycle
    return ds
