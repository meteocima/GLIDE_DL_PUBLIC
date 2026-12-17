"""The forecast cycles the reference's author runs with the aligned chain (ADR 0014, 0018).

Each test builds a minimal cycle tree laid out like UTCI_FORECAST_GLIDESOL_PRIVATE:
data/{City}_for_solweig/MET_{City}_{period}.nc, the solver's metfiles beside it, and
runs/{City}/{period}/ with complete.json and the daily UTCI GeoTIFFs.
"""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

from src.era5land.forecast_cycles import (
    AGREED_CYCLES,
    CycleCheck,
    check_cycle,
    overlapping_cycles,
    qualifying_cities,
)

COMMIT = "48228836e7b914cc97fa39008abab6ddc283a0fc"
FORECAST_COMMIT = "7cb812ad18155226017d3bb04ee4431ed7509b23"  # FORECAST_UTCI, MET built
ALIGNED = "mean of t-1h and t, matching hour-ending radiation"


def period(start):
    end = start + timedelta(hours=48)
    return f"{start:%Y_%m_%d_%H}__{end:%Y_%m_%d_%H}"


def wrf_cycle_file(issue_time):
    return f"<forecast archive>/data/rg_wrfita_d03-{issue_time:%Y%m%d%H%M}_1200UTC.nc"


def write_met(path, start, seed, split=False, **attrs):
    times = pd.date_range(start, periods=49, freq="h")
    rng = np.random.default_rng(seed)
    shape = (49, 2, 2)
    ds = xr.Dataset(
        {
            "T2": (("time", "lat", "lon"), 290 + 8 * rng.random(shape)),
            "SWDOWN": (("time", "lat", "lon"), 900 * rng.random(shape)),
            "U10": (("time", "lat", "lon"), 6 * rng.random(shape) - 3),
            "V10": (("time", "lat", "lon"), 6 * rng.random(shape) - 3),
        },
        coords={"time": times, "lat": [40.0, 40.1], "lon": [14.0, 14.1]},
        attrs={
            "stitched_previous_cycle": wrf_cycle_file(start - timedelta(days=1)),
            "instantaneous_fields_time": ALIGNED,
            "run_start_utc": f"{times[0]:%Y-%m-%dT%H:%M:%SZ}",
            "run_end_utc": f"{times[-1]:%Y-%m-%dT%H:%M:%SZ}",
            **attrs,
        },
    )
    if split:  # the operational chain's fixed 20 % diffuse
        ds["SWDIFF"] = 0.2 * ds.SWDOWN
        ds["SWDIR"] = 0.8 * ds.SWDOWN
    ds.attrs = {k: v for k, v in ds.attrs.items() if v is not None}
    ds.to_netcdf(path)
    return ds


def write_metfile(path, met, cell=(0, 0)):
    """A solver metfile: one row per hour from one MET cell (Td is the air temperature in °C)."""
    t = pd.DatetimeIndex(met.time.values)
    i, j = cell
    rows = pd.DataFrame(
        {
            "iy": t.year,
            "id": t.dayofyear,
            "it": t.hour,
            "imin": 0,
            "Wind": np.hypot(met.U10.values[:, i, j], met.V10.values[:, i, j]),
            "Td": met.T2.values[:, i, j] - 273.15,
            "Kdn": met.SWDOWN.values[:, i, j],
        }
    )
    rows.to_csv(path, sep=" ", index=False)


def write_utci_days(run_dir, start, size=4):
    stamps = pd.date_range(start, periods=49, freq="h")
    for day, hours in pd.Series(stamps).groupby(stamps.date):
        profile = dict(driver="GTiff", width=size, height=size, count=len(hours), dtype="float32",
                       crs="EPSG:32633", transform=from_origin(0, 6, 3, 3))  # fmt: skip
        with rasterio.open(run_dir / f"UTCI_{day:%Y%m%d}.tif", "w", **profile) as dst:
            dst.write(np.full((len(hours), size, size), 30.0, dtype="float32"))
            for b, h in enumerate(hours, start=1):
                dst.set_band_description(b, f"{h:%Y-%m-%d %H}:00:00 UTC")


def write_dsm(data, size=4):
    """The city's Building_DSM.tif, whose shape is the domain GLIDE-SOL tiles."""
    profile = dict(driver="GTiff", width=size, height=size, count=1, dtype="float32",
                   crs="EPSG:32633", transform=from_origin(0, 3 * size, 3, 3))  # fmt: skip
    with rasterio.open(data / "Building_DSM.tif", "w", **profile) as dst:
        dst.write(np.full((1, size, size), 10.0, dtype="float32"))


def write_split(metfiles, met, row_edges, col_edges):
    """Replace a cycle's metfiles by the tiles between these edges (both ends included)."""
    for f in metfiles.iterdir():
        f.unlink()
    for r0, r1 in zip(row_edges, row_edges[1:]):
        for c0, c1 in zip(col_edges, col_edges[1:]):
            write_metfile(metfiles / f"metfile_{r0}_{r1}_{c0}_{c1}.txt", met)


def make_cycle(root, city="Napoli", start=datetime(2026, 9, 3, 12), seed=0, commit=COMMIT, **met):
    label = period(start)
    data = root / "data" / f"{city}_for_solweig"
    metfiles = data / f"metfiles_{city}_{label}_{label}"
    run = root / "runs" / city / label
    for d in (data, metfiles, run):
        d.mkdir(parents=True, exist_ok=True)
    met = write_met(data / f"MET_{city}_{label}.nc", start, seed, **met)
    write_dsm(data)
    # 16 tiles of 1 px partitioning the 4 x 4 domain, as the training chain's 4 x 4 split
    for r in range(4):
        for c in range(4):
            write_metfile(metfiles / f"metfile_{r}_{r + 1}_{c}_{c + 1}.txt", met, (r % 2, c % 2))
    write_utci_days(run, start)
    (run / "complete.json").write_text(
        json.dumps(
            {
                "glide_sol_commit": commit,
                "glide_sol_dirty": False,
                "forecast_utci_commit": FORECAST_COMMIT,
            }
        )  # fmt: skip
    )
    return label


def test_a_cycle_run_with_the_aligned_chain_passes(tmp_path):
    make_cycle(tmp_path)

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert check.ok, check.problems


def test_metfiles_holding_another_cycles_forcing_are_caught(tmp_path):
    # Napoli 2026-10-15: five cycles were solved on the 09-05 cycle's metfiles.
    label = make_cycle(tmp_path, start=datetime(2026, 9, 3, 12), seed=0)
    make_cycle(tmp_path, start=datetime(2026, 9, 5, 12), seed=1)
    data = tmp_path / "data" / "Napoli_for_solweig"
    other = xr.load_dataset(data / f"MET_Napoli_{period(datetime(2026, 9, 5, 12))}.nc")
    write_metfile(data / f"metfiles_Napoli_{label}_{label}" / "metfile_0_1_0_1.txt", other)

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert not check.ok
    assert any("metfile_0_1_0_1" in p for p in check.problems), check.problems


def test_a_met_whose_wind_is_not_the_one_the_solver_read_is_refused(tmp_path):
    """2026-11-17: the archive's METs were rewritten with a corrected wind after the runs,
    T2 and SW unchanged, so the solver's metfiles carry the old wind
    (`docs/research/forecast_met_rewrite_20261117/`): the target is not this MET's."""
    make_cycle(tmp_path)
    data = tmp_path / "data" / "Napoli_for_solweig"
    path = data / f"MET_Napoli_{period(datetime(2026, 9, 3, 12))}.nc"
    met = xr.load_dataset(path)
    met["U10"] = met.U10 * 1.3
    met.to_netcdf(path)

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("wind" in p for p in check.problems), check.problems


@pytest.mark.parametrize(
    "defect, met, reason",
    [
        ("no previous cycle", {"stitched_previous_cycle": None}, "stitched"),
        ("instantaneous fields", {"instantaneous_fields_time": None}, "t-1h"),
        ("fixed diffuse split", {"split": True}, "SWDIFF"),
    ],
)
def test_a_met_not_built_by_the_aligned_chain_is_refused(tmp_path, defect, met, reason):
    make_cycle(tmp_path, **met)

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert not check.ok, defect
    assert any(reason in p for p in check.problems), check.problems


@pytest.mark.parametrize(
    "defect, marker, reason",
    [
        ("another commit", {"glide_sol_commit": "07117d2164", "glide_sol_dirty": False}, "commit"),
        ("uncommitted changes", {"glide_sol_commit": COMMIT, "glide_sol_dirty": True}, "dirty"),
        ("never completed", None, "complete.json"),
    ],
)
def test_a_cycle_not_solved_by_the_training_chain_is_refused(tmp_path, defect, marker, reason):
    label = make_cycle(tmp_path)
    done = tmp_path / "runs" / "Napoli" / label / "complete.json"
    if marker is None:
        done.unlink()
    else:
        done.write_text(json.dumps(marker))

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert not check.ok, defect
    assert any(reason in p for p in check.problems), check.problems


@pytest.mark.parametrize("defect", ["another cycle's days", "a day missing"])
def test_outputs_that_do_not_cover_the_cycles_hours_are_caught(tmp_path, defect):
    label = make_cycle(tmp_path)
    run = tmp_path / "runs" / "Napoli" / label
    if defect == "another cycle's days":  # Napoli's directories held UTCI_20260905..07
        for f in run.glob("UTCI_*.tif"):
            f.unlink()
        write_utci_days(run, datetime(2026, 9, 5, 12))
    else:
        (run / "UTCI_20260904.tif").unlink()

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert not check.ok, defect
    assert any("UTCI" in p for p in check.problems), check.problems


def test_a_cycle_never_run_is_reported_missing_not_raised(tmp_path):
    make_cycle(tmp_path, start=datetime(2026, 9, 3, 12))

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 1, 12), expected_commit=COMMIT)

    assert not check.ok
    assert any("missing" in p for p in check.problems), check.problems


AGREED = [datetime(2026, m, d, 12) for m, d in ((8, 4), (8, 8), (8, 11), (8, 28), (9, 1))]


def test_a_city_qualifies_only_with_every_agreed_cycle_clean():
    # ADR 0018: the five cycles agreed on 2026-10-26, at least five aligned and checked.
    def result(city, cycle, ok=True):
        return CycleCheck(city, cycle, [] if ok else ["something wrong"])

    checks = [result("Milano", c) for c in AGREED]
    checks += [result("Bari", c, ok=c != AGREED[2]) for c in AGREED]
    checks += [result("Firenze", c, ok=c != AGREED[0]) for c in AGREED]
    checks += [result("Firenze", datetime(2026, 9, 5, 12))]  # passes, but was never agreed

    assert qualifying_cities(checks, AGREED, min_cycles=5)["new_city"] == ["Milano"]


@pytest.mark.parametrize(
    "patch, ok",
    [
        ("glide_sol_48228836e7_f8569a3a4f18.patch", True),
        ("glide_sol_48228836e7_0123456789ab.patch", False),
    ],
)
def test_a_dirty_tree_passes_only_with_a_patch_read_and_judged_physics_neutral(tmp_path, patch, ok):
    # 2026-10-26: 48228836 + f8569a3a4f18, which only makes the solver read the forcing file
    # it was given (the fix of the Napoli/Roma metfile swap). Any other patch still fails.
    label = make_cycle(tmp_path)
    done = tmp_path / "runs" / "Napoli" / label / "complete.json"
    record = json.loads(done.read_text())
    done.write_text(
        json.dumps(record | {"glide_sol_dirty": True, "glide_sol_patch": f"/logs/{patch}"})
    )

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert check.ok is ok, check.problems


def test_a_met_stitched_to_a_cycle_other_than_the_day_before_is_refused(tmp_path):
    make_cycle(tmp_path, stitched_previous_cycle=wrf_cycle_file(datetime(2026, 9, 1, 12)))

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("2026-09-02" in p for p in check.problems), check.problems


def test_a_cycle_without_metfiles_is_refused(tmp_path):
    label = make_cycle(tmp_path)
    for f in (
        tmp_path / "data" / "Napoli_for_solweig" / f"metfiles_Napoli_{label}_{label}"
    ).iterdir():
        f.unlink()

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("no metfile" in p for p in check.problems), check.problems


def test_metfiles_that_do_not_partition_the_domain_are_refused(tmp_path):
    label = make_cycle(tmp_path)
    (tmp_path / "data" / "Napoli_for_solweig" / f"metfiles_Napoli_{label}_{label}"
     / "metfile_3_4_3_4.txt").unlink()  # fmt: skip

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("partition" in p for p in check.problems), check.problems


def test_a_met_built_by_another_forecast_chain_commit_is_refused(tmp_path):
    label = make_cycle(tmp_path)
    done = tmp_path / "runs" / "Napoli" / label / "complete.json"
    record = json.loads(done.read_text()) | {"forecast_utci_commit": "f582b1c0" + "0" * 32}
    done.write_text(json.dumps(record))

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("FORECAST_UTCI" in p for p in check.problems), check.problems


def test_a_full_commit_matching_only_in_its_first_seven_characters_is_refused(tmp_path):
    make_cycle(tmp_path, commit="4822883" + "0" * 33)

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("solver commit" in p for p in check.problems), check.problems


def test_reference_cities_qualify_for_the_forcing_axis_and_the_others_for_the_new_city_axis():
    # ADR 0017 forcing axis: the training and held-out cities; ADR 0018: every other city.
    # The forecast store spells Venezia-Mestre as "Venezia".
    checks = [
        CycleCheck(city, c) for city in ("Napoli", "Venezia", "Torino", "Milano") for c in AGREED
    ]
    checks += [CycleCheck("Bari", c, ["something wrong"]) for c in AGREED]

    assert qualifying_cities(checks, AGREED, min_cycles=5) == {
        "forcing": ["Napoli", "Torino", "Venezia"],
        "new_city": ["Milano"],
    }


def test_a_run_split_into_fewer_tiles_than_the_training_chain_is_refused(tmp_path):
    # The training chain cuts this 4 x 4 domain into 16 tiles; a 2 x 2 split covers it too,
    # with other seams.
    label = make_cycle(tmp_path)
    metfiles = tmp_path / "data" / "Napoli_for_solweig" / f"metfiles_Napoli_{label}_{label}"
    met = xr.load_dataset(tmp_path / "data" / "Napoli_for_solweig" / f"MET_Napoli_{label}.nc")
    write_split(metfiles, met, [0, 2, 4], [0, 2, 4])  # a 2 x 2 split covering the whole domain

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("cuts" in p for p in check.problems), check.problems


def test_a_city_sharing_only_a_first_name_with_a_reference_city_is_a_new_city():
    checks = [CycleCheck("Venezia-Lido", c) for c in AGREED]

    assert qualifying_cities(checks, AGREED, min_cycles=5)["new_city"] == ["Venezia-Lido"]


def test_sixteen_tiles_cut_otherwise_than_the_training_chain_are_refused(tmp_path):
    # GLIDE-SOL cuts an 8 x 8 domain into 4 x 4 tiles; 2 x 8 is also 16 tiles, other seams.
    label = make_cycle(tmp_path)
    run = tmp_path / "runs" / "Napoli" / label
    for f in run.glob("UTCI_*.tif"):
        f.unlink()
    write_utci_days(run, datetime(2026, 9, 3, 12), size=8)
    data = tmp_path / "data" / "Napoli_for_solweig"
    write_dsm(data, size=8)
    metfiles = data / f"metfiles_Napoli_{label}_{label}"
    met = xr.load_dataset(data / f"MET_Napoli_{label}.nc")
    write_split(metfiles, met, [0, 4, 8], list(range(9)))  # 2 x 8

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("cuts" in p for p in check.problems), check.problems


def test_a_cycle_without_outputs_is_still_checked_for_its_tile_cuts(tmp_path):
    label = make_cycle(tmp_path)
    for f in (tmp_path / "runs" / "Napoli" / label).glob("UTCI_*.tif"):
        f.unlink()
    data = tmp_path / "data" / "Napoli_for_solweig"
    metfiles = data / f"metfiles_Napoli_{label}_{label}"
    met = xr.load_dataset(data / f"MET_Napoli_{label}.nc")
    write_split(metfiles, met, [0, 2, 4], [0, 2, 4])  # 2 x 2 where the chain cuts 4 x 4

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("cuts" in p for p in check.problems), check.problems


def test_a_cycle_whose_city_has_no_dsm_is_refused(tmp_path):
    make_cycle(tmp_path)
    (tmp_path / "data" / "Napoli_for_solweig" / "Building_DSM.tif").unlink()

    check = check_cycle(tmp_path, "Napoli", datetime(2026, 9, 3, 12), expected_commit=COMMIT)

    assert any("Building_DSM.tif: missing" in p for p in check.problems), check.problems


def test_cycles_whose_leads_reach_a_common_utc_date_overlap():
    """Issue #60: `CityDays` keys days by UTC date, so cycles whose 0..48 h leads touch one
    date add into one bootstrap block; the daily development cycles do."""
    cycles = [datetime(2026, 9, d, 12) for d in (3, 4, 5)]
    assert overlapping_cycles(cycles) == [
        (cycles[0], cycles[1], ["2026-09-04", "2026-09-05"]),
        (cycles[0], cycles[2], ["2026-09-05"]),
        (cycles[1], cycles[2], ["2026-09-05", "2026-09-06"]),
    ]


def test_cycles_sharing_a_date_but_no_hour_overlap():
    """The block is the date, not the hour: 08-08 12 UTC ends at 08-10 12 UTC, and a cycle
    issued at 08-10 18 UTC starts on that date."""
    early, late = datetime(2026, 8, 8, 12), datetime(2026, 8, 10, 18)
    assert overlapping_cycles([late, early]) == [(early, late, ["2026-08-10"])]


def test_the_agreed_cycles_do_not_overlap():
    """The confirmatory run as registered is not affected (issue #60)."""
    assert overlapping_cycles(AGREED_CYCLES) == []


def test_a_cycle_does_not_overlap_itself():
    """A single cycle, even if its issue time is passed twice, has no pair."""
    cycle = datetime(2026, 8, 7, 12)
    assert overlapping_cycles([cycle, cycle]) == []


def test_the_agreed_cycles_are_the_five_of_the_protocol_and_2026_09_06():
    """ADR 0017, amendment of 2026-12-01: 2026-08-04 re-run, 2026-09-06 added as a margin."""
    assert AGREED_CYCLES == [
        datetime(2026, m, d, 12) for m, d in ((8, 4), (8, 8), (8, 11), (8, 28), (9, 1), (9, 6))
    ]


def rewrite_met(root, city, start, scale, table_scale=None):
    """The MET rewritten as on 2026-11-17: U10_ORIGINAL = the run's wind / s, U10 a potential
    wind; the row of s in the forecast root's `wind_tables/wind_scale_26oct.csv`."""
    path = root / "data" / f"{city}_for_solweig" / f"MET_{city}_{period(start)}.nc"
    met = xr.load_dataset(path)
    for c in ("U10", "V10"):
        met[f"{c}_ORIGINAL"] = met[c] / scale
        met[c] = met[c] * 0.8  # the potential wind: not what the solver read
    met.to_netcdf(path)
    table = root / "wind_tables" / "wind_scale_26oct.csv"
    table.parent.mkdir(exist_ok=True)
    if table_scale is not None:
        table.write_text(f"city,period,scale_26oct\n{city},{period(start)},{table_scale}\n")
        (table.parent / "wind_scale_20260803.csv").write_text("city,period,scale_26oct\n")


def test_a_rewritten_met_is_checked_with_s_times_its_original_wind(tmp_path):
    """ADR 0017, amendment of 2026-12-01: the run's wind is s x U10_ORIGINAL."""
    start = datetime(2026, 9, 3, 12)
    make_cycle(tmp_path, start=start)
    rewrite_met(tmp_path, "Napoli", start, scale=1.5, table_scale=1.5)
    check = check_cycle(tmp_path, "Napoli", start, expected_commit=COMMIT)
    assert check.problems == []


def test_a_rewritten_met_with_another_s_in_the_table_is_refused(tmp_path):
    start = datetime(2026, 9, 3, 12)
    make_cycle(tmp_path, start=start)
    rewrite_met(tmp_path, "Napoli", start, scale=1.5, table_scale=1.3)
    check = check_cycle(tmp_path, "Napoli", start, expected_commit=COMMIT)
    assert any("another wind" in p for p in check.problems), check.problems


def test_a_rewritten_met_without_its_s_is_refused(tmp_path):
    start = datetime(2026, 9, 3, 12)
    make_cycle(tmp_path, start=start)
    rewrite_met(tmp_path, "Napoli", start, scale=1.5)  # no table at all
    check = check_cycle(tmp_path, "Napoli", start, expected_commit=COMMIT)
    assert any("wind scale" in p for p in check.problems), check.problems


def test_s_of_a_met_may_come_from_the_second_table_of_the_author():
    """The 2026-08-03 METs' s is in `wind_scale_20260803.csv`, not in the main table."""
    from src.era5land.forecast_cycles import WIND_SCALE_TABLES

    assert [t.name for t in WIND_SCALE_TABLES] == [
        "wind_scale_26oct.csv",
        "wind_scale_20260803.csv",
    ]


def test_the_wind_scale_is_read_from_every_table_and_contradictions_are_refused(tmp_path):
    from src.era5land.forecast_cycles import run_wind, wind_scales

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("city,period,scale_26oct\nTrento,P1,1.2\n")
    b.write_text("city,period,scale_26oct\nTrento,P2,1.3\n")
    met = xr.Dataset({k: ("t", [1.0]) for k in ("U10", "V10", "U10_ORIGINAL", "V10_ORIGINAL")})
    assert run_wind(met, "Trento", "P2", wind_scales([a, b])).U10.values[0] == pytest.approx(1.3)
    b.write_text("city,period,scale_26oct\nTrento,P1,1.4\n")
    with pytest.raises(ValueError, match="P1"):
        wind_scales([a, b])
    with pytest.raises(FileNotFoundError):
        wind_scales([a, tmp_path / "missing.csv"])
