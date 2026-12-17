import datetime as dt
import json

import numpy as np
from rasterio.transform import from_origin

from src.era5land.shadows import (
    CHECK_KEY,
    ShadowCheckRecord,
    fill_missing_checks,
    sun_check_verdict,
    sun_placements,
    sunlit_minus_shaded,
    write_shadow_day,
)
from src.era5land.target_store import HOURS, NODATA, day_file, write_day

PROFILE = {"crs": "EPSG:32632", "transform": from_origin(661651.0, 5110351.0, 3.0, 3.0)}
DAY = dt.date(2018, 7, 15)
# Rows 0-2 land: paved (1) in row 0, vegetation (2) in rows 1-2; row 3 water (3).
LANDUSE = np.array([[1] * 4, [2] * 4, [2] * 4, [3] * 4], np.uint8)


def _check(land):
    return {"land": land, "1": None, "2": None, "3": None, "4": None}


def test_a_check_value_is_on_disk_as_soon_as_it_is_set(tmp_path):
    record_file = tmp_path / "TRENTO" / "2018" / "shadow_check.json"
    ShadowCheckRecord(record_file).set(DAY, _check(4.5))
    # a later process (the run was interrupted right after) reads it back
    assert ShadowCheckRecord(record_file).values == {"2018-07-15": _check(4.5)}
    on_disk = json.loads(record_file.read_text())
    assert on_disk[CHECK_KEY] == {"2018-07-15": _check(4.5)}
    assert on_disk["sunlit_minus_shaded_land_min"] == 4.5


def test_setting_a_day_keeps_the_other_days_and_the_runs_tags(tmp_path):
    record_file = tmp_path / "shadow_check.json"
    record_file.write_text(
        json.dumps(
            {
                "variant": "fc",
                "tile_source": "metfiles",
                CHECK_KEY: {"2018-07-25": _check(4.206), "2018-07-26": None},
            }
        )
    )
    record = ShadowCheckRecord(record_file)
    record.set(DAY, _check(3.0))
    on_disk = json.loads(record_file.read_text())
    assert on_disk["variant"] == "fc" and on_disk["tile_source"] == "metfiles"
    assert on_disk[CHECK_KEY] == {
        "2018-07-15": _check(3.0),
        "2018-07-25": _check(4.206),
        "2018-07-26": None,
    }
    assert on_disk["sunlit_minus_shaded_land_min"] == 3.0
    assert not list(tmp_path.glob("*.partial"))


def test_values_of_the_check_that_mixed_in_water_are_dropped_so_they_are_recomputed(tmp_path):
    record_file = tmp_path / "shadow_check.json"
    record_file.write_text(
        json.dumps(
            {
                "variant": "fc",
                "sunlit_minus_shaded_utci_12utc": {"2018-07-15": -0.6},
                "sunlit_minus_shaded_min": -2.6,
            }
        )
    )
    record = ShadowCheckRecord(record_file)
    assert record.missing([DAY]) == [DAY]
    record.set(DAY, _check(1.0))
    on_disk = json.loads(record_file.read_text())
    assert "sunlit_minus_shaded_utci_12utc" not in on_disk
    assert "sunlit_minus_shaded_min" not in on_disk
    assert on_disk["variant"] == "fc"


def _day_files(shadow_dir, target_dir, day, *, target=True):
    """A 4×4 city-day at 12 UTC: on land the left half is sunlit (code 3) at 30 °C and the
    right half in building shadow (code 2) at 26 °C, one roof pixel; the water row is
    sunlit at 20 °C, so mixing it in would pull the sunlit mean down."""
    codes = np.zeros((HOURS, 4, 4), np.uint8)
    codes[12, :, :2], codes[12, :, 2:] = 3, 2
    codes[12, 3, :] = 3
    write_shadow_day(shadow_dir / day_file(day, "SHADOW"), codes, PROFILE)
    if target:
        utci = np.full((HOURS, 4, 4), 2600, np.int16)
        utci[:, :, :2] = 3000
        utci[:, 3, :] = 2000
        utci[:, 0, 0] = NODATA
        write_day(target_dir / day_file(day), utci, PROFILE)
    return codes[12]


def test_the_check_leaves_water_out_and_reads_each_landuse_class_apart(tmp_path):
    codes_hour = _day_files(tmp_path, tmp_path, DAY)
    check = sunlit_minus_shaded(codes_hour, tmp_path / day_file(DAY), LANDUSE)
    # water has no shaded pixel, and sand is absent: no value for either
    assert check == {"land": 4.0, "1": 4.0, "2": 4.0, "3": None, "4": None}


def test_the_check_is_none_while_the_target_is_not_in_the_store(tmp_path):
    codes_hour = _day_files(tmp_path, tmp_path, DAY, target=False)
    assert sunlit_minus_shaded(codes_hour, tmp_path / day_file(DAY), LANDUSE) is None


def test_missing_checks_are_filled_from_shadow_files_already_written(tmp_path):
    shadow_dir, target_dir = tmp_path / "shadows", tmp_path / "targets"
    absent, null, kept, no_target, no_shadow = (dt.date(2018, 5, d) for d in range(1, 6))
    for day in (absent, null, kept):
        _day_files(shadow_dir, target_dir, day)
    _day_files(shadow_dir, target_dir, no_target, target=False)
    record = ShadowCheckRecord(shadow_dir / "shadow_check.json")
    record.set(null, None)  # shadows written before the targets were ingested
    record.set(kept, _check(9.9))  # a value already there is not recomputed

    filled = fill_missing_checks(
        record, shadow_dir, target_dir, LANDUSE, [absent, null, kept, no_target, no_shadow]
    )

    assert filled == 2
    computed = {"land": 4.0, "1": 4.0, "2": 4.0, "3": None, "4": None}
    assert ShadowCheckRecord(record.path).values == {
        "2018-05-01": computed,
        "2018-05-02": computed,
        "2018-05-03": _check(9.9),
        "2018-05-04": None,
    }


def test_a_record_overwritten_by_an_older_process_keeps_the_new_values(tmp_path):
    # an older process loads a new-format file, adds its old keys and writes it back
    record_file = tmp_path / "shadow_check.json"
    record_file.write_text(
        json.dumps(
            {
                CHECK_KEY: {"2018-07-15": _check(1.2)},
                "sunlit_minus_shaded_utci_12utc": {"2018-07-15": -0.6, "2018-07-16": -0.4},
                "sunlit_minus_shaded_min": -0.6,
            }
        )
    )
    record = ShadowCheckRecord(record_file)
    assert record.values == {"2018-07-15": _check(1.2)}
    assert record.missing([DAY, dt.date(2018, 7, 16)]) == [dt.date(2018, 7, 16)]


def test_glide_sols_sun_passes_only_where_its_gap_is_strictly_the_largest():
    gaps = {
        "glide_sol": {"06": 3.6, "12": 2.0, "21": None},
        "stamp": {"06": 3.3, "12": 2.0, "21": None},
        "reversed": {"06": 0.9, "12": 1.0, "21": None},
    }
    verdict = sun_check_verdict(gaps, expected="glide_sol")
    # a tie is not evidence, and an hour with the sun down gives none
    assert verdict == {"by_hour": {"06": True, "12": False, "21": None}, "passes": False}
    assert sun_check_verdict({"glide_sol": {"06": 3.6}, "stamp": {"06": 3.3}}, "glide_sol") == {
        "by_hour": {"06": True},
        "passes": True,
    }
    assert sun_check_verdict({"glide_sol": {"21": None}}, "glide_sol")["passes"] is False


def test_the_default_suns_are_adr_0011s_six_placements():
    # tile_sun subtracts 30 min itself: a +30 min stamp shift puts the sun at the stamp
    minutes = lambda shift: int(shift / np.timedelta64(1, "m"))  # noqa: E731
    suns = {name: (minutes(s), turn) for name, (s, turn) in sun_placements().items()}
    assert suns == {
        "glide_sol (t-30 min)": (0, 0.0),
        "stamp (t)": (30, 0.0),
        "t-60 min": (-30, 0.0),
        "azimuth +10 deg": (0, 10.0),
        "azimuth -10 deg": (0, -10.0),
        "azimuth reversed": (0, 180.0),
    }


def test_an_azimuth_sweep_compares_glide_sols_sun_with_each_turn_only():
    suns = sun_placements(azimuth_turns=[1.5, -1.5, 0, 3])
    assert {name: turn for name, (_, turn) in suns.items()} == {
        "glide_sol (t-30 min)": 0.0,
        "azimuth +1.5 deg": 1.5,
        "azimuth -1.5 deg": -1.5,
        "azimuth +3 deg": 3.0,
    }
    assert all(shift == np.timedelta64(0, "m") for shift, _ in suns.values())
