"""Guards of the forecast cycles' ingestion that act before any file is read (issue #52)."""

from datetime import datetime, timezone

import pytest

from src.era5land.forecast_cycles import AGREED_CYCLES
from src.era5land.forecast_store import AgreedCycleError, ingest_cycle


def test_an_agreed_cycle_given_with_a_time_zone_is_still_refused(tmp_path):
    aware = AGREED_CYCLES[0].replace(tzinfo=timezone.utc)
    with pytest.raises((AgreedCycleError, ValueError)):
        ingest_cycle("Trento", aware, forecast_root=tmp_path, store_root=tmp_path / "store")
    assert not (tmp_path / "store").exists()


def test_an_issue_time_with_a_time_zone_is_refused_rather_than_compared(tmp_path):
    with pytest.raises(ValueError, match="UTC"):
        ingest_cycle(
            "Trento",
            datetime(2026, 9, 4, 12, tzinfo=timezone.utc),
            forecast_root=tmp_path,
            store_root=tmp_path / "store",
        )
