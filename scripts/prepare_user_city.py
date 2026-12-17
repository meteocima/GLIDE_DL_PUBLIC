"""Prepare a user city for the emulator (ADR 0020): from the GLIDE-SOL preprocessor's rasters
of an Italian city and its meteorology, every input the emulator reads, into one directory
that `scripts/apply_emulator.py --city-dir` then reads.

    # ERA5-Land from the Copernicus Climate Data Store (~/.cdsapirc; uv sync --extra forcing)
    uv run python scripts/prepare_user_city.py --name FORLI --rasters <preprocessor output> \\
        --start 2022-07-20 --end 2022-07-22 --era5land --out <dir>
    # a single-cell forcing file you already have
    ... --forcing forcing.nc
    # a gridded NWP run (WRF-Italy's regridded output, or WRF's names on a lat/lon grid)
    ... --nwp run.nc [--nwp-previous run_of_the_day_before.nc]
    # a MET the GLIDE-SOL forecast chain already built
    ... --met MET_City_*.nc [--met-previous MET_City_<day before>.nc]

A GPU computes the Sky View Factor and the shadows (~1-3 min for a city of 10-50 km2 on an
L40S); on the CPU it works, slower. Outside Italy or May-September it refuses unless
--outside-scope, which records the reasons. Rerunnable into the same --out for other dates or
meteorology of the same city: what depends on the rasters only is kept.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch  # noqa: E402

from src.era5land.forcing_builder import era5land_forcing, nwp_met  # noqa: E402
from src.era5land.user_city import prepare_user_city  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--rasters", type=Path, required=True, help="the preprocessor's output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", required=True, help="first UTC date, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last UTC date, included")
    meteo = ap.add_mutually_exclusive_group(required=True)
    meteo.add_argument("--era5land", action="store_true", help="download from the CDS")
    meteo.add_argument("--forcing", type=Path, help="a single-cell forcing (ERA5-Land's form)")
    meteo.add_argument("--nwp", type=Path, help="a gridded NWP run")
    meteo.add_argument("--met", type=Path, help="a MET already built (GLIDE-SOL's forecast chain)")
    ap.add_argument("--nwp-previous", type=Path, help="the run of the day before")
    ap.add_argument("--met-previous", type=Path, help="the MET of the run of the day before")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--outside-scope", action="store_true")
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    forcing = met = previous = None
    if a.era5land:
        forcing = era5land_forcing(a.rasters, a.start, a.end, a.out / "forcing.nc")
    elif a.forcing:
        forcing = a.forcing
    elif a.met:
        met, previous = a.met, a.met_previous
    else:
        met = nwp_met(a.nwp, a.rasters, a.out / "met.nc", previous=a.nwp_previous)
        if a.nwp_previous:
            previous = nwp_met(a.nwp_previous, a.rasters, a.out / "met_previous.nc")
    prepare_user_city(
        a.rasters, a.out, a.name, a.start, a.end, forcing=forcing, device=a.device,
        outside_scope=a.outside_scope, met=met, previous_met=previous,
    )  # fmt: skip
    print(f"{a.name}: inputs in {a.out}; apply the emulator with --city-dir {a.out}")


if __name__ == "__main__":
    main()
