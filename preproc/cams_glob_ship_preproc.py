# Copyright 2018-2026 Earth Sciences Department,
# Barcelona Supercomputing Center (BSC-CNS)
#
# This file is part of HERMES_GR.
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.

"""Preprocess CAMS global shipping emissions one month at a time.

Each source file contains one year of daily data for one pollutant. This module
reads only the days needed for a monthly output, which avoids holding the full
annual emissions array in memory.
"""

from calendar import monthrange
from copy import deepcopy
from datetime import datetime
import os

import cftime
from nes import create_nes
from netCDF4 import Dataset, num2date
import numpy as np

from .cli_logger import get_cli_logger


logger = get_cli_logger("cams_glob_ship")

# ============== TESTING CONFIGURATION PARAMETERS ======================
YEAR = 2023
fmi = False

if YEAR <= 2022:
    CAMS_GLOB_SHIP_ORIGINAL_PATH = (
        "/esarchive/recon/ecmwf/cams_glob_shipv32/original_files/"
        "CAMS-GLOB-SHIP_Glb_0.1x0.1_anthro_<in_pollutant>_v3.2_daily_<year>.nc"
    )
    OUTPUT_PATH = (
        "/esarchive/recon/ecmwf/cams_glob_shipv32/monthly_mean/"
        "<pollutant>/<pollutant>_<YYYYMM>.nc"
    )
else:
    CAMS_GLOB_SHIP_ORIGINAL_PATH = (
        "/esarchive/recon/ecmwf/cams_glob_shipv33/original_files/"
        "CAMS-GLOB-SHIP_Glb_0.1x0.1_anthro_<in_pollutant>_v3.3_daily_<year>.nc"
    )
    OUTPUT_PATH = (
        "/esarchive/recon/ecmwf/cams_glob_shipv33/monthly_mean/"
        "<pollutant>/<pollutant>_<YYYYMM>.nc"
    )

if fmi:
    CAMS_GLOB_SHIP_ORIGINAL_PATH = (
        "/esarchive/recon/ecmwf/cams_glob_shipv32/original_files/"
        "<in_pollutant>_allHeights_<year>-01-01T00_<year>-12-31T00.nc"
    )


def _convert_times(time_values, units, calendar):
    """Convert NetCDF time values to Python datetimes.

    Parameters
    ----------
    time_values : array-like
        Numeric time coordinate values from the input file.
    units : str
        NetCDF time units.
    calendar : str
        NetCDF calendar name.

    Returns
    -------
    list of datetime.datetime
        Converted timestamps in input order.

    Raises
    ------
    TypeError
        If a decoded timestamp is not a datetime-like object.
    """
    decoded_times = num2date(time_values, units, calendar=calendar)
    converted = []
    for index, timestamp in enumerate(decoded_times):
        if not isinstance(timestamp, (datetime, cftime.datetime)):
            raise TypeError(
                f"Unsupported time value at index {index}: {type(timestamp).__name__}"
            )
        converted.append(
            datetime(
                year=timestamp.year,
                month=timestamp.month,
                day=timestamp.day,
                hour=timestamp.hour,
                minute=timestamp.minute,
                second=timestamp.second,
            )
        )
    return converted


def _monthly_indexes(times, month):
    """Return input time indexes belonging to a calendar month.

    Parameters
    ----------
    times : sequence of datetime.datetime
        Input timestamps.
    month : int
        Calendar month from 1 to 12.

    Returns
    -------
    numpy.ndarray
        Integer indexes for the requested month.
    """
    return np.flatnonzero([timestamp.month == month for timestamp in times])


def _aggregate_month_data(month_data, year, month, fmi=False, cell_area=None):
    """Aggregate daily input values and apply the optional FMI conversion.

    Parameters
    ----------
    month_data : numpy.ndarray or numpy.ma.MaskedArray
        Daily source values with dimensions ``(time, y, x)``.
    year : int
        Year of the monthly output.
    month : int
        Calendar month from 1 to 12.
    fmi : bool, optional
        If true, sum monthly mass and convert it to mean flux.
    cell_area : numpy.ndarray, optional
        Grid-cell areas in square metres, required when ``fmi`` is true.

    Returns
    -------
    numpy.ndarray or numpy.ma.MaskedArray
        Monthly values with dimensions ``(y, x)``.

    Raises
    ------
    ValueError
        If FMI conversion is requested without cell areas.
    """
    if fmi:
        if cell_area is None:
            raise ValueError("cell_area is required for FMI unit conversion")
        monthly_data = np.ma.sum(month_data, axis=0)
        seconds_per_month = monthrange(year, month)[1] * 24 * 60 * 60
        return monthly_data / (cell_area * seconds_per_month)

    return np.ma.mean(month_data, axis=0)


def flip_latitude(nc):
    """Negate latitude coordinates and bounds to preserve legacy behavior.

    Parameters
    ----------
    nc : NES
        Output NES object.

    Returns
    -------
    NES
        The modified output object.
    """
    nc.lat["data"] = [-value for value in nc.lat["data"]]
    nc.lat_bnds["data"] = [
        [-value for value in bounds] for bounds in nc.lat_bnds["data"]
    ]

    if nc.comm.rank == 0:
        nc._full_lat["data"] = np.array(
            [-value for value in nc._full_lat["data"]]
        )
        nc._full_lat_bnds["data"] = np.array(
            [[-value for value in bounds] for bounds in nc._full_lat_bnds["data"]]
        )

    return nc


def _default_pollutant_info():
    """Return the default CAMS input-to-output pollutant mapping."""
    return {
        "NOx": "nox_no",
        "SOx": "sox",
        "SO4": "so4",
        "Ash": "ash",
        "EC": "ec",
        "OC": "oc",
        "CH4": "ch4",
        "CO2": "co2",
        "CO": "co",
        "VOC_SUM": {
            "voc01": 0,
            "voc02": 0.01,
            "voc03": 0.01,
            "voc04": 0.02,
            "voc05": 0.02,
            "voc06": 0.3,
            "voc07": 0.12,
            "voc08": 0.03,
            "voc09": 0.04,
            "voc10": 0,
            "voc11": 0,
            "voc12": 0.05,
            "voc13": 0.02,
            "voc14": 0.015,
            "voc15": 0.02,
            "voc16": 0,
            "voc17": 0.205,
            "voc18": 0,
            "voc19": 0,
            "voc20": 0,
            "voc21": 0.06,
            "voc22": 0.065,
            "voc23": 0.015,
            "voc24": 0,
            "voc25": 0,
        },
    }


def _get_output_targets(output_path, output_pollutant, year, month, overwrite):
    """List output files still needing to be written for one pollutant-month.

    Parameters
    ----------
    output_path : str
        Output path template.
    output_pollutant : str or dict
        Output species name or VOC species-to-factor mapping.
    year : int
        Year of the output.
    month : int
        Month of the output.
    overwrite : bool
        Whether existing outputs should be regenerated.

    Returns
    -------
    list of tuple
        Tuples containing output species, factor, and destination path.
    """
    if isinstance(output_pollutant, dict):
        pollutants = [
            (name, factor)
            for name, factor in output_pollutant.items()
            if factor > 0
        ]
    else:
        pollutants = [(output_pollutant, None)]

    targets = []
    for pollutant, factor in pollutants:
        path = output_path.replace("<pollutant>", pollutant).replace(
            "<YYYYMM>", f"{year}{month:02d}"
        )
        if overwrite or not os.path.exists(path):
            targets.append((pollutant, factor, path))
        else:
            logger.info("Skipping existing file: %s", path)
    return targets


def _create_pollutant_grid(cell_area):
    """Create a fresh NES grid with an independent copy of precomputed cell areas.

    Parameters
    ----------
    cell_area : numpy.ndarray
        Cell areas calculated for the shared global grid.

    Returns
    -------
    NES
        Fresh grid object with spatial bounds and an independent cell-area array.
    """
    global_nc = create_nes(projection="global", inc_lat=0.1, inc_lon=0.1)
    global_nc.create_spatial_bounds()
    global_nc.cell_measures["cell_area"] = {"data": deepcopy(cell_area)}
    return global_nc


def cams_glob_ship_preproc(
    original_file,
    output_path,
    year,
    pollutant_info=None,
    overwrite=False,
    fmi=False,
):
    """Write one monthly NetCDF output at a time for each configured pollutant.

    Parameters
    ----------
    original_file : str
        Input path template containing ``<in_pollutant>`` and ``<year>``.
    output_path : str
        Output path template containing ``<pollutant>`` and ``<YYYYMM>``.
    year : int
        Reference year to preprocess.
    pollutant_info : dict, optional
        Input pollutant names mapped to output names or VOC split factors.
    overwrite : bool, optional
        Whether to overwrite existing outputs.
    fmi : bool, optional
        Whether FMI monthly-mass input requires conversion.

    Returns
    -------
    None
        Writes monthly output files to disk.
    """
    grid_template = create_nes(projection="global", inc_lat=0.1, inc_lon=0.1)
    grid_template.create_spatial_bounds()
    logger.info("Calculating grid-cell areas once for the shared grid")
    shared_cell_area = grid_template.calculate_grid_area()

    if pollutant_info is None:
        pollutant_info = _default_pollutant_info()
    elif fmi:
        pollutant_info = deepcopy(pollutant_info)
    if fmi and "NOx" in pollutant_info:
        pollutant_info["NOx"] = "nox_no2"

    for input_pollutant, output_pollutant in pollutant_info.items():
        input_path = original_file.replace(
            "<in_pollutant>", input_pollutant
        ).replace("<year>", str(year))
        input_exists = os.path.exists(input_path)

        if not input_exists:
            logger.warning(
                "Input file not found for pollutant %s: %s",
                input_pollutant,
                input_path,
            )
            continue

        logger.info(
            "Processing input pollutant %s from %s", input_pollutant, input_path
        )
        global_nc = _create_pollutant_grid(shared_cell_area)
        limits = global_nc.read_axis_limits
        y_slice = slice(limits["y_min"], limits["y_max"])
        x_slice = slice(limits["x_min"], limits["x_max"])

        with Dataset(input_path, mode="r") as input_dataset:
            time_variable = input_dataset["time"]
            times = _convert_times(
                time_variable[:],
                time_variable.units,
                getattr(time_variable, "calendar", "standard"),
            )

            variable_name = input_pollutant if fmi else "shipping"
            source_variable = input_dataset[variable_name]

            for month in range(1, 13):
                month_indexes = _monthly_indexes(times, month)

                if month_indexes.size == 0:
                    logger.warning(
                        "No input records for %s month %02d",
                        input_pollutant,
                        month,
                    )
                    continue

                targets = _get_output_targets(
                    output_path, output_pollutant, year, month, overwrite
                )
                if not targets:
                    continue

                start = int(month_indexes[0])
                stop = int(month_indexes[-1]) + 1
                if not np.array_equal(month_indexes, np.arange(start, stop)):
                    raise ValueError(
                        "Time records for "
                        f"{input_pollutant} month {month} are not contiguous"
                    )

                logger.info(
                    "Reading %d daily records for %s month %02d",
                    stop - start,
                    input_pollutant,
                    month,
                )
                month_data = source_variable[start:stop, y_slice, x_slice]
                area = global_nc.cell_measures["cell_area"]["data"]
                monthly_data = _aggregate_month_data(
                    month_data,
                    year,
                    month,
                    fmi=fmi,
                    cell_area=area if fmi else None,
                )
                del month_data

                for output_name, factor, output_file in targets:
                    output_data = (
                        monthly_data if factor is None else monthly_data * factor
                    )
                    dst_nessy = global_nc.copy(copy_vars=True)
                    dst_nessy.set_time([times[start]])
                    dst_nessy.set_time_bnds([[times[start], times[stop - 1]]])
                    dst_nessy.variables = {
                        output_name: {
                            "data": np.expand_dims(output_data, axis=(0, 1)),
                            "units": "kg.m-2.s-1",
                        }
                    }
                    dst_nessy = flip_latitude(dst_nessy)

                    output_directory = os.path.dirname(output_file)
                    if output_directory:
                        os.makedirs(output_directory, exist_ok=True)

                    # dst_nessy.to_netcdf(output_file, serial=True)
                    dst_nessy.to_netcdf(output_file, serial=False, parallel_io_mode="independent")

                    del dst_nessy, output_data

                del monthly_data

    return None


if __name__ == "__main__":
    cams_glob_ship_preproc(
        original_file=CAMS_GLOB_SHIP_ORIGINAL_PATH,
        output_path=OUTPUT_PATH,
        year=YEAR,
        overwrite=False,
        fmi=fmi,
    )
