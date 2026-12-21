#!/usr/bin/env python

# Copyright 2018-2026 Earth Sciences Department, Barcelona Supercomputing Center (BSC-CNS)
#
# This file is part of HERMES_GR.
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.

import os
import unittest
from calendar import isleap
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from netCDF4 import Dataset

from hermes_gr.tests.test_date_loop import load_definition


@pytest.fixture(params=[False, True], ids=["csv", "netcdf"])
def daily(request, tmp_path):
    """Build reversed CSV columns or a real two-cell NetCDF profile."""
    logger = Mock()
    namespace = dict(np=np, pd=pd, os=os, isleap=isleap, log_message=logger, Dataset=Dataset, precision=float)
    cls = load_definition("hermes_gr/modules/temporal/temporal.py", "TemporalDistribution", namespace,
                          {"get_daily_profile", "get_csv_temporal_profile", "get_gridded_temporal_profile",
                           "check_gridded_temporal_profile_shape", "calculate_2d_temporal_factors"})
    temporal = cls()
    temporal.monthly_profile = temporal.weekly_profile = temporal.hourly_profile = None
    temporal.grid = SimpleNamespace(
        variables={}, lat={"data": np.zeros(1)}, lon={"data": np.zeros(2)},
        shapefile=pd.DataFrame({"tzid": ["America/New_York", "Europe/Madrid"]}),
        get_full_shape=lambda: (1, 2), read_axis_limits=dict(y_min=0, y_max=1, x_min=0, x_max=2))

    def write(days, scale=1, labels=None, masked=False):
        weights = np.arange(1, days + 1, dtype=float)
        weights *= scale * days / weights.sum()
        if request.param:
            path = tmp_path / "daily.nc"
            with Dataset(path, "w") as data:
                for name, size in zip(("time", "y", "x"), (days, 1, 2)):
                    data.createDimension(name, size)
                var = data.createVariable("Fday", "f8", ("time", "y", "x"))
                var[:] = np.repeat(weights[:, None, None], 2, axis=2)
                if masked:
                    var[:, 0, 0] = np.ma.masked
                    var[:, 0, 1] = 2 * weights
            profile_id = str(path)
        else:
            path = tmp_path / "daily.csv"
            pd.DataFrame([weights[::-1]], index=pd.Index(["D001"], name="ID"),
                         columns=labels or list(range(days, 0, -1))).to_csv(path)
            profile_id = "D001"
        return (profile_id, str(path)), weights

    return temporal, write, logger


@pytest.mark.parametrize("year,days,allow", [(2025, 365, False), (2024, 366, False), (2024, 365, True)])
@pytest.mark.parametrize("timestep_type", ["daily", "hourly"])
def test_daily_profile_day_selection(daily, year, days, allow, timestep_type):
    """Check all local factors across both directions of the UTC boundary."""
    temporal, write, logger = daily
    args, weights = write(days)
    stamp = datetime(2025, 1, 1) if year == 2025 else datetime(2024, 12, 31, 23)
    temporal.date_array = [stamp]
    namespace = dict(pd=pd, dtz=timezone, timedelta=timedelta)
    load_definition("hermes_gr/modules/grid.py", "add_local_dates", namespace)
    add_time = load_definition("hermes_gr/modules/grid.py", "add_time_info_to_grid", namespace)
    add_time(temporal.grid, [stamp])
    julian = temporal.grid.variables["julian"]
    np.testing.assert_array_equal(julian["data"], [[[366, 1]]])
    temporal.daily_profile = temporal.get_daily_profile(*args, timestep_type, allow)
    assert set(temporal.daily_profile) == {366, 1}
    np.testing.assert_allclose(temporal.calculate_2d_temporal_factors(0), [[weights[-1], weights[0]]])
    if allow:
        logger.assert_called_once()
        assert "WARNING" in logger.call_args.args[0]
    else:
        logger.assert_not_called()

    julian["data"] = np.arange(1, 367, dtype=np.uint16)
    profile = temporal.get_daily_profile(*args, timestep_type, allow)
    assert set(profile) == set(julian["data"])
    for day in range(1, 367):
        np.testing.assert_allclose(profile[day], weights[min(day, days) - 1])


@pytest.mark.parametrize("allow", [False, True])
def test_daily_profile_validation(daily, allow):
    """Check length and normalization before looking up even day one."""
    temporal, write, logger = daily
    temporal.grid.variables["julian"] = {"data": [1]}
    temporal.date_array = [datetime(2025, 1, 1)]
    for days in (364, 366, 367):
        args, _ = write(days, scale=365 / days)
        with pytest.raises(ValueError, match="expected 365"):
            temporal.get_daily_profile(*args, "daily", allow)
    for year, days in ((2025, 365), (2024, 366), (2024, 365)):
        temporal.date_array = [datetime(year, 1, 1)]
        args, _ = write(days, scale=1.1)
        if days == 365 and year == 2024 and not allow:
            continue
        with pytest.raises(ValueError, match="must sum"):
            temporal.get_daily_profile(*args, "hourly", allow)
    temporal.date_array = [datetime(2023, 12, 31), datetime(2024, 1, 1)]
    args, weights = write(365)
    with pytest.raises(ValueError, match="expected 366"):
        temporal.get_daily_profile(*args, "daily")
    if allow:
        profile = temporal.get_daily_profile(*args, "daily", True)
        np.testing.assert_allclose(profile[1], weights[0])
        logger.assert_called_once()
    else:
        temporal.grid.variables["julian"]["data"] = [366]
        with pytest.raises(ValueError, match="expected 366"):
            temporal.get_daily_profile(*args, "hourly", False)


def test_daily_profile_input_integrity(daily):
    """Reject malformed CSV headers and preserve masked NetCDF slices."""
    temporal, write, _ = daily
    temporal.date_array = [datetime(2025, 1, 1)]
    temporal.grid.variables["julian"] = {"data": [366]}
    args, weights = write(365, masked=True)
    if args[1].endswith(".nc"):
        last = temporal.get_daily_profile(*args, "daily")[366]
        np.testing.assert_array_equal(last.mask, [[True, False]])
        np.testing.assert_allclose(last[0, 1], 2 * weights[-1])
    else:
        for label in (1, 0, 366, "bad"):
            args, _ = write(365, labels=list(range(1, 365)) + [label])
            with pytest.raises(ValueError, match="day labels"):
                temporal.get_daily_profile(*args, "daily", True)


def test_daily_profile_option():
    """Check the optional parser entry used for old configuration files."""
    config = Path(__file__).resolve().parents[1] / "config"
    row = pd.read_csv(config / "arguments_description.csv", index_col="Parameter").loc["allow_daily_profile_mismatch"]
    parse = load_definition("hermes_gr/config/config.py", row["Data Type"], {})
    assert not row["Required"]
    assert parse(row["Default"]) is False
    assert parse("True") is True


class TestTemporalDistribution(unittest.TestCase):
    def setUp(self):
        pass

    # def testing_calculate_ending_date_1hour(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01, hour=0, minute=0, second=0), 'hourly', 1, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #     self.assertEqual(
    #         temporal.calculate_ending_date(),
    #         datetime(year=2016, month=01, day=01, hour=0, minute=0, second=0))
    #
    # def testing_calculate_ending_date_24hours(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01, hour=0, minute=0, second=0), 'hourly', 24, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #     self.assertEqual(
    #         temporal.calculate_ending_date(),
    #         datetime(year=2016, month=01, day=01, hour=23, minute=0, second=0))
    #
    # def testing_calculate_ending_date_3hour_each2(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01, hour=0, minute=0, second=0), 'hourly', 3, 2,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #     self.assertEqual(
    #         temporal.calculate_ending_date(),
    #         datetime(year=2016, month=01, day=01, hour=4, minute=0, second=0))
    #
    # def testing_def_calculate_timedelta_3hour_each2(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01, hour=0, minute=0, second=0), 'hourly', 3, 2,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #     self.assertEqual(
    #         temporal.calculate_timedelta(datetime(year=2016, month=01, day=01, hour=0, minute=0, second=0)),
    #         timedelta(hours=2))
    #
    # def testing_def_calculate_timedelta_month(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2017, month=02, day=01, hour=0, minute=0, second=0), 'monthly', 1, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #     self.assertEqual(
    #         temporal.calculate_timedelta(datetime(year=2017, month=02, day=01, hour=0, minute=0, second=0)),
    #         timedelta(hours=24*28))
    #
    # def testing_def_calculate_timedelta_month_leapyear(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=02, day=01, hour=0, minute=0, second=0), 'monthly', 1, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #     self.assertEqual(
    #         temporal.calculate_timedelta(datetime(year=2016, month=02, day=01, hour=0, minute=0, second=0)),
    #         timedelta(hours=24*29))
    #
    # def testing_get_tz_from_id(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.get_tz_from_id(309),
    #         "Europe/Andorra")
    #
    # def testing_get_id_from_tz(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.get_id_from_tz("Europe/Andorra"),
    #         309)
    #
    # def testing_parse_tz(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.parse_tz("America/Fort_Nelson"),
    #         'America/Vancouver')
    #
    # def testing_find_closest_timezone_BCN(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.find_closest_timezone(41.390205, 2.154007),
    #         'Europe/Madrid')
    #
    # def testing_find_closest_timezone_MEX(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.find_closest_timezone(19.451054, -99.125519),
    #         "America/Mexico_City")
    #
    # def testing_find_closest_timezone_Kuwait(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.find_closest_timezone(29.378586, 47.990341),
    #         "Asia/Kuwait")
    #
    # def testing_find_closest_timezone_Shanghai(self):
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/global_1.0_1.40625')
    #
    #     self.assertEqual(
    #         temporal.find_closest_timezone(31.267401, 121.522179),
    #         "Asia/Shanghai")
    #
    # def testing_create_netcdf_timezones(self):
    #     import numpy as np
    #     from hermes_gr.modules.grids.grid import Grid
    #     from hermes_gr.tools.netcdf_tools import extract_vars
    #
    #     aux_path = '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing'
    #     if not os.path.exists(aux_path):
    #         os.makedirs(aux_path)
    #
    #     grid = Grid('global', aux_path)
    #     grid.center_latitudes = np.array([[41.390205, 19.451054], [29.378586, 31.267401]])
    #     grid.center_longitudes = np.array([[2.154007, -99.125519], [47.990341, 121.522179]])
    #
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         aux_path)
    #
    #     self.assertTrue(temporal.create_netcdf_timezones(grid))
    #
    #     [timezones] = extract_vars(temporal.netcdf_timezones, ['timezone_id'])
    #     timezones = list(timezones['data'][0, :].astype(int).flatten())
    #
    #     self.assertEqual(timezones,
    #                      [335, 147, 247, 268])
    #
    # def testing_calculate_timezones(self):
    #     self.testing_create_netcdf_timezones()
    #
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #     self.assertEqual(temporal.calculate_timezones().tolist(),
    #                      [['Europe/Madrid', "America/Mexico_City"], ["Asia/Kuwait", "Asia/Shanghai"]])
    #
    # def testing_calculate_2d_temporal_factors(self):
    #     self.testing_create_netcdf_timezones()
    #
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #     timezones = temporal.calculate_timezones()
    #
    #     temporal.monthly_profile = {1: 1.,
    #                                 2: 1.,
    #                                 3: 1.,
    #                                 4: 1.,
    #                                 5: 1.,
    #                                 6: 1.,
    #                                 7: 1.,
    #                                 8: 1.,
    #                                 9: 1.,
    #                                 10: 1.,
    #                                 11: 1.,
    #                                 12: 1.}
    #     temporal.daily_profile_id = {0: 1.,
    #                               1: 1.,
    #                               2: 1.,
    #                               3: 1.,
    #                               4: 1.,
    #                               5: 1.,
    #                               6: 1.}
    #     temporal.hourly_profile = {0: 1.,
    #                                1: 1.,
    #                                2: 1.,
    #                                3: 1.,
    #                                4: 1.,
    #                                5: 1.,
    #                                6: 1.,
    #                                7: 1.,
    #                                8: 1.,
    #                                9: 1.,
    #                                10: 1.,
    #                                11: 1.,
    #                                12: 1.,
    #                                13: 20.,
    #                                14: 1.,
    #                                15: 1.,
    #                                16: 1.,
    #                                17: 1.,
    #                                18: 1.,
    #                                19: 1.,
    #                                20: 1.,
    #                                21: 1.,
    #                                22: 1.,
    #                                23: 1.}
    #
    #    self.assertEqual(
    #        temporal.calculate_2d_temporal_factors(
    #            datetime(year=2017, month=6, day=23, hour=11, minute=0, second=0), timezones).tolist(),
    #        [[20., 1.], [1., 1.]])
    #
    # def testing_do_temporal(self):
    #     import numpy as np
    #     from hermes_gr.modules.grids.grid import Grid
    #     self.testing_create_netcdf_timezones()
    #
    #     aux_path = '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing'
    #
    #     temporal = TemporalDistribution(
    #         datetime(year=2017, month=6, day=23, hour=11, minute=0, second=0), 'hourly', 1, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         aux_path)
    #     temporal.monthly_profile = {1: 1.,
    #                                 2: 1.,
    #                                 3: 1.,
    #                                 4: 1.,
    #                                 5: 1.,
    #                                 6: 1.,
    #                                 7: 1.,
    #                                 8: 1.,
    #                                 9: 1.,
    #                                 10: 1.,
    #                                 11: 1.,
    #                                 12: 1.}
    #     temporal.daily_profile_id = {0: 1.,
    #                               1: 1.,
    #                               2: 1.,
    #                               3: 1.,
    #                               4: 1.,
    #                               5: 1.,
    #                               6: 1.}
    #     temporal.hourly_profile = {0: 1.,
    #                                1: 1.,
    #                                2: 1.,
    #                                3: 1.,
    #                                4: 1.,
    #                                5: 1.,
    #                                6: 1.,
    #                                7: 1.,
    #                                8: 1.,
    #                                9: 1.,
    #                                10: 1.,
    #                                11: 1.,
    #                                12: 1.,
    #                                13: 20.,
    #                                14: 1.,
    #                                15: 1.,
    #                                16: 1.,
    #                                17: 1.,
    #                                18: 1.,
    #                                19: 1.,
    #                                20: 1.,
    #                                21: 1.,
    #                                22: 1.,
    #                                23: 1.}
    #
    #     grid = Grid('global', aux_path)
    #     grid.center_latitudes = np.array([[41.390205, 19.451054], [29.378586, 31.267401]])
    #     grid.center_longitudes = np.array([[2.154007, -99.125519], [47.990341, 121.522179]])
    #     data_in = [{'data': np.array([[10., 10.], [10., 10.]])}]
    #     # data_out = [{'data': np.array([[200., 10.], [10., 10.]])}]
    #     data_out = temporal.do_temporal(data_in, grid)
    #
    #     self.assertEqual(data_out[0]['data'].tolist(), [[[200., 10.], [10., 10.]]])
    #
    # def testing_calculate_weekdays_no_leap_year(self):
    #     from datetime import datetime
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #     self.assertEqual(temporal.calculate_weekdays(datetime(year=2017, month=02, day=1)),
    #                      {0: 4, 1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4})
    #
    # def testing_calculate_weekdays_leap_year(self):
    #     from datetime import datetime
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #     self.assertEqual(temporal.calculate_weekdays(datetime(year=2016, month=02, day=1)),
    #                      {0: 5, 1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4})
    #
    # def testing_calculate_weekdays_factors_full_month(self):
    #     from datetime import datetime
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #
    #     self.assertEqual(round(temporal.calculate_weekday_factor(
    #         {0: 0.8, 1: 1.2, 2: 0.5, 3: 1.5, 4: 0.9, 5: 0.9, 6: 1.2}, {0: 5, 1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4}), 5),
    #         round(0.2/29, 5))
    #
    # def testing_calculate_rebalance_factor(self):
    #     from datetime import datetime
    #     temporal = TemporalDistribution(
    #         datetime(year=2016, month=01, day=01), 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #
    #     self.assertEqual(round(temporal.calculate_rebalance_factor(
    #         {0: 0.8, 1: 1.2, 2: 0.5, 3: 1.5, 4: 0.9, 5: 0.9, 6: 1.2}, datetime(year=2016, month=02, day=1)), 5),
    #         round(0.2/29, 5))

    # def testing_get_temporal_daily_profile(self):
    #     from datetime import datetime
    #     from calendar import monthrange
    #     date = datetime(year=2016, month=02, day=1)
    #     temporal = TemporalDistribution(
    #         date, 'monthly', 48, 1,
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Monthly.csv', 'M001',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Daily.csv', 'D000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/TemporalProfile_Hourly.csv', 'H000',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/profiles/tz_world_country_iso3166.csv',
    #         '/home/Earth/ctena/Models/HERMES/IN/data/auxiliar_files/testing')
    #
    #     print temporal.get_temporal_weekly_profile(date)
