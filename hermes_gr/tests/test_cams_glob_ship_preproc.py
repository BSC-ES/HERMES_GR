"""Tests for monthly aggregation in the optimized CAMS ship preprocessor."""

from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np
import pytest

from preproc import cams_glob_ship_preproc as preproc_module
from preproc.cams_glob_ship_preproc import (
    _aggregate_month_data,
    _create_pollutant_grid,
    _monthly_indexes,
)


def test_monthly_indexes_select_only_requested_month():
    """Return the original time indexes for one month."""
    times = [
        datetime(2023, 1, 31),
        datetime(2023, 2, 1),
        datetime(2023, 2, 2),
        datetime(2023, 3, 1),
    ]

    np.testing.assert_array_equal(_monthly_indexes(times, 2), [1, 2])


def test_monthly_aggregate_returns_daily_mean_per_cell():
    """ECCAD daily rates are averaged over the selected month."""
    data = np.array(
        [
            [[1.0, 2.0]],
            [[3.0, 4.0]],
        ]
    )

    result = _aggregate_month_data(data, year=2023, month=1)

    np.testing.assert_allclose(result, [[2.0, 3.0]])


def test_fmi_aggregate_sums_and_converts_to_monthly_flux():
    """FMI monthly mass is divided by area and seconds in the month."""
    data = np.array(
        [
            [[31.0, 31.0]],
            [[31.0, 31.0]],
        ]
    )
    cell_area = np.array([[1.0, 2.0]])

    result = _aggregate_month_data(
        data,
        year=2023,
        month=1,
        fmi=True,
        cell_area=cell_area,
    )

    expected = np.array([[62.0 / (31 * 86400), 31.0 / (31 * 86400)]])
    np.testing.assert_allclose(result, expected)


def test_fmi_aggregate_requires_cell_area():
    """FMI conversion fails clearly when cell areas are missing."""
    with pytest.raises(ValueError, match="cell_area is required"):
        _aggregate_month_data(np.ones((2, 1, 1)), 2023, 1, fmi=True)


def test_pollutant_grid_gets_independent_precomputed_cell_area():
    """Each pollutant grid receives a distinct copy of the shared area array."""
    grid = Mock()
    grid.cell_measures = {}
    cell_area = np.ones((2, 3))

    with patch.object(preproc_module, "create_nes", return_value=grid) as create_nes:
        result = _create_pollutant_grid(cell_area)

    create_nes.assert_called_once_with(
        projection="global", inc_lat=0.1, inc_lon=0.1
    )
    result.create_spatial_bounds.assert_called_once_with()
    assert not np.shares_memory(
        result.cell_measures["cell_area"]["data"], cell_area
    )
