# Copyright 2018-2026 Earth Sciences Department, Barcelona Supercomputing Center (BSC-CNS)
#
# This file is part of NES.
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.

"""Synthetic test of the conservative interpolation options, with flux=False and flux=True.

- src: 4x4 regular grid of 1 deg cells over [0,4]x[0,4]; dst: 8x8 grid of 0.5 deg cells (unless stated).
- Weight matrix file: the result with a weight matrix created and saved (weight_matrix_path), then reloaded
  from that file, equals the in-memory result (no proxy and a points proxy). Regression: the reload used to
  drop the source cell 0.
- Weight matrix object: only_create_wm=True and its reuse through wm= give the in memory result.
- Several time steps and levels with different values: conserved per time step and level, with the Y and (if
  there are enough time steps for the processes) T parallel methods.
- Precision inferred from the inputs on 0.1 / 0.05 deg nested grids starting at 41.7 deg: output data use the
  least precise floating dtype of the source variable and source/destination grid coordinates. Float32 source or
  destination coordinates round every geometry to float32 so no mass leaks through sliver overlaps (a single
  src cell sends exactly zero mass or flux outside its nested dst cells) and mass is conserved (rtol 1e-6,
  1e-4 with float32 coordinates whose rounded edges change the cell areas). Nearest neighbour also keeps
  float32 data.
- keep_nan on a non-nested dst (4x4 cells of 0.75 deg over [0,3]x[0,3]) with a NaN in src cell [1,2)x[1,2):
  keep_nan=True gives NaN exactly on the dst cells overlapping it, also with a reloaded weight matrix
  (regression: the padding slots of a reloaded weight matrix used to give NaN everywhere); keep_nan=False
  drops its mass and conserves the rest of the src mass inside the dst domain.

Run: python test_interp_options_synthetic.py
     mpirun -np 4 python test_interp_options_synthetic.py
"""

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI
from netCDF4 import Dataset
from rasterio.transform import from_origin

import nes
from nes.methods.horizontal_interpolation import (
    __create_area_conservative_weight_matrix as create_conservative_weights,
)
from nes.tests.methods.horizontal_interpolation.utils import (
    COMM,
    CRS84,
    RANK,
    SIZE,
    TOTAL_RTOL,
    cell_areas,
    check_flux_and_mass,
    default_values,
    feature,
    interpolate,
    make_grid,
    parent_field,
    rect,
    tmp_path,
    write_geojson,
)


def assert_same(result, reference, label):
    if RANK == 0:
        assert np.allclose(result, reference, rtol=TOTAL_RTOL, atol=0.0, equal_nan=True), (
            f"[{label}] differs from the in-memory result:\n{result - reference}"
        )
        print(f"[{label}] equals the in-memory result", flush=True)


def weight_matrix_options():
    points = write_geojson(
        "points.geojson",
        [feature(1.0, "Point", [0.25, 0.25]), feature(3.0, "Point", [0.75, 0.75]), feature(2.0, "Point", [3.25, 2.25])],
    )
    values = default_values()
    a_src = cell_areas(1.0, 4)
    for proxy in (None, points):
        name = "points" if proxy else "no proxy"
        # Conservation of the in-memory results (both modes)
        check_flux_and_mass(values, f"wm {name}", proxy=proxy, proxy_type="points")
        for flux in (False, True):
            data = values if flux else values * a_src
            label = f"wm {name} flux={flux}"
            memory = interpolate(data, flux=flux, proxy=proxy, proxy_type="points")
            path = tmp_path(f"wm_{name.replace(' ', '_')}_{flux}.nc")
            assert_same(
                interpolate(data, flux=flux, proxy=proxy, proxy_type="points", weight_matrix_path=path),
                memory,
                f"{label} created",
            )
            assert_same(
                interpolate(data, flux=flux, proxy=proxy, proxy_type="points", weight_matrix_path=path),
                memory,
                f"{label} reloaded",
            )
            src_grid, dst_grid = make_grid(1.0, 4), make_grid(0.5, 8)
            wm = src_grid.interpolate_horizontal(
                dst_grid=dst_grid,
                kind="Conservative",
                flux=flux,
                info=False,
                only_create_wm=True,
                proxy=proxy,
                proxy_type="points",
            )
            assert_same(interpolate(data, flux=flux, wm=wm), memory, f"{label} wm object")


def time_levels():
    n_times = max(3, SIZE)
    rng = np.random.default_rng(7)
    values = rng.uniform(0.5, 5.0, size=(n_times, 2, 4, 4))
    points = write_geojson(
        "points_tl.geojson", [feature(1.0, "Point", [1.25, 1.75]), feature(2.0, "Point", [1.75, 1.25])]
    )
    for method in ("Y", "T"):
        check_flux_and_mass(
            values, f"{n_times} times x 2 levels {method}", parallel_method=method, proxy=points, proxy_type="points"
        )


def precision():
    values = default_values()
    expected_flux = parent_field(values, 2)
    # Mass only in the src cell [1, 2]: any mass outside its 4 nested dst cells is a sliver leak
    single = np.zeros((4, 4))
    single[1, 2] = 5.0
    children = parent_field(single, 2) > 0
    grids = {"src": (0.1, 4), "dst": (0.05, 8), "lat0": 41.7}
    for label, kwargs, out_dtype in (
        ("float64 data and coordinates", {}, np.float64),
        ("float32 data", {"data_dtype": np.float32}, np.float32),
        ("float32 src coordinates", {"src_coord_dtype": np.float32}, np.float32),
        ("float32 dst coordinates", {"dst_coord_dtype": np.float32}, np.float32),
        (
            "float32 data and src coordinates",
            {"data_dtype": np.float32, "src_coord_dtype": np.float32},
            np.float32,
        ),
    ):
        # 0.1 deg cells starting at 41.7 deg: float32(41.7) != 41.7, so mixing float32 and float64 edges
        # without rounding them to the lowest dtype creates sliver overlaps with the neighbouring cells.
        # Rounded float32 edges move ~1e-6 deg, changing the cell areas used by the flux conversion by ~1e-5
        # relative to the float64 reference areas of the checks.
        rtol = 1e-4 if any(key.endswith("coord_dtype") for key in kwargs) else 1e-6
        result = check_flux_and_mass(values, label, total_rtol=rtol, **grids, **kwargs)
        leak = check_flux_and_mass(single, f"{label} single cell", total_rtol=rtol, **grids, **kwargs)
        if RANK != 0:
            continue
        for out in result[:2] + leak[:2]:
            assert out.dtype == out_dtype, f"[{label}] output dtype {out.dtype} is not {np.dtype(out_dtype)}"
        for name, out in (("mass", leak[0]), ("flux", leak[1])):
            assert np.all(out[0, 0][~children] == 0.0), f"[{label}] {name} leaked out of the nested cells:\n{out[0, 0]}"
        print(f"[{label}] {np.dtype(out_dtype)} output, no sliver leaks", flush=True)

    nn = interpolate(
        values, src=(0.1, 4), dst=(0.05, 8), lat0=41.7, kind="NearestNeighbour", n_neighbours=1,
        data_dtype=np.float32, src_coord_dtype=np.float32,
    )
    if RANK == 0:
        assert nn.dtype == np.float32, f"[NN float32] output dtype {nn.dtype} is not float32"
        assert np.array_equal(nn[0, 0], expected_flux.astype(np.float32)), f"[NN float32] wrong values:\n{nn[0, 0]}"
        print("[NN float32] float32 output equals the parent values", flush=True)


def keep_nan():
    values = default_values()
    values[1, 1] = np.nan
    a_src = cell_areas(1.0, 4)
    a_dst = cell_areas(0.75, 4)
    dst = (0.75, 4)
    nan_cells = np.zeros((4, 4), dtype=bool)
    # dst cells overlapping src [1,2)x[1,2): [0.75,1.5) and [1.5,2.25) on both axes
    nan_cells[1:3, 1:3] = True
    for flux in (False, True):
        data = values if flux else values * a_src
        label = f"keep_nan flux={flux}"
        kept = interpolate(data, dst=dst, flux=flux, keep_nan=True)
        path = tmp_path(f"wm_keep_nan_{flux}.nc")
        interpolate(data, dst=dst, flux=flux, keep_nan=True, weight_matrix_path=path)
        reloaded = interpolate(data, dst=dst, flux=flux, keep_nan=True, weight_matrix_path=path)
        dropped = interpolate(data, dst=dst, flux=flux, keep_nan=False)
        if RANK != 0:
            continue
        for name, result in (("in memory", kept), ("reloaded", reloaded)):
            assert np.array_equal(np.isnan(result[0, 0]), nan_cells), (
                f"[{label} {name}] NaN cells:\n{np.isnan(result[0, 0])}"
            )
        assert_same(reloaded, kept, f"{label} reloaded")
        assert not np.isnan(dropped).any(), f"[{label}] keep_nan=False gave NaN"
        # The dst domain [0,3]x[0,3] covers the src cells [0:3, 0:3] entirely
        expected = np.nansum((values * a_src)[0:3, 0:3])
        total = np.sum(dropped[0, 0] * (a_dst if flux else 1.0))
        assert np.isclose(total, expected, rtol=TOTAL_RTOL), f"[{label}] keep_nan=False total {total} != {expected}"
        # The cells not overlapping the NaN src cell are the same with both options
        assert np.allclose(kept[0, 0][~nan_cells], dropped[0, 0][~nan_cells], rtol=TOTAL_RTOL, atol=0.0)
        print(f"[{label}] NaN on the overlapping dst cells only; keep_nan=False conserved {total:.6e}", flush=True)


def main():
    weight_matrix_options()
    time_levels()
    precision()
    keep_nan()
    if RANK == 0:
        print("ALL CHECKS PASSED")


def test_interpolation_options():
    main()


@pytest.mark.parametrize("parallel_method", ["T", "Y", "X"])
def test_proxy_diagnostics_disabled_preserves_weights(tmp_path, parallel_method):
    """Omitting the flag and explicitly disabling it write only the matrix."""
    if SIZE > 1:
        pytest.skip("This test uses a pytest temporary directory local to each process.")
    src = make_grid(1.0, 4, parallel_method=parallel_method)
    dst = make_grid(0.5, 8, parallel_method=parallel_method)
    default_wm = src.interpolate_horizontal(
        dst, kind="Conservative", weight_matrix_path=str(tmp_path / "default.nc"), only_create_wm=True
    )
    disabled_wm = src.interpolate_horizontal(
        dst,
        kind="Conservative",
        weight_matrix_path=str(tmp_path / "disabled.nc"),
        only_create_wm=True,
        write_proxy_diagnostics=False,
    )
    for name in ("weight", "idx"):
        np.testing.assert_array_equal(default_wm.variables[name]["data"], disabled_wm.variables[name]["data"])
    assert {path.name for path in tmp_path.iterdir()} == {"default.nc", "disabled.nc"}


def test_proxy_diagnostics_request_validation(tmp_path):
    """An unsupported diagnostics request fails before writing any files."""
    if SIZE > 1:
        pytest.skip("This test uses a pytest temporary directory local to each process.")
    src = make_grid(1.0, 4)
    dst = make_grid(0.5, 8)
    path = str(tmp_path / "weights.nc")
    with pytest.raises(ValueError, match="requires conservative interpolation"):
        src.interpolate_horizontal(dst, weight_matrix_path=path, write_proxy_diagnostics=True)
    with pytest.raises(ValueError, match="weight_matrix_path"):
        src.interpolate_horizontal(dst, kind="Conservative", write_proxy_diagnostics=True)
    with pytest.raises(ValueError, match="proxy_names"):
        src.interpolate_horizontal(
            dst,
            kind="Conservative",
            weight_matrix_path=path,
            write_proxy_diagnostics=True,
            proxy_names=["unexpected"],
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("parallel_method", ["T", "Y", "X"])
def test_proxy_diagnostics_priority_order_crop_and_roundtrip(tmp_path, parallel_method):
    """Verify priority-order numbering, legend metadata, crop, bounds, FIDs, and cache reuse."""
    shared_dir = Path(COMM.bcast(str(tmp_path) if RANK == 0 else None, root=0))
    cat_raster_path = shared_dir / "corine.tif"
    pts_path = shared_dir / "corso_power_plants.geojson"
    if RANK == 0:
        # 4x4 source grid over [0, 4] x [0, 4]; 1 deg pixels with row 0 at lat [3, 4].
        # Put category 10 in FID 5 ([1,2]x[1,2]) & FID 6 ([1,2]x[2,3]),
        # and category 20 in FID 6 & FID 9 ([2,3]x[1,2]).
        import rasterio

        data = np.zeros((4, 4), dtype=np.uint8)
        # rasterio row 0 = lat [3, 4], row 1 = lat [2, 3], row 2 = lat [1, 2]
        data[2, 1] = 10  # FID 5
        data[2, 2] = 10  # FID 6
        data[1, 1] = 20  # FID 9
        with rasterio.open(
            cat_raster_path,
            "w",
            driver="GTiff",
            height=4,
            width=4,
            count=1,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_origin(0.0, 4.0, 1.0, 1.0),
        ) as dst_r:
            dst_r.write(data, 1)

        # Point proxy covers FID 5 ([1,2]x[1,2]), overlapping categorical proxy #2.
        payload = {
            "type": "FeatureCollection",
            "crs": CRS84,
            "features": [feature(1.0, "Point", [1.25, 1.25])],
        }
        pts_path.write_text(json.dumps(payload), encoding="utf-8")
    COMM.Barrier()

    options = dict(comm=COMM, parallel_method=parallel_method, n_times=SIZE)
    src = make_grid(1.0, 4, **options)
    # Destination spans [1, 4] x [1, 3] (source rows 1..3, cols 1..2).
    # Dropping destination cells inside source FID 10 leaves a hole:
    #   row 1: FID 5 -> 1 (points, overlapping proxy 2), FID 6 -> 2 (cat 10)
    #   row 2: FID 9 -> 3 (cat 20, same type as proxy 2), FID 10 -> -1
    #   row 3: FID 13 -> 0 (area_fallback), FID 14 -> 0 (area_fallback)
    dst = nes.create_nes(
        comm=COMM,
        info=False,
        projection="regular",
        parallel_method=parallel_method,
        times=src.get_full_times(),
        lat_orig=1.0,
        lon_orig=1.0,
        inc_lat=0.5,
        inc_lon=0.5,
        n_lat=6,
        n_lon=4,
    )
    dst.create_shapefile()
    # Drop destination cells inside source FID 10 (lat [2, 3], lon [2, 3]):
    # dst rows 2, 3 and cols 2, 3 -> dst FIDs 10, 11, 14, 15.
    dst.shapefile = dst.shapefile.drop(index=[10, 11, 14, 15], errors="ignore")

    proxies = [
        ("points", str(pts_path), None, None),
        ("raster_categorical", str(cat_raster_path), [10]),
        ("raster_categorical", str(cat_raster_path), [20]),
    ]
    proxy_names = [
        "corso_power_plants",
        "corine_industrial_land_use",
        "corine_urban_land_use",
    ]

    wm_omitted = str(shared_dir / f"Weight_Matrix_test_{parallel_method}_omitted.nc")
    wm_false = str(shared_dir / f"Weight_Matrix_test_{parallel_method}_false.nc")
    wm_true = str(shared_dir / f"Weight_Matrix_test_{parallel_method}_true.nc")
    diag_true = shared_dir / f"Proxy_Diagnostics_test_{parallel_method}_true.nc"

    res_omitted = src.interpolate_horizontal(
        dst, kind="Conservative", weight_matrix_path=wm_omitted, only_create_wm=True, proxy=proxies
    )
    res_false = src.interpolate_horizontal(
        dst,
        kind="Conservative",
        weight_matrix_path=wm_false,
        only_create_wm=True,
        proxy=proxies,
        write_proxy_diagnostics=False,
    )
    res_true = src.interpolate_horizontal(
        dst,
        kind="Conservative",
        weight_matrix_path=wm_true,
        only_create_wm=True,
        proxy=proxies,
        write_proxy_diagnostics=True,
        proxy_names=proxy_names,
    )

    if RANK == 0:
        # Omitted and False create no diagnostic sidecar; weights & indices are identical.
        assert not (shared_dir / f"Proxy_Diagnostics_test_{parallel_method}_omitted.nc").exists()
        assert not (shared_dir / f"Proxy_Diagnostics_test_{parallel_method}_false.nc").exists()
        assert diag_true.is_file()
        for var_name in ("weight", "idx"):
            np.testing.assert_array_equal(
                res_omitted.variables[var_name]["data"], res_false.variables[var_name]["data"]
            )
            np.testing.assert_array_equal(
                res_omitted.variables[var_name]["data"], res_true.variables[var_name]["data"]
            )

        # Reopen with NES and verify cropped coordinates, bounds, dtype, codes, legend, and FIDs.
        reopened = nes.open_netcdf(str(diag_true), comm=MPI.COMM_SELF)
        reopened.load()
        assert reopened.variables["proxy_code"]["data"].dtype == np.dtype("int8")
        assert reopened.variables["proxy_code"]["data"].shape == (1, 1, 3, 2)
        assert reopened.variables["source_fid"]["data"].shape == (1, 1, 3, 2)

        expected_codes = np.array([[1, 2], [3, -1], [0, 0]], dtype=np.int8)
        expected_fids = np.array([[5, 6], [9, 10], [13, 14]], dtype=np.int64)
        np.testing.assert_array_equal(reopened.variables["proxy_code"]["data"][0, 0], expected_codes)
        np.testing.assert_array_equal(reopened.variables["source_fid"]["data"][0, 0], expected_fids)

        np.testing.assert_allclose(reopened.lat["data"], src._full_lat["data"][1:4])
        np.testing.assert_allclose(reopened.lon["data"], src._full_lon["data"][1:3])
        np.testing.assert_allclose(reopened.lat_bnds["data"], src._full_lat_bnds["data"][1:4])
        np.testing.assert_allclose(reopened.lon_bnds["data"], src._full_lon_bnds["data"][1:3])

        with Dataset(diag_true) as ds:
            pvar = ds.variables["proxy_code"]
            assert pvar.dtype == np.dtype("int8")
            assert list(pvar.flag_values) == [-1, 1, 2, 3, 0]
            assert pvar.flag_meanings == (
                "outside_domain corso_power_plants corine_industrial_land_use "
                "corine_urban_land_use area_fallback"
            )
            assert pvar.legend == (
                "0-area_fallback, 1-corso_power_plants, "
                "2-corine_industrial_land_use, 3-corine_urban_land_use"
            )
            assert int(pvar.outside_domain_code) == -1
            assert "outside_domain" in pvar.comment

    # A cached matrix without diagnostics is reused unchanged: only a warning is raised.
    wm_mtime_before = os.path.getmtime(wm_omitted) if RANK == 0 else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        src.interpolate_horizontal(
            dst,
            kind="Conservative",
            weight_matrix_path=wm_omitted,
            only_create_wm=True,
            proxy=proxies,
            write_proxy_diagnostics=True,
        )
    if RANK == 0:
        assert any("without proxy diagnostics" in str(w.message) for w in caught)
        assert not (shared_dir / f"Proxy_Diagnostics_test_{parallel_method}_omitted.nc").exists()
        assert os.path.getmtime(wm_omitted) == wm_mtime_before
    COMM.Barrier()


@pytest.mark.parametrize("parallel_method", ["T", "Y", "X"])
def test_collect_proxy_decisions(tmp_path, parallel_method):
    """Capture priority and fallback even when the weights cannot show them."""
    shared_path = Path(COMM.bcast(str(tmp_path) if RANK == 0 else None, root=0))
    high = shared_path / "high.geojson"
    low = shared_path / "low.geojson"
    if RANK == 0:
        for path, boxes in (
            (high, [(1.1, 1.1, 1.4, 1.4), (2.1, 2.1, 2.4, 2.4)]),
            (low, [(1.1, 1.1, 1.4, 1.4), (1.6, 1.6, 1.9, 1.9), (2.1, 1.1, 2.4, 1.4)]),
        ):
            payload = {
                "type": "FeatureCollection",
                "crs": CRS84,
                "features": [feature(1.0, "Polygon", rect(*box)) for box in boxes],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
    COMM.Barrier()
    options = dict(comm=COMM, parallel_method=parallel_method, n_times=SIZE)
    src = make_grid(1.0, 4, **options)
    if RANK != 0:
        # Grids read from file hold the full coordinates on rank zero only
        src._full_lat = src._full_lon = None
    dst = make_grid(0.5, 4, lat0=1.0, lon0=1.0, **options)
    # Omit the high-priority feature's destinations in source FID 5,
    # and all destinations in source FID 10 (a hole in the crop).
    dst.shapefile = dst.shapefile.drop(index=[0, 10, 11, 14, 15], errors="ignore")
    proxies = [("polygons", str(path), None, None) for path in (high, low)]

    reference = create_conservative_weights(src, dst, proxies=proxies)
    wm_path = str(shared_path / f"wm_decisions_{parallel_method}.nc")
    matrix = create_conservative_weights(
        src, dst, wm_path=wm_path, proxies=proxies, collect_proxy_diagnostics=True
    )
    if RANK == 0:
        diagnostic = nes.open_netcdf(wm_path[:-3] + "_proxy_diagnostics.nc", comm=MPI.COMM_SELF)
        diagnostic.load()
        # Crop rows 1-2, columns 1-2 of the 4x4 source: FIDs [[5, 6], [9, 10]]
        np.testing.assert_array_equal(diagnostic.variables["proxy_code"]["data"][0, 0], [[1, 2], [0, -1]])
        np.testing.assert_array_equal(diagnostic.variables["source_fid"]["data"][0, 0], [[5, 6], [9, 10]])
        weights = matrix.variables["weight"]["data"]
        indices = matrix.variables["idx"]["data"]
        assert not np.any((indices == 5) & (weights > 0))
        for name in ("weight", "idx"):
            np.testing.assert_array_equal(matrix.variables[name]["data"], reference.variables[name]["data"])
    else:
        assert matrix is True


if __name__ == "__main__":
    main()
