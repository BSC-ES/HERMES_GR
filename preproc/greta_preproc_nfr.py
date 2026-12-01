#!/usr/bin/env python

# Copyright 2018-2026 Earth Sciences Department, Barcelona Supercomputing Center (BSC-CNS)
#
# This file is part of HERMES_GR.
#
# Licensed under the Apache License, Version 2.0. See LICENSE for details.

"""Pre-process GRETA emissions by selected NFR activity categories.

Regular air pollutants are read from the 2022 and 2030 NFR inventories.
NMVOC and PM2.5 speciation factors are looked up using the GNFR category
associated with each NFR activity. The 2022 GHG workflow writes CO2 and CH4.
All outputs retain the native ETRS89 / LAEA Europe grid.
"""

import argparse
import os
from datetime import datetime

import nes
import numpy as np
import pandas as pd

ORIGINAL_DIR = os.path.join(os.path.dirname(__file__), "greta_preproc_original_files")
ORIGINAL_FILES = {
    2022: "2022_Sub2024_Condensables_Inland_NFR_Greta1.6.0.1.nc",
    2030: "2030_Sub2024_WM_20250306_Condensables_Inland_NFR_Greta1.6.0.1.nc",
}
GHG_ORIGINAL_FILE = os.path.join(
    ORIGINAL_DIR, "2022_Sub2026_GHG_NFR_Greta1.7.1.1.nc"
)
# The preprocessor adds ``yearly_mean`` and the pollutant/category directories.
OUTPUT_PATH = "/esarchive/recon/uba_germany/gretav1.6.0.1"
# OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "greta_preproc_output_files")
# Keep input tables alongside the GRETA files for a portable workflow.
_INPUT_DIR = ORIGINAL_DIR
NMVOC_SPLIT_PATH = os.path.join(
    _INPUT_DIR, "NMVOC_split_for_CAMS-REG-v81_KO_melt_20251020_v2.csv"
)
PM_SPLIT_PATH = os.path.join(_INPUT_DIR, "PM_split_for_CAMS-REG-v81.csv")

YEAR_FOR_SPLITS = 2022
NFR_TO_GNFR = {
    "1A4ai": "C",
    "1A4bi": "C",
    "1A4ci": "C",
    "1A3bi": "F1",
    "1A3bii": "F2",
    "1A3biii": "F2",
    "1A3biv": "F1",
    "1A3bv": "F4",
    "1A3bvi": "F4",
    "1A3bvii": "F4",
}
NFR_CATEGORIES = frozenset(NFR_TO_GNFR)
AIR_POLLUTANTS = {"NOX", "NMVOC", "CO", "SO2", "NH3", "PM10", "PM2_5"}
GHG_POLLUTANTS = {"CO2", "CH4"}
# Both supported inventory years are non-leap years.
SECONDS_PER_YEAR = 365.0 * 24 * 60 * 60
AIR_POLLUTANT_REFERENCE = (
    "Feigenspan, S. (2026). Gridded emissions of air pollutants for Germany "
    "[Dataset]. Zenodo. https://doi.org/10.5281/zenodo.23467497"
)


def _read_csv(path, sep):
    """Read a delimited text file after checking that it exists.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the CSV or semicolon-separated input file.
    sep : str
        Fixed delimiter: ``;`` for CAMS-REG and ``,`` for split tables.

    Returns
    -------
    pandas.DataFrame
        Parsed table using the explicitly specified delimiter.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not point to a file.
    """
    # Delimiters are fixed by the known input formats, not inferred.
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep=sep)


def _column(df, name):
    """Find a DataFrame column by case-insensitive, whitespace-trimmed name.

    Parameters
    ----------
    df : pandas.DataFrame
        Table whose columns are searched.
    name : str
        Required column name.

    Returns
    -------
    str
        The original column label matching ``name``.

    Raises
    ------
    ValueError
        If no matching column is present.
    """
    lookup = {str(col).strip().lower(): col for col in df.columns}
    if name.lower() not in lookup:
        raise ValueError(f"Required column {name!r} missing; found {list(df.columns)!r}")
    return lookup[name.lower()]


def _split_factor(path, species_column, species_code, sector, table=None):
    """Look up one country-, year-, and sector-specific species fraction.

    Parameters
    ----------
    path : str or os.PathLike
        Path to an NMVOC or PM split-factor table.
    species_column : str
        Column containing the split species code, such as ``vcode`` or
        ``pmcode``.
    species_code : str
        Species identifier to look up.
    sector : str
        GNFR category to look up.
    table : pandas.DataFrame, optional
        Previously loaded split-factor table.

    Returns
    -------
    float or None
        The unique DEU factor for ``YEAR_FOR_SPLITS``, or ``None`` if no row
        matches the requested species and sector.

    Raises
    ------
    ValueError
        If multiple distinct factors match the lookup.
    """
    # Reuse the split table instead of reopening it for every species.
    df = _read_csv(path, sep=",") if table is None else table
    iso_col, year_col = _column(df, "ISO3"), _column(df, "year")
    sector_col, species_col = _column(df, "gnfr"), _column(df, species_column)
    factor_col = _column(df, "fr")
    # The same 2022 reference factors are used for each GRETA inventory year.
    # The sector and species filters select one number for this specific split.
    selected = df[
        (df[iso_col].astype(str).str.upper() == "DEU") &
        (pd.to_numeric(df[year_col], errors="coerce") == YEAR_FOR_SPLITS) &
        (df[sector_col].astype(str).str.upper() == sector.upper()) &
        (df[species_col].astype(str).str.lower() == species_code.lower())
    ]
    if selected.empty:
        return None
    factors = pd.to_numeric(selected[factor_col], errors="coerce").dropna().unique()
    if len(factors) != 1:
        raise ValueError(
            f"Expected one DEU {YEAR_FOR_SPLITS} factor for {species_code}/{sector}; "
            f"found {factors.tolist()}"
        )
    return float(factors[0])


def _output_pollutant(code):
    """Map a GRETA pollutant code to the HERMES_GR pollutant name.

    Parameters
    ----------
    code : str
        Pollutant suffix from a GRETA variable name.

    Returns
    -------
    str
        HERMES_GR name, with NOX, PM2.5, and SO2 mapped to their conventions.
    """
    name = code.upper()
    if name in {"NOX", "NOX_NO2"}:
        return "nox_no2"
    if name in {"PM2.5", "PM2_5", "PM25"}:
        return "pm25"
    if name in {"SOX", "SO2"}:
        return "sox"
    return name.lower()


def _voc_output_name(code):
    """Convert a VOC split-table code to a zero-padded output name.

    Parameters
    ----------
    code : str
        VOC code, for example ``v01``.

    Returns
    -------
    str
        HERMES_GR VOC name, for example ``voc01``.

    Raises
    ------
    ValueError
        If ``code`` contains no digits.
    """
    code = str(code).strip().lower()
    digits = "".join(char for char in code if char.isdigit())
    if not digits:
        raise ValueError(f"Unrecognized GEIA VOC code: {code!r}")
    return f"voc{int(digits):02d}"


def _write_variable(input_path, output_path, year, source_name, output_name,
                    sector, fraction=1.0, crs="EPSG:3035", inventory=None,
                    category_type="NFR",
                    inventory_source="GRETA v1.6.0.1",
                    references=AIR_POLLUTANT_REFERENCE):
    """Write one pollutant-sector output on the native GRETA grid.

    GRETA values are treated as annual kt per cell. The selected field is
    multiplied by ``fraction`` and converted to an annual mass flux in
    kg m-2 s-1. NES receives the source CRS and coordinate information because
    the input files do not carry those metadata themselves.

    Parameters
    ----------
    input_path : str or os.PathLike
        Source GRETA NetCDF file.
    output_path : str or os.PathLike
        Destination HERMES_GR NetCDF file. Existing files are left unchanged.
    year : int
        Inventory year assigned to the annual time interval.
    source_name : str
        GRETA variable to load, such as ``E_1A3bi_CO``.
    output_name : str
        HERMES_GR variable name to write.
    sector : str
        Inventory activity category represented in the output.
    fraction : float, optional
        Scalar factor applied to the source field, by default 1.0.
    crs : str, optional
        Source CRS identifier, by default ``EPSG:3035``.
    inventory : nes.Nes, optional
        Open source inventory whose grid and cell areas can be reused.
        Its variables are restored after writing; the caller closes it.
    category_type : str, optional
        Category system used in metadata, normally ``NFR``.
    inventory_source : str, optional
        Source inventory name and version stored in the output metadata.
    references : str or None, optional
        Citation stored in the output metadata. Use ``None`` when no verified
        citation is available for the input product.

    Returns
    -------
    None
        The output is written to disk. If it already exists, the function
        returns without writing.
    """
    # A previous run may already have created this output; leave it untouched.
    if os.path.exists(output_path):
        return
    # A shared NES object retains grid geometry and areas between outputs.
    # Only close objects opened here; the yearly loop owns shared objects.
    owns_inventory = inventory is None
    if owns_inventory:
        inventory = nes.open_netcdf(
            input_path,
            # GRETA coordinate variables lack CRS and unit metadata in the
            # source.
            crs=crs,
            coordinate_names={"x": "LON", "y": "LAT"},
            coordinate_units={"x": "m", "y": "m"},
            time_exception=True,
            parallel_method="Y",
        )
    # Writing temporarily replaces variables; retain the source lookup.
    source_variables = inventory.variables
    try:
        if source_name not in inventory.variables:
            raise KeyError(f"GRETA variable {source_name!r} not found in {input_path}")
        inventory.load(source_name)
        data = np.asarray(inventory.variables[source_name]["data"], dtype=np.float64)
        # Cell area is needed because GRETA stores mass per cell, while HERMES
        # expects mass per area and per second.
        area = inventory.cell_measures.get("cell_area", {}).get("data")
        if area is None:
            inventory.calculate_grid_area()
            area = inventory.cell_measures["cell_area"]["data"]
        area = np.asarray(area, dtype=np.float64)
        # Convert annual kt/cell to annual mean kg m-2 s-1 after applying the
        # subsector or chemical-speciation fraction.
        flux = data * float(fraction) * 1.0e6 / area / SECONDS_PER_YEAR

        # Keep the source variable's metadata, then replace its name,
        # description, units, and values for this output.
        metadata = dict(inventory.variables[source_name])
        metadata.update({
            "data": flux,
            "units": "kg.m-2.s-1",
            "description": (
                f"GRETA annual {output_name} emissions, {category_type} {sector}, "
                f"Germany, {year}; split factor {fraction:.12g}"
            ),
            "short_name": output_name,
        })
        # Write one pollutant variable per file, matching the other
        # inventories.
        inventory.variables = {output_name: metadata}
        start, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
        # The source files have no time coordinate; describe them as annual
        # totals.
        inventory.set_time([start])
        inventory.set_time_bnds([[start, end]])
        inventory.global_attrs["Conventions"] = "CF-1.7"
        inventory.global_attrs["title"] = (
            f"GRETA Germany emissions, {category_type} {sector}"
        )
        inventory.global_attrs["source"] = inventory_source
        if references is not None:
            inventory.global_attrs["references"] = references
        inventory.global_attrs["source_file"] = os.path.basename(input_path)
        inventory.global_attrs["comment"] = (
            "Native ETRS89 / LAEA Europe grid (EPSG:3035); annual kt/cell "
            "converted to kg m-2 s-1."
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # Keep outputs uncompressed as requested for the archive workflow.
        inventory.to_netcdf(output_path, compression_level=0)
    finally:
        # Restore source metadata for the next pollutant and release its data
        # so memory use does not grow with the number of generated files.
        inventory.variables = source_variables
        if source_name in source_variables:
            source_variables[source_name]["data"] = None
        if owns_inventory:
            inventory.close()


def greta_preproc(original_dir=ORIGINAL_DIR, output_path=OUTPUT_PATH,
                  years=(2022, ), nmvoc_split_path=NMVOC_SPLIT_PATH,
                  pm_split_path=PM_SPLIT_PATH, overwrite=False):
    """Create annual HERMES_GR files for selected GRETA NFR categories.

    The ten selected NFR categories are preserved as reported. The NFR-to-GNFR
    mapping is used only to select NMVOC and PM2.5 speciation factors; it does
    not redistribute emissions between NFR categories.

    Parameters
    ----------
    original_dir : str or os.PathLike, optional
        Directory containing the 2022 and 2030 input files, or one input file.
    output_path : str or os.PathLike, optional
        Inventory root. Outputs are written beneath ``yearly_mean``.
    years : iterable of int, optional
        Inventory years to process. Supported values are 2022 and 2030.
    nmvoc_split_path : str or os.PathLike, optional
        CSV with country-, year-, GNFR-, and species-dependent NMVOC factors.
    pm_split_path : str or os.PathLike, optional
        CSV with country-, year-, GNFR-, and component-dependent PM factors.
    overwrite : bool, optional
        Replace existing files when True; otherwise skip them.

    Returns
    -------
    bool
        True when processing completes.

    Raises
    ------
    FileNotFoundError
        If an input inventory or split-factor table is missing.
    ValueError
        If a year or split-factor lookup is invalid.
    """
    nmvoc_df = _read_csv(nmvoc_split_path, sep=",")
    pm_df = _read_csv(pm_split_path, sep=",")

    # Only Germany's 2022 factors are specified for these inventories.
    for table in (nmvoc_df, pm_df):
        iso_col = _column(table, "ISO3")
        year_col = _column(table, "year")
        selected = (
            (table[iso_col].astype(str).str.upper() == "DEU")
            & (pd.to_numeric(table[year_col], errors="coerce") == YEAR_FOR_SPLITS)
        )
        table.drop(index=table.index[~selected], inplace=True)
    voc_col = _column(nmvoc_df, "vcode")
    pm_col = _column(pm_df, "pmcode")

    years = tuple(years)
    input_is_file = os.path.isfile(original_dir)
    if input_is_file:
        basename = os.path.basename(original_dir)
        input_years = [year for year, filename in ORIGINAL_FILES.items()
                       if filename == basename]
        if not input_years:
            raise ValueError(f"Unsupported GRETA NFR input file: {basename}")
        if years != (input_years[0],):
            raise ValueError(f"Input file is for {input_years[0]}; request only that year.")

    for year in years:
        filename = ORIGINAL_FILES.get(year)
        if filename is None:
            raise ValueError(f"Unsupported GRETA year {year}; expected 2022 or 2030.")
        input_path = original_dir if input_is_file else os.path.join(original_dir, filename)
        if not os.path.isfile(input_path):
            raise FileNotFoundError(input_path)

        inventory = nes.open_netcdf(
            input_path,
            crs="EPSG:3035",
            coordinate_names={"x": "LON", "y": "LAT"},
            coordinate_units={"x": "m", "y": "m"},
            time_exception=True,
            parallel_method="Y",
        )
        try:
            for source_name in list(inventory.variables):
                # A two-part split preserves underscores in pollutant names
                # such as PM2_5: E_1A3bi_PM2_5 -> E, 1A3bi, PM2_5.
                parts = source_name.split("_", 2)
                if len(parts) != 3 or parts[0] != "E":
                    continue
                nfr_category, pollutant_code = parts[1], parts[2].upper()
                if nfr_category not in NFR_CATEGORIES:
                    continue
                if pollutant_code not in AIR_POLLUTANTS:
                    continue

                pollutant = _output_pollutant(pollutant_code)
                gnfr_category = NFR_TO_GNFR[nfr_category]
                print(
                    f"Processing GRETA {year} {source_name} -> "
                    f"{pollutant} NFR {nfr_category}"
                )
                output_pollutants = [(pollutant, 1.0)]

                # Keep the original NFR activity; GNFR selects only the
                # chemical-speciation factor for this activity.
                if pollutant == "nmvoc":
                    for code in sorted(nmvoc_df[voc_col].dropna().astype(str).unique()):
                        factor = _split_factor(
                            nmvoc_split_path,
                            "vcode",
                            code,
                            gnfr_category,
                            table=nmvoc_df,
                        )
                        if factor is not None:
                            output_pollutants.append((_voc_output_name(code), factor))
                elif pollutant == "pm25":
                    for code in sorted(pm_df[pm_col].dropna().astype(str).unique()):
                        factor = _split_factor(
                            pm_split_path,
                            "pmcode",
                            code,
                            gnfr_category,
                            table=pm_df,
                        )
                        if factor is not None:
                            output_pollutants.append((code.lower(), factor))

                for output_name, fraction in output_pollutants:
                    output_file = os.path.join(
                        output_path,
                        "yearly_mean",
                        f"{output_name}_nfr_{nfr_category}",
                        f"{output_name}_{year}.nc",
                    )
                    if overwrite and os.path.exists(output_file):
                        os.remove(output_file)
                    _write_variable(
                        input_path,
                        output_file,
                        year,
                        source_name,
                        output_name,
                        nfr_category,
                        fraction,
                        inventory=inventory,
                        category_type="NFR",
                    )
        finally:
            inventory.close()
    return True


def greta_ghg_preproc(
    original_file=GHG_ORIGINAL_FILE,
    output_path=OUTPUT_PATH,
    year=2022,
    overwrite=False,
):
    """Pre-process CO2 and CH4 from the 2022 GRETA NFR GHG inventory.

    The selected NFR categories are retained as reported. N2O and all
    unrequested NFR categories are skipped.

    Parameters
    ----------
    original_file : str or os.PathLike, optional
        Path to ``2022_Sub2026_GHG_NFR_Greta1.7.1.1.nc``.
    output_path : str or os.PathLike, optional
        GRETA inventory root. Outputs are placed beneath ``yearly_mean``.
    year : int, optional
        Inventory year. The configured GHG inventory is for 2022 only.
    overwrite : bool, optional
        Replace existing files when True; otherwise skip them.

    Returns
    -------
    bool
        True when processing completes.

    Raises
    ------
    FileNotFoundError
        If the GHG input file is missing.
    ValueError
        If a year other than 2022 is requested.
    """
    if year != 2022:
        raise ValueError("The configured GRETA NFR GHG inventory is available for 2022 only.")
    if not os.path.isfile(original_file):
        raise FileNotFoundError(original_file)

    inventory = nes.open_netcdf(
        original_file,
        crs="EPSG:3035",
        coordinate_names={"x": "LON", "y": "LAT"},
        coordinate_units={"x": "m", "y": "m"},
        time_exception=True,
        parallel_method="Y",
    )
    try:
        for source_name in list(inventory.variables):
            # The NFR GHG inventory uses the same E_<activity>_<pollutant>
            # field naming convention as the regular NFR inventory.
            parts = source_name.split("_", 2)
            if len(parts) != 3 or parts[0] != "E":
                continue
            nfr_category, pollutant_code = parts[1], parts[2].upper()
            if nfr_category not in NFR_CATEGORIES:
                continue
            if pollutant_code not in GHG_POLLUTANTS:
                continue

            pollutant = _output_pollutant(pollutant_code)
            output_file = os.path.join(
                output_path,
                "yearly_mean",
                f"{pollutant}_nfr_{nfr_category}",
                f"{pollutant}_{year}.nc",
            )
            if overwrite and os.path.exists(output_file):
                os.remove(output_file)
            _write_variable(
                original_file,
                output_file,
                year,
                source_name,
                pollutant,
                nfr_category,
                inventory=inventory,
                category_type="NFR",
                inventory_source="GRETA v1.7.1.1",
                references=None,
            )
    finally:
        inventory.close()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-process the GRETA NFR inventory.")
    parser.add_argument(
        "--ghg",
        action="store_true",
        help="Process CO2 and CH4 from the 2022 NFR GHG inventory.",
    )
    args = parser.parse_args()
    if args.ghg:
        greta_ghg_preproc()
    else:
        greta_preproc()
