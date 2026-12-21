[![Software DOI](https://img.shields.io/badge/Software_DOI-10.5281%2Fzenodo.24716144-blue)](https://doi.org/10.5281/zenodo.24716144)
[![Latest release](https://img.shields.io/github/v/release/BSC-ES/NES?label=Latest%20release)](https://github.com/BSC-ES/NES/releases)
[![PyPI version](https://img.shields.io/pypi/v/nes)](https://pypi.org/project/NES/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

# NES

## About

NES (NetCDF for Earth Science) is an open-source Python library for reading,
creating, writing and processing NetCDF datasets in Earth science. It provides
support for structured grids and point data, with domain decomposition for
parallel I/O and numerical operations using MPI.

## How to install

Use the following command to install the library:

    pip install nes

Read the [FAQ](https://github.com/BSC-ES/NES/wiki/FAQ) if you
encounter any problems. If they do not resolve your issues, please
contact the developers.

## How to run

For installation guidance, usage instructions, tutorials, and CLI documentation,
see the [GitHub wiki](https://github.com/BSC-ES/NES/wiki).

Calculate totals over all time steps, levels and grid cells:

```bash
nes total -i input.nc
nes total -i input.nc -l NOx CO
```

Omit `-l` to include all data variables. Each line prints the variable name,
total and original units. NaNs are ignored; no unit conversion or area/time
integration is applied. Missing units are shown as `unknown units`.

## Package layout

The base class lives in `nes.default_nes`, concrete grids and observation layouts
in `nes.projections`, output adapters in `nes.formats`, and numerical operations
in `nes.methods`. Public imports such as `from nes import Nes, LatLonNes` remain
unchanged. Internal imports must use the new module paths.

## Releases

Stable source releases are available on [GitHub](https://github.com/BSC-ES/NES/releases).
NES is distributed under the **Apache License 2.0**; see the
[LICENSE](LICENSE) file. The software is archived on Zenodo under the
[Concept DOI](https://doi.org/10.5281/zenodo.24716144), which covers all
versions.

## How to cite

If you use NES in your research, please cite the software as follows:

> Tena, C., Gehlen, J., Rizza, L., Vilanova Cortezón, A., & Piñero Megías, C. (2026).
> NES (NetCDF for Earth Science) (version v1.3.12). Zenodo.
> https://doi.org/10.5281/zenodo.24716144
