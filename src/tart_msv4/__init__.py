"""TART visibility HDF5 files as Measurement Set v4 xarray DataTrees.

>>> import xarray as xr
>>> dt = xr.open_datatree("vis_2026-06-09_08_11_43.476804.hdf", engine="tart")

The package exports :func:`~tart_msv4.backend.open_tart`, which opens the files of one observation as one
DataTree, and :func:`~tart_msv4.schema.build_msv4_groups`, which assembles the MSv4 groups from arrays
already in memory.
"""

from typing import Any

__version__ = "0.1.2"

__all__ = ["__version__", "build_msv4_groups", "open_tart"]


def __getattr__(name: str) -> Any:
    # Lazy: xarray imports this package whenever it resolves any engine, and the schema pulls in pyerfa.
    # open_tart is lazy too, so `import tart_msv4.geometry` does not drag in xarray/pandas.
    if name == "open_tart":
        from tart_msv4.backend import open_tart

        return open_tart
    if name == "build_msv4_groups":
        from tart_msv4.schema import build_msv4_groups

        return build_msv4_groups
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
