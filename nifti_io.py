"""A lens as a NIfTI file and back, placed through mikro's coordinate graph.

A dataset's axes are slowest-first (z, y, x); NIfTI's (i, j, k) are fastest-first, so
every matrix crossing the two is conjugated by ``REVERSE`` (as in nifti-converter).
Both put a voxel's centre at its integer index: no half-voxel shift.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pint
from mikro.api.schema import AxisType

REVERSE = np.eye(3)[::-1]

_UNITS = pint.UnitRegistry()

# How far to fetch the graph: lens -> grid -> world -> world -> grid is already four.
GRAPH_DEPTH = 8
# Where to look for a lens' own world: lens -> grid -> world, or a derivation more.
HOME_DEPTHS = (4, GRAPH_DEPTH)


def world_affine(affine: Any) -> list[list[float]]:
    """A 4x4 RAS affine as the 3x4 ``[P M P | P t]`` over (z, y, x) (nifti-converter's)."""
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"A NIfTI affine is 4x4, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("The affine has non-finite entries")
    linear = REVERSE @ matrix[:3, :3] @ REVERSE
    translation = REVERSE @ matrix[:3, 3]
    return np.hstack([linear, translation[:, None]]).tolist()


def nifti_affine(world: Any) -> np.ndarray:
    """The inverse of `world_affine`: a 3x4 over (z, y, x) as a 4x4 over (i, j, k)."""
    matrix = np.asarray(world, dtype=float)
    affine = np.eye(4)
    affine[:3, :3] = REVERSE @ matrix[:3, :3] @ REVERSE
    affine[:3, 3] = REVERSE @ matrix[:3, 3]
    return affine


def mm_per_unit(unit: str | None) -> float:
    """A length unit (any pint spelling) in millimetres, FreeSurfer's RAS unit."""
    try:
        return float(_UNITS.Quantity(1.0, str(unit)).to("millimeter").magnitude)
    except Exception as error:
        raise ValueError(f"Cannot express {unit!r} in millimetres") from error


def is_length(unit: str | None) -> bool:
    if unit is None:
        return False
    try:
        mm_per_unit(unit)
    except ValueError:
        return False
    return True


def voxel_volume_mm3(affine: Any) -> float:
    """One voxel's volume; right for oblique and sheared grids too."""
    return float(abs(np.linalg.det(np.asarray(affine, dtype=float)[:3, :3])))


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


def _type(axis: Any) -> str:
    value = getattr(axis, "type", None)
    return str(getattr(value, "value", value))


def space_axes(system: Any) -> tuple[str, ...]:
    """A system's SPACE axes, slowest first."""
    axes = sorted(system.axes, key=lambda a: a.order)
    return tuple(a.name for a in axes if _type(a) == AxisType.SPACE.value)


def is_world(system: Any) -> bool:
    """Three SPACE axes, every one with a unit FreeSurfer can read."""
    axes = [a for a in system.axes if _type(a) == AxisType.SPACE.value]
    return len(axes) == 3 and all(is_length(a.unit) for a in axes)


def world_unit(system: Any) -> str:
    units = {mm_per_unit(a.unit) for a in system.axes if _type(a) == AxisType.SPACE.value}
    if len(units) != 1:
        raise ValueError(f"'{system.name}' has differently scaled units on its space axes")
    return next(a.unit for a in system.axes if _type(a) == AxisType.SPACE.value)


@dataclass(frozen=True)
class Grid:
    """A lens' voxels as FreeSurfer sees them: a 4x4 into ``world``, in mm."""

    lens: Any
    world: Any
    affine: np.ndarray


def lens_space(lens: Any) -> Any:
    space = getattr(lens, "coordinate_system", None)
    if space is None:
        raise ValueError(f"'{lens.label}' carries no coordinate system")
    return space


def home_world(lens: Any, mikro: Any) -> tuple[Any, Any]:
    """The nearest world the lens reaches (fewest hops, then lowest id), and the graph.

    Shallow first: a shared world (MNI) drags in the whole cohort at full depth.
    """
    space = lens_space(lens)
    for depth in HOME_DEPTHS:
        graph = space.graph(max_depth=depth, mikro=mikro)
        ranked = []
        for system in graph.systems:
            if str(system.id) == str(space.id) or not is_world(system):
                continue
            try:
                hops = len(space.path_to(system, graph=graph, mikro=mikro))
            except ValueError:
                continue
            ranked.append((hops, int(system.id) if str(system.id).isdigit() else 0, system))
        if ranked:
            ranked.sort(key=lambda entry: entry[:2])
            return ranked[0][2], graph
    raise ValueError(
        f"'{lens.label}' is not placed in a physical space: convert it with "
        "nifti-converter, or calibrate it"
    )


def grid_affine(lens: Any, world: Any, graph: Any, mikro: Any) -> np.ndarray:
    """The lens' (z, y, x) voxels -> ``world`` in mm, as a NIfTI 4x4.

    Read off the composed map by probing the origin and each unit vector, so axes the
    map leaves out (a channel) drop away.
    """
    space = lens_space(lens)
    source = space_axes(space)
    target = space_axes(world)
    if len(source) != 3:
        raise ValueError(f"'{lens.label}' has {len(source)} space axes, not 3")
    try:
        mapping = space.axis_map_to(world, graph=graph, mikro=mikro)
        probes = np.vstack([np.zeros(3), np.eye(3)])
        mapped = mapping.apply(probes, input_axes=source, output_axes=target)
    except ValueError as error:
        raise ValueError(
            f"No transform path from '{lens.label}' into '{world.name}': register them first. "
            f"{error}"
        ) from error
    linear = (mapped[1:] - mapped[0]).T
    world34 = np.hstack([linear, mapped[0][:, None]]) * mm_per_unit(world_unit(world))
    affine = nifti_affine(world34)
    if abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError(f"'{lens.label}' maps degenerately into '{world.name}'")
    return affine


def grid_in(lens: Any, world: Any, graph: Any, mikro: Any) -> Grid:
    return Grid(lens, world, grid_affine(lens, world, graph, mikro))


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def volume(lens: Any) -> np.ndarray:
    """The lens' voxels as (z, y, x); any other axis must hold one position."""
    data = lens.xarray_data
    space = space_axes(lens_space(lens))
    wide = {str(d): int(data.sizes[d]) for d in data.dims if d not in space and data.sizes[d] > 1}
    if wide:
        raise ValueError(f"'{lens.label}' is more than one volume: {wide}; pick one with a lens")
    data = data.squeeze([d for d in data.dims if d not in space]).transpose(*space)
    return np.asarray(data.values)


# Integer types every FreeSurfer reader takes; anything else becomes int32 or float32.
NATIVE_INTS = (np.uint8, np.int16, np.int32)


def freesurfer_dtype(array: np.ndarray) -> np.ndarray:
    if array.dtype == bool:
        return array.astype(np.uint8)
    if np.issubdtype(array.dtype, np.floating):
        return array.astype(np.float32, copy=False)
    if array.dtype.type in NATIVE_INTS:
        return array
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(np.int32)
        if array.size and (array.min() < info.min or array.max() > info.max):
            raise ValueError(f"Values of {array.dtype} exceed int32")
        return array.astype(np.int32)
    raise ValueError(f"FreeSurfer cannot read {array.dtype} voxels")


def write_nifti(array: np.ndarray, affine: np.ndarray, path: Path) -> Path:
    """(z, y, x) voxels under ``affine``, written as (i, j, k), sform = scanner.

    The qform only when it says the same: it cannot shear, and nibabel would silently
    store the nearest rigid map instead.
    """
    array = freesurfer_dtype(array)
    img = nib.Nifti1Image(np.ascontiguousarray(array.transpose(2, 1, 0)), affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    if not np.allclose(img.get_qform(), affine, atol=1e-5):
        img.set_qform(None, code=0)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))
    return path


def write_grid(grid: Grid, path: Path) -> Path:
    return write_nifti(volume(grid.lens), grid.affine, path)


def read_nifti(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """A 3D NIfTI as (z, y, x) voxels and its 4x4 affine."""
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim > 3:
        data = data.reshape(data.shape[:3]) if all(s == 1 for s in data.shape[3:]) else data
    if data.ndim != 3:
        raise ValueError(f"{path.name} is {data.ndim}D, not a volume")
    return data.transpose(2, 1, 0), np.asarray(img.affine, dtype=float)


def same_grid(shape: Sequence[int], affine: Any, other_shape: Sequence[int], other: Any) -> bool:
    return tuple(shape) == tuple(other_shape) and np.allclose(affine, other, atol=1e-4)
