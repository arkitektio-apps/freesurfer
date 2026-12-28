"""FreeSurfer for mikro volumes: skull stripping, registration, resampling, SynthSeg, label volumes.

Every lens is handed to FreeSurfer as a NIfTI whose affine is its composed map into a
physical world (`nifti_io`). A registration is stored as an edge between two worlds, so a
resample composes any chain of registrations through the graph and interpolates once.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import xarray as xr
from arkitekt import App, Description, Key, Setting, Task, run
from mikro import Mikro, Unit
from mikro.api.schema import (
    ArrayDataset,
    AxisType,
    ColumnInput,
    ColumnRole,
    CoordinateAnchorInput,
    DatasetExportOfInput,
    DatasetIdentifiesInput,
    DimensionPartInput,
    PartKind,
    PlacementValidity,
    SegmentationInput,
    SegmentationKind,
    TableDataset,
    ValueRelation,
)
from mikro.arkitekt.specs import LabelMask, SingleChannelVolume

import labels as L
from fsrun import (
    FreeSurferError,
    freesurfer_home,
    ras_to_ras,
    require_freesurfer,
    run_fs,
)
from nifti_io import (
    GRAPH_DEPTH,
    Grid,
    grid_in,
    home_world,
    lens_space,
    mm_per_unit,
    nifti_affine,
    read_nifti,
    same_grid,
    space_axes,
    volume,
    voxel_volume_mm3,
    world_affine,
    world_unit,
    write_grid,
)

#: Your FreeSurfer license, bound in Lok: it is issued per user, so the image carries none.
FS_LICENSE = Setting(
    key="freesurfer_license",
    kind="freesurfer_license",
    secret=True,
    description="The text of your FreeSurfer license.txt (free: https://surfer.nmr.mgh.harvard.edu/registration.html)",
)

# The version of the app. A release is the commit tagged with it (v1.2.3).
__version__ = "0.1.0"

app = App(
    "freesurfer",
    __version__,
    description=(
        "FreeSurfer on mikro volumes: SynthStrip skull stripping, robust registration "
        "stored as transforms between spaces, resampling through any chain of them, "
        "SynthSeg segmentation and per-label volumes."
    ),
    author="jhnnsrs",
)
app.register_client(Mikro)

COLLECTIONS = ["mri", "freesurfer"]


class Interpolation(str, Enum):
    """How intensities are resampled (labels are always nearest)."""

    CUBIC = "CUBIC"
    TRILINEAR = "TRILINEAR"


# mri_vol2vol's --interp spellings.
VOL2VOL_INTERP = {Interpolation.CUBIC: "cubic", Interpolation.TRILINEAR: "trilin"}


class Dof(str, Enum):
    """Degrees of freedom of a registration."""

    RIGID = "RIGID"
    AFFINE = "AFFINE"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def graph_of(lens: Any, mikro: Mikro) -> Any:
    return lens_space(lens).graph(max_depth=GRAPH_DEPTH, mikro=mikro)


def home_grid(lens: Any, mikro: Mikro) -> Grid:
    world, graph = home_world(lens, mikro)
    return grid_in(lens, world, graph, mikro)


def vol2vol(
    mov: Path, targ: Path, out: Path, interp: str, task: Task, threads: int = 1
) -> Path:
    """Resample ``mov`` onto ``targ``'s grid; both headers are in one world already."""
    run_fs(
        [
            "mri_vol2vol",
            "--mov",
            mov,
            "--targ",
            targ,
            "--regheader",
            "--o",
            out,
            "--interp",
            interp,
        ],
        task,
        threads,
    )
    return out


def on_grid(
    out: Path, grid_file: Path, grid: Grid, interp: str, task: Task
) -> np.ndarray:
    """A FreeSurfer output as (z, y, x) on ``grid``, resampled onto it if the tool moved it."""
    data, affine = read_nifti(out)
    shape = volume(grid.lens).shape
    if same_grid(data.shape, affine, shape, grid.affine):
        return data
    task.log(f"{out.name} is on another grid; resampling it onto the input ({interp})")
    data, affine = read_nifti(
        vol2vol(out, grid_file, out.with_name("ongrid_" + out.name), interp, task)
    )
    if not same_grid(data.shape, affine, shape, grid.affine):
        raise FreeSurferError(f"{out.name} could not be brought onto the input grid")
    return data


@dataclass(frozen=True)
class Resampled:
    """A volume on another grid, and the map from its voxels back into the source's."""

    data: np.ndarray
    voxels: list[list[float]]


def segmentation_anchor() -> CoordinateAnchorInput:
    return CoordinateAnchorInput(
        axis_anchors=[], segmentation=SegmentationInput(kind=SegmentationKind.SEMANTIC)
    )


def with_role(edge: Any, role: str) -> Any:
    """A derivation edge, naming the part its source played."""
    return edge.model_copy(update={"role": role})


def values(array: np.ndarray, is_labels: bool) -> np.ndarray:
    return array.astype(np.int32) if is_labels else array.astype(np.float32, copy=False)


def derived(
    mikro: Mikro, array: np.ndarray, key: str, onto: Any, is_labels: bool
) -> ArrayDataset:
    """Upload what was computed from ``onto``, voxel for voxel."""
    relation = ValueRelation.CATEGORIZED if is_labels else ValueRelation.TRANSFORMED
    axes = space_axes(lens_space(onto))
    return mikro.create_derived_array_dataset(
        data=onto.isel().like(values(array, is_labels), relation, dims=axes),
        key=key,
        scales=[],  # the average of two labels is a third label
        anchors=[segmentation_anchor()] if is_labels else [],
    )


def resampled_edges(
    source: Any, target: Any, voxels: Any, is_labels: bool, role: str
) -> list[Any]:
    """``source`` first: the first edge names, files and places a derived dataset, and it
    must be a map, or the server refuses it. The target only lent its grid.
    """
    axes = space_axes(lens_space(target))
    placed = source.derive(
        kind="BY_DIMENSION",
        parts=[
            DimensionPartInput(
                kind=PartKind.AFFINE,
                input_axes=axes,
                output_axes=space_axes(lens_space(source)),
                affine=voxels,
            )
        ],
        value_relation=ValueRelation.CATEGORIZED
        if is_labels
        else ValueRelation.TRANSFORMED,
    )
    grid = (
        target.derive_identity()
        if tuple(target.axis_names) == axes
        else target.derive_projection(list(axes))
    )
    return [with_role(placed, role), with_role(grid, "target")]


def upload_resampled(
    mikro: Mikro,
    resampled: Resampled,
    key: str,
    source: Any,
    target: Any,
    is_labels: bool,
    role: str,
) -> ArrayDataset:
    """Upload ``source`` as it was resampled onto ``target``'s grid."""
    axes = space_axes(lens_space(target))
    return mikro.create_derived_array_dataset(
        data=xr.DataArray(values(resampled.data, is_labels), dims=axes),
        scales=[],
        key=key,
        axes=target.carried_axes(axes),
        anchors=[segmentation_anchor()] if is_labels else [],
        derived_from=resampled_edges(source, target, resampled.voxels, is_labels, role),
    )


def volume_table(
    mikro: Mikro, frame: pd.DataFrame, labels: Any, key: str
) -> TableDataset:
    """Per-label volumes, keyed to the label map (the label value is its INDEX)."""
    return mikro.create_derived_table_dataset(
        key=key,
        data=frame,
        columns=[
            ColumnInput(
                name="label",
                axis_type=AxisType.INDEX,
                identified_by=[DatasetIdentifiesInput(dataset=labels.dataset.id)],
            ),
            ColumnInput(name="name", role=ColumnRole.LABEL),
            ColumnInput(name="voxels", role=ColumnRole.ATTRIBUTE),
            ColumnInput(
                name="volume_mm3",
                role=ColumnRole.ATTRIBUTE,
                unit=Unit("millimeter**3"),
                long_name="volume (mm³)",
            ),
            ColumnInput(
                name="volume_ml",
                role=ColumnRole.ATTRIBUTE,
                unit=Unit("milliliter"),
                long_name="volume (mL)",
            ),
        ],
        derived_from=[
            with_role(
                labels.derive(
                    kind="UNMAPPABLE",
                    value_relation=ValueRelation.MEASURED,
                    reason="per label",
                ),
                "labels",
            )
        ],
    )


def resample(
    source: Any, target: Any, interp: str, mikro: Mikro, task: Task, threads: int
) -> Resampled:
    """``source`` on ``target``'s grid: both written into the target's world, one vol2vol.

    The source's affine is whatever path the graph has into that world, so chained
    registrations compose here instead of through mri_concatenate_lta.
    """
    world, graph = home_world(target, mikro)
    target_grid = grid_in(target, world, graph, mikro)
    source_grid = grid_in(source, world, graph_of(source, mikro), mikro)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        targ = write_grid(target_grid, tmp / "target.nii.gz")
        mov = write_grid(source_grid, tmp / "source.nii.gz")
        out = vol2vol(mov, targ, tmp / "resampled.nii.gz", interp, task, threads)
        data, affine = read_nifti(out)
    if not same_grid(data.shape, affine, volume(target).shape, target_grid.affine):
        raise FreeSurferError("mri_vol2vol did not write onto the target grid")
    voxels = np.linalg.inv(source_grid.affine) @ target_grid.affine
    return Resampled(data, world_affine(voxels))


def find_edge(graph: Any, source: Any, target: Any) -> tuple[Any, bool] | None:
    """An existing world->world edge either way, and whether it runs target->source."""
    for edge in graph.transformations:
        ends = (str(edge.input.id), str(edge.output.id))
        if ends == (str(source.id), str(target.id)):
            return edge, False
        if ends == (str(target.id), str(source.id)):
            return edge, True
    return None


def is_our_affine(edge: Any) -> bool:
    kind = str(getattr(edge.kind, "value", edge.kind))
    parts = getattr(edge, "parts", None) or ()
    return (
        kind == "BY_DIMENSION"
        and len(parts) == 1
        and str(getattr(parts[0].kind, "value", parts[0].kind)) == "AFFINE"
    )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


@app.action(name="Skull Strip (SynthStrip)", collections=COLLECTIONS)
def skull_strip(
    image: Annotated[SingleChannelVolume, Description("An MRI volume, any contrast")],
    border_mm: Annotated[
        int, Description("Mask border distance in mm (positive: dilate)")
    ] = 1,
    include_csf: Annotated[
        bool, Description("Keep the CSF around the brain in the mask")
    ] = True,
    threads: Annotated[int, Description("CPU threads")] = 1,
    *,
    mikro: Mikro,
    task: Task,
    fs_license: Annotated[str, FS_LICENSE],
) -> tuple[
    Annotated[
        SingleChannelVolume,
        Key("stripped"),
        Description("The brain alone, on the input grid"),
    ],
    Annotated[LabelMask, Key("brain_mask"), Description("1 inside the brain")],
]:
    """Removes everything but the brain with mri_synthstrip, which works on any contrast and resolution."""
    require_freesurfer(fs_license)
    task.progress(5, "Writing the volume")
    grid = home_grid(image, mikro)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = write_grid(grid, tmp / "input.nii.gz")
        out, mask = tmp / "stripped.nii.gz", tmp / "mask.nii.gz"
        args: list[str | Path] = [
            "mri_synthstrip",
            "-i",
            source,
            "-o",
            out,
            "-m",
            mask,
            "-b",
            str(border_mm),
        ]  # threads: OMP_NUM_THREADS (no -t in 7.4)
        if not include_csf:
            args.append("--no-csf")
        task.progress(15, "Running SynthStrip")
        run_fs(args, task, threads)
        stripped = on_grid(out, source, grid, "cubic", task)
        brain = on_grid(mask, source, grid, "nearest", task)

    task.progress(90, "Uploading")
    stripped_ds = derived(mikro, stripped, "skull_stripped", image, False)
    mask_ds = derived(mikro, (brain > 0).astype(np.int32), "brain_mask", image, True)
    return stripped_ds.lens(), mask_ds.lens()


@app.action(name="Register (robust_register)", collections=COLLECTIONS)
def register(
    moving: Annotated[SingleChannelVolume, Description("The volume to align")],
    fixed: Annotated[
        SingleChannelVolume,
        Description("The volume to align it to (a template, a reference contrast)"),
    ],
    init_orient: Annotated[
        bool,
        Description(
            "Initialise from the moments' orientation, not the headers: for a template or another session"
        ),
    ] = False,
    intensity_scale: Annotated[
        bool,
        Description("Fit a global intensity scale (different contrasts or scanners)"),
    ] = True,
    resample_moving: Annotated[
        bool, Description("Also return the moving volume resampled onto the fixed grid")
    ] = True,
    threads: Annotated[int, Description("CPU threads")] = 1,
    dof: Annotated[
        Dof,
        Description(
            "RIGID keeps the anatomy undeformed; AFFINE also scales and shears"
        ),
    ] = Dof.RIGID,
    *,
    mikro: Mikro,
    task: Task,
    fs_license: Annotated[str, FS_LICENSE],
) -> Annotated[
    SingleChannelVolume,
    Description("The moving volume on the fixed grid (or itself, unresampled)"),
]:
    """Aligns two volumes with mri_robust_register and stores the result as a transform from
    the moving volume's space to the fixed one's. Everything placed in the moving space follows
    it, and a later resample composes it with any other registration. Running it again
    refines the same transform. Within one space (two series of a session) it corrects the
    moving series' scanner placement instead; what is derived from that series follows.
    """
    require_freesurfer(fs_license)
    task.progress(5, "Finding both spaces")
    w_mov, g_mov = home_world(moving, mikro)
    w_fix, g_fix = home_world(fixed, mikro)
    same_space = str(w_mov.id) == str(w_fix.id)
    placing = (
        placement_edge(moving, fixed, w_mov, g_mov, g_fix, mikro)
        if same_space
        else None
    )
    mov_grid = grid_in(moving, w_mov, g_mov, mikro)
    fix_grid = grid_in(fixed, w_fix, g_fix, mikro)

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        mov = write_grid(mov_grid, tmp / "moving.nii.gz")
        dst = write_grid(fix_grid, tmp / "fixed.nii.gz")
        lta = tmp / "moving_to_fixed.lta"
        args = [
            "mri_robust_register",
            "--mov",
            mov,
            "--dst",
            dst,
            "--lta",
            lta,
            "--satit",
        ]
        args += ["--iscale"] if intensity_scale else []
        args += ["--initorient"] if init_orient else []
        args += ["--affine"] if dof == Dof.AFFINE else []
        task.progress(15, "Running mri_robust_register")
        run_fs(args, task, threads)
        ras = ras_to_ras(lta.read_text(), mov_grid.affine, fix_grid.affine)

        task.progress(70, "Storing the transform")
        # mm -> each world's own unit on either side.
        to_mm = np.diag([mm_per_unit(world_unit(w_mov))] * 3 + [1.0])
        from_mm = np.diag([1.0 / mm_per_unit(world_unit(w_fix))] * 3 + [1.0])
        if placing is not None:
            correct_placement(mikro, placing, from_mm @ ras @ to_mm, task)
        else:
            store_registration(
                mikro,
                w_mov.graph(max_depth=1, mikro=mikro),
                w_mov,
                w_fix,
                from_mm @ ras @ to_mm,
                moving,
                fixed,
                task,
            )
        mikro.from_file_like(
            file=lta,
            file_name=f"{moving.label}_to_{fixed.label}.lta".replace(" ", "_"),
            export_of=[DatasetExportOfInput(dataset=moving.dataset.id)],
        )

    if not resample_moving:
        return moving
    task.progress(80, "Resampling onto the fixed grid")
    data = resample(moving, fixed, "cubic", mikro, task, threads)
    task.progress(95, "Uploading")
    return upload_resampled(
        mikro, data, "registered", moving, fixed, False, "moving"
    ).lens()


def placement_edge(
    moving: Any, fixed: Any, world: Any, g_mov: Any, g_fix: Any, mikro: Mikro
) -> Any:
    """The edge that places the moving series in the space both share: its scanner placement."""
    steps = lens_space(moving).path_to(world, graph=g_mov, mikro=mikro)
    last = steps[-1] if steps else None
    if last is None or last.inverted or not is_our_affine(last.transformation):
        raise ValueError(
            f"'{moving.label}' and '{fixed.label}' share the space '{world.name}', but "
            f"'{moving.label}' is not placed in it by a single affine this app can correct"
        )
    fixed_steps = lens_space(fixed).path_to(world, graph=g_fix, mikro=mikro)
    if any(
        str(step.transformation.id) == str(last.transformation.id)
        for step in fixed_steps
    ):
        raise ValueError(
            f"'{moving.label}' and '{fixed.label}' are placed by the same edge (one series): "
            "there is nothing to align"
        )
    return last.transformation


def correct_placement(mikro: Mikro, edge: Any, matrix: np.ndarray, task: Task) -> None:
    """Compose the in-space correction onto the scanner placement, in place: a rival edge
    would tie with it, and the path walk does not rank by validity."""
    placed = matrix @ nifti_affine(edge.parts[0].affine)
    mikro.update_transformation(
        id=edge.id,
        part=0,
        affine=world_affine(placed),
        validity=PlacementValidity.MANUAL,
    )
    task.log(f"Corrected placement {edge.id} (scanner geometry, now MANUAL)")


def store_registration(
    mikro: Mikro,
    graph: Any,
    w_mov: Any,
    w_fix: Any,
    matrix: np.ndarray,
    moving: Any,
    fixed: Any,
    task: Task,
) -> None:
    """One edge per pair of spaces: refined in place, so a re-run is not outranked by its predecessor."""
    existing = find_edge(graph, w_mov, w_fix)
    if existing is not None:
        edge, reverse = existing
        if not is_our_affine(edge):
            raise ValueError(
                f"'{w_mov.name}' and '{w_fix.name}' are already related by transform {edge.id}, "
                "which is not a single affine; remove it to register them"
            )
        affine = world_affine(np.linalg.inv(matrix) if reverse else matrix)
        mikro.update_transformation(
            id=edge.id, part=0, affine=affine, validity=PlacementValidity.MANUAL
        )
        task.log(f"Refined transform {edge.id}")
        return
    created = w_mov.transform_to(
        w_fix,
        kind="BY_DIMENSION",
        parts=[
            DimensionPartInput(
                kind=PartKind.AFFINE,
                input_axes=space_axes(w_mov),
                output_axes=space_axes(w_fix),
                affine=world_affine(matrix),
            )
        ],
        validity=PlacementValidity.MANUAL,
        name=f"robust_register: {moving.label} -> {fixed.label}",
        mikro=mikro,
    )
    task.log(f"Created transform {created.id}: '{w_mov.name}' -> '{w_fix.name}'")


@app.action(name="Resample onto", collections=COLLECTIONS)
def resample_onto(
    source: Annotated[SingleChannelVolume, Description("The volume to resample")],
    target: Annotated[
        SingleChannelVolume, Description("The volume whose grid to resample onto")
    ],
    threads: Annotated[int, Description("CPU threads")] = 1,
    interpolation: Annotated[
        Interpolation, Description("Intensity interpolation")
    ] = Interpolation.CUBIC,
    *,
    mikro: Mikro,
    task: Task,
    fs_license: Annotated[str, FS_LICENSE],
) -> Annotated[SingleChannelVolume, Description("The source on the target's grid")]:
    """Resamples a volume onto another's grid with mri_vol2vol, through whatever transforms
    relate them (chained registrations included), interpolating once.
    """
    require_freesurfer(fs_license)
    task.progress(10, "Resampling")
    data = resample(source, target, VOL2VOL_INTERP[interpolation], mikro, task, threads)
    task.progress(90, "Uploading")
    return upload_resampled(
        mikro, data, "resampled", source, target, False, "moving"
    ).lens()


@app.action(name="Resample labels onto", collections=COLLECTIONS)
def resample_labels_onto(
    labels: Annotated[LabelMask, Description("The label map to resample")],
    target: Annotated[
        SingleChannelVolume, Description("The volume whose grid to resample onto")
    ],
    *,
    mikro: Mikro,
    task: Task,
    fs_license: Annotated[str, FS_LICENSE],
) -> Annotated[LabelMask, Description("The labels on the target's grid")]:
    """Resamples a label map onto another grid by nearest neighbour, e.g. a segmentation from
    template space back into a native scan.
    """
    require_freesurfer(fs_license)
    task.progress(10, "Resampling")
    data = resample(labels, target, "nearest", mikro, task, 1)
    task.progress(90, "Uploading")
    return upload_resampled(
        mikro, data, "resampled_labels", labels, target, True, "labels"
    ).lens()


@app.action(name="Segment Brain (SynthSeg)", collections=COLLECTIONS)
def synthseg(
    image: Annotated[
        SingleChannelVolume, Description("An MRI volume, any contrast and resolution")
    ],
    parcellation: Annotated[
        bool, Description("Also parcellate the cortex (Desikan-Killiany)")
    ] = False,
    robust: Annotated[
        bool, Description("The robust model, for clinical or low-quality scans")
    ] = False,
    threads: Annotated[int, Description("CPU threads")] = 1,
    *,
    mikro: Mikro,
    task: Task,
    fs_license: Annotated[str, FS_LICENSE],
) -> tuple[
    Annotated[
        LabelMask, Key("labels"), Description("FreeSurfer labels on the input grid")
    ],
    Annotated[
        TableDataset, Key("volumes"), Description("Voxels, mm³ and mL per structure")
    ],
]:
    """Segments the brain into FreeSurfer's structures with mri_synthseg, contrast-agnostic."""
    home = require_freesurfer(fs_license)
    task.progress(5, "Writing the volume")
    grid = home_grid(image, mikro)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = write_grid(grid, tmp / "input.nii.gz")
        out = tmp / "synthseg.nii.gz"
        args = [
            "mri_synthseg",
            "--i",
            source,
            "--o",
            out,
            "--cpu",
            "--threads",
            str(threads),
        ]
        args += ["--parc"] if parcellation else []
        args += ["--robust"] if robust else []
        task.progress(15, "Running SynthSeg")
        run_fs(args, task, threads)
        # Volumes on SynthSeg's own (1 mm) grid: nearest-resampled onto a thick-slice
        # scan they would lose the resolution SynthSeg recovered.
        native, native_affine = read_nifti(out)
        frame = L.label_volumes(
            native, voxel_volume_mm3(native_affine), L.read_lut(home)
        )
        data = on_grid(out, source, grid, "nearest", task)

    task.progress(85, "Uploading")
    labels = derived(mikro, data, "synthseg", image, True).lens()
    return labels, volume_table(mikro, frame, labels, "structure_volumes")


@app.action(name="Label Volumes", collections=COLLECTIONS)
def label_volumes(
    labels: Annotated[LabelMask, Description("Any label map: a segmentation, a mask")],
    label_names: Annotated[
        list[str] | None,
        Description("Names as 'value=name', e.g. '1=NETC' (others: 'label N')"),
    ] = None,
    use_freesurfer_lut: Annotated[
        bool, Description("Name unnamed labels from FreeSurferColorLUT.txt")
    ] = False,
    *,
    mikro: Mikro,
    task: Task,
) -> Annotated[TableDataset, Description("Voxels, mm³ and mL per label")]:
    """Counts the voxels of each label and their volume in the label map's physical space."""
    names: dict[int, str] = {}
    if use_freesurfer_lut:
        names.update(L.read_lut(freesurfer_home()))
    names.update(L.parse_names(label_names))
    task.progress(10, "Counting")
    grid = home_grid(labels, mikro)
    frame = L.label_volumes(volume(labels), voxel_volume_mm3(grid.affine), names)
    task.progress(80, "Uploading")
    return volume_table(mikro, frame, labels, "label_volumes")


if __name__ == "__main__":
    run(app)
