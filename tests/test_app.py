"""Offline checks for what would go wrong silently: a transposed or mis-scaled affine, a
misread LTA, a volume in the wrong unit."""

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from mikro.traits import AxisMap, Lensable

import app as M
import labels as L
from fsrun import FreeSurferError, parse_lta, ras_to_ras, run_fs
from nifti_io import (
    grid_affine,
    mm_per_unit,
    nifti_affine,
    read_nifti,
    world_affine,
    write_nifti,
)


def oblique(zooms=(0.9, 0.9, 3.0), offset=(12.0, -30.5, 7.25)) -> np.ndarray:
    rotation = nib.eulerangles.euler2mat(z=0.3, y=-0.2, x=0.15)
    return nib.affines.from_matvec(rotation @ np.diag(zooms), offset)


def axis(name, order, type_, unit=None):
    return SimpleNamespace(name=name, order=order, type=type_, unit=unit)


class Log:
    def __init__(self):
        self.lines = []

    def log(self, line):
        self.lines.append(line)


def test_the_app_declares_its_actions():
    declaration = M.app.registry.to_implement_agent_input().model_dump(mode="json", exclude_none=True)
    interfaces = {i["interface"]: i for i in declaration["implementations"]}
    assert set(interfaces) == {
        "skull_strip", "register", "resample_onto", "resample_labels_onto", "synthseg", "label_volumes",
    }  # fmt: skip
    for implementation in interfaces.values():
        keys = {arg["key"] for arg in implementation["definition"]["args"]}
        assert not keys & {"mikro", "task"}


def test_nifti_affine_inverts_world_affine_on_an_oblique_affine():
    affine = oblique()
    assert np.allclose(nifti_affine(world_affine(affine)), affine)


def test_a_written_lens_maps_its_voxels_where_the_graph_says(tmp_path):
    # Lens (c, z, y, x) -> a micrometre world (z, y, x); the channel column is absent.
    world34 = np.asarray(world_affine(oblique()))  # in the world's (z, y, x), as mm
    world34_um = world34 * 1000.0
    mapping = AxisMap(("c", "z", "y", "x"), ("z", "y", "x"), np.vstack([
        np.hstack([np.zeros((3, 1)), world34_um[:, :3], world34_um[:, 3:]]), [0, 0, 0, 0, 1],
    ]))  # fmt: skip
    space = SimpleNamespace(
        axes=[axis("c", 0, "CHANNEL"), axis("z", 1, "SPACE"), axis("y", 2, "SPACE"), axis("x", 3, "SPACE")],
        axis_map_to=lambda world, graph, mikro: mapping,
    )
    world = SimpleNamespace(
        name="world", axes=[axis(n, i, "SPACE", "micrometer") for i, n in enumerate("zyx")]
    )
    lens = SimpleNamespace(label="lens", coordinate_system=space)

    affine = grid_affine(lens, world, graph=None, mikro=None)
    zyx = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
    path = write_nifti(zyx, affine, tmp_path / "v.nii.gz")

    img = nib.load(path)
    voxel = np.array([2.0, 1.0, 3.0])  # (i, j, k) = (x, y, z)
    expected_world_um = world34_um @ np.append(voxel[::-1], 1.0)  # (z, y, x)
    assert np.allclose(nib.affines.apply_affine(img.affine, voxel), expected_world_um[::-1] / 1000.0)
    assert float(img.dataobj[2, 1, 3]) == zyx[3, 1, 2]
    data, read_affine = read_nifti(path)
    assert np.array_equal(data, zyx) and np.allclose(read_affine, affine)


def test_a_sheared_grid_keeps_its_sform_and_drops_the_qform(tmp_path):
    affine = oblique()
    affine[0, 1] += 0.4  # shear: no qform can say this
    labels = np.arange(24, dtype=np.int64).reshape(2, 3, 4)

    img = nib.load(write_nifti(labels, affine, tmp_path / "s.nii.gz"))

    assert np.allclose(img.get_sform(), affine) and int(img.header["qform_code"]) == 0
    assert img.get_data_dtype() == np.int32
    assert mm_per_unit("µm") == 1e-3 and mm_per_unit("mm") == 1.0


def test_an_lta_reads_as_ras_to_ras_whichever_type_it_was_written_as():
    mov, fixed = oblique(), oblique(zooms=(1.0, 1.0, 1.0), offset=(-90.0, -126.0, -72.0))
    ras = nib.affines.from_matvec(nib.eulerangles.euler2mat(z=0.05), [3.0, -2.0, 1.5])
    vox = np.linalg.inv(fixed) @ ras @ mov

    def lta(kind, matrix):
        rows = "\n".join(" ".join(f"{v:.12f}" for v in row) for row in matrix)
        return f"# transform file\ntype      = {kind} # comment\nnxforms   = 1\n1 4 4\n{rows}\nsrc volume info\n"

    assert parse_lta(lta(1, ras))[0] == 1
    assert np.allclose(ras_to_ras(lta(1, ras), mov, fixed), ras)
    assert np.allclose(ras_to_ras(lta(0, vox), mov, fixed), ras)


def test_label_volumes_names_and_an_oblique_voxel():
    labels = np.zeros((4, 4, 4), dtype=np.uint8)
    labels[0, :2] = 1
    labels[3, 3, 3] = 4
    names = L.parse_names(["1=NETC"]) | {4: "from LUT"}
    voxel = abs(np.linalg.det(oblique()[:3, :3]))

    frame = L.label_volumes(labels, voxel, names)

    assert frame["label"].tolist() == [1, 4]
    assert frame["name"].tolist() == ["NETC", "from LUT"]
    assert frame["voxels"].tolist() == [8, 1]
    assert np.allclose(frame["volume_ml"], [8 * voxel / 1000, voxel / 1000])
    assert L.parse_lut("0  Unknown 0 0 0 0\n# x\n17 Left-Hippocampus 220 216 20 0") == {
        0: "Unknown", 17: "Left-Hippocampus",
    }  # fmt: skip


def test_a_failing_binary_raises_with_its_output():
    task = Log()
    run_fs(["sh", "-c", "echo one; echo two"], task)
    assert task.lines[-2:] == ["one", "two"]
    with pytest.raises(FreeSurferError, match="exited with 3:\nboom"):
        run_fs(["sh", "-c", "echo boom; exit 3"], Log())


def test_a_resampled_voxel_points_back_at_the_source_voxel_it_was_read_from():
    source, target = oblique(), np.diag([1.0, 1.0, 1.0, 1.0])
    target[:3, 3] = [-90.0, -126.0, -72.0]

    class Volume(Lensable):
        def __init__(self, id, names):
            self.id, self.names = id, names
            self.coordinate_system = SimpleNamespace(
                axes=[axis(n, i, "CHANNEL" if n == "c" else "SPACE") for i, n in enumerate(names)]
            )

        axis_names = property(lambda self: self.names)

    voxels = world_affine(np.linalg.inv(source) @ target)
    scan, template = Volume("1", ("c", "z", "y", "x")), Volume("2", ("z", "y", "x"))
    first, second = M.resampled_edges(scan, template, voxels, True, "labels")

    # The first edge names and places the result, and CATEGORIZED there makes it a label map.
    assert (first.lens, first.role, first.value_relation) == ("1", "labels", "CATEGORIZED")
    assert (second.lens, second.role, second.value_relation) == ("2", "target", None)
    rows = np.asarray(first.transform.parts[0].affine)
    voxel = np.array([3.0, 10.0, 20.0])  # (z, y, x)
    read_from = rows[:, :3] @ voxel + rows[:, 3]
    assert np.allclose(
        nib.affines.apply_affine(source, read_from[::-1]), nib.affines.apply_affine(target, voxel[::-1])
    )


@pytest.mark.freesurfer
def test_robust_register_recovers_a_known_shift(tmp_path):
    """Pins which way the LTA points, in the image: moving shifted +4 mm in R."""
    assert shutil.which("mri_robust_register") and os.environ.get("FREESURFER_HOME")
    z, y, x = np.mgrid[:48, :48, :48]
    blob = np.exp(-(((z - 24) / 6) ** 2 + ((y - 20) / 9) ** 2 + ((x - 26) / 5) ** 2)) * 1000
    fixed_affine = np.diag([2.0, 2.0, 2.0, 1.0])
    moving_affine = fixed_affine.copy()
    moving_affine[0, 3] = 4.0  # the same anatomy, drawn 4 mm further right
    fixed = write_nifti(blob.astype(np.float32), fixed_affine, tmp_path / "f.nii.gz")
    moving = write_nifti(blob.astype(np.float32), moving_affine, tmp_path / "m.nii.gz")
    lta = tmp_path / "m.lta"

    run_fs(["mri_robust_register", "--mov", moving, "--dst", fixed, "--lta", lta, "--satit"], Log())

    ras = ras_to_ras(lta.read_text(), moving_affine, fixed_affine)
    assert np.allclose(ras[:3, 3], [-4.0, 0.0, 0.0], atol=0.3)


def test_the_license_setting_becomes_a_private_file_fs_license_names(monkeypatch, tmp_path):
    from fsrun import require_freesurfer

    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path))
    monkeypatch.setenv("FS_LICENSE", "")
    assert require_freesurfer("someone@example.org\n12345\n *abc\n") == tmp_path
    written = Path(os.environ["FS_LICENSE"])
    assert written.read_text() == "someone@example.org\n12345\n *abc\n"
    assert written.stat().st_mode & 0o077 == 0
    with pytest.raises(FreeSurferError, match="empty"):
        require_freesurfer("  ")
