"""Part-id preprocessing (scripts/data) on tiny synthetic H5Part files.

- Cross-material relabel: the projectile stays 1, the plate goes to the material's id
  (al 2, steel 3, cu 4, ti 5), in every frame; nothing else in the file changes.
- Multi-projectile remap: ids 1..n_proj -> 1, the rest -> 2, in every frame, with n_proj
  read from manifest.csv; nothing else in the file changes.
"""
import h5py
import numpy as np
import pytest

from scripts.data.relabel_multimat import relabel, relabel_file
from scripts.data.remap_multiproj import read_manifest, remap, remap_file


def write_h5part(path, parts):
    """One Step group per frame with positions and the given part ids."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.attrs["origin"] = "synthetic"
        for t, part in enumerate(parts):
            g = f.create_group(f"Step#{t}")
            g.attrs["time"] = 1e-7 * t
            for k in ("x", "y", "z"):
                g[k] = rng.normal(size=len(part)).astype(np.float32)
            g["part"] = np.asarray(part, np.int32)


def assert_only_part_changed(src, dst, expected_parts):
    with h5py.File(src) as a, h5py.File(dst) as b:
        assert dict(a.attrs) == dict(b.attrs)
        assert sorted(a) == sorted(b)
        for key, want in zip(sorted(a, key=lambda k: int(k.split("#")[1])), expected_parts):
            assert dict(a[key].attrs) == dict(b[key].attrs)
            for k in ("x", "y", "z"):
                np.testing.assert_array_equal(a[key][k][()], b[key][k][()])
            assert b[key]["part"].dtype == np.int32
            np.testing.assert_array_equal(b[key]["part"][()], want)


@pytest.mark.parametrize("material,plate", [("al", 2), ("steel", 3), ("cu", 4), ("ti", 5)])
def test_relabel_multimat(tmp_path, material, plate):
    raw = [[1, 1, 2, 2, 2], [2, 1, 2, 1, 2]]
    src, dst = tmp_path / "raw.h5part", tmp_path / "out" / "m.h5part"
    write_h5part(src, raw)
    relabel_file(str(src), str(dst), material)
    assert_only_part_changed(src, dst, [[1 if p == 1 else plate for p in fr] for fr in raw])


def test_relabel_rejects_unexpected_ids():
    np.testing.assert_array_equal(relabel(np.array([1, 2], np.int32), "ti"), [1, 5])
    with pytest.raises(ValueError):
        relabel(np.array([1, 2, 3], np.int32), "steel")   # already relabelled or not raw


def test_remap_multiproj(tmp_path):
    (tmp_path / "manifest.csv").write_text("idx,name,n_proj,n_plate\n1,mpmp_1,2,3\n2,mpmp_2,1,2\n")
    assert read_manifest(tmp_path / "manifest.csv") == {"mpmp_1": 2, "mpmp_2": 1}
    raw = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]
    src, dst = tmp_path / "raw.h5part", tmp_path / "out" / "mpmp_1" / "volume.h5part"
    write_h5part(src, raw)
    remap_file(str(src), str(dst), n_proj=2)
    assert_only_part_changed(src, dst, [[1, 1, 2, 2, 2], [2, 2, 2, 1, 1]])
    np.testing.assert_array_equal(remap(np.array([1, 2, 3], np.int32), 1), [1, 2, 2])
