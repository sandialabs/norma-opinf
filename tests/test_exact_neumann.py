import numpy as np
import pytest
from normaopinf.opinf.exact_neumann import subtract_projected_neumann_force
from normaopinf.readers import load_applied_neumann_force_csv_files


def test_force_projection():
    rng = np.random.default_rng(31)
    mass = np.diag(np.arange(1., 7.))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 3)))
    B = Q / np.sqrt(np.diag(mass))[:, None]
    basis = B.reshape(3, 2, 3)
    f = rng.normal(size=(3, 2, 2, 4))
    internal = rng.normal(size=(3, 2, 4))
    a = internal + (B.T @ f.reshape(6, -1)).reshape(3, 2, 4)
    free = np.ones((3, 2), bool)
    np.testing.assert_allclose(subtract_projected_neumann_force(a, basis, f, mass, free), internal)
    with pytest.raises(ValueError, match="mass-normalized"):
        subtract_projected_neumann_force(a, basis * 2, f, mass, free)
    free[0, 0] = False
    with pytest.raises(ValueError, match="free"):
        subtract_projected_neumann_force(a, basis, f, mass, free)


def test_force_snapshot_alignment(tmp_path):
    for stop in (0, 1, 2):
        for field in ("disp", "velo", "acce", "applied-neumann-force"):
            np.savetxt(tmp_path / f"rom-{field}-{stop:04d}.csv",
                       np.full((2, 3), stop), delimiter=",")
        np.savetxt(tmp_path / f"rom-time-{stop:04d}.csv", [stop * .1])
    f, t = load_applied_neumann_force_csv_files(str(tmp_path), "rom", 2)
    assert f.shape == (3, 2, 2)
    np.testing.assert_allclose(t, [0., .2])
    np.testing.assert_allclose(f[..., 1], 2.)
    (tmp_path / "rom-applied-neumann-force-0001.csv").unlink()
    with pytest.raises(ValueError, match="align"):
        load_applied_neumann_force_csv_files(str(tmp_path), "rom")
