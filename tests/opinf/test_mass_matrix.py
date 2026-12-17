import numpy as np
import pytest
from scipy import sparse

import normaopinf.readers
from normaopinf.opinf._mass_matrix import (
    SparseMatrixWeightedL2Orthogonalizer,
    component_mass_blocks,
    prepare_mass_matrix,
)


def test_read_mass_matrix_npz(tmp_path):
    path = tmp_path / "mass.npz"
    matrix = sparse.coo_matrix(
        (
            np.array([2.0, 0.0, 3.0]),
            (np.array([0, 1, 5]), np.array([0, 1, 5])),
        ),
        shape=(6, 6),
    ).tocsc()
    sparse.save_npz(path, matrix)

    loaded = normaopinf.readers.read_mass_matrix_npz(path)

    assert sparse.isspmatrix_csc(loaded)
    assert loaded.has_sorted_indices
    assert loaded.nnz == 2
    assert np.allclose(loaded.toarray(), matrix.toarray())


@pytest.mark.parametrize("shape", [(3, 6), (4, 4)])
def test_read_mass_matrix_npz_rejects_invalid_shape(tmp_path, shape):
    path = tmp_path / "mass.npz"
    sparse.save_npz(path, sparse.eye(*shape, format="csc"))

    with pytest.raises(ValueError, match="square|divisible by three"):
        normaopinf.readers.read_mass_matrix_npz(path)


def test_read_mass_matrix_npz_rejects_nonfinite_values(tmp_path):
    path = tmp_path / "mass.npz"
    sparse.save_npz(path, sparse.diags([1.0, np.nan, 1.0], format="csc"))

    with pytest.raises(ValueError, match="non-finite"):
        normaopinf.readers.read_mass_matrix_npz(path)


def test_read_mass_matrix_npz_rejects_invalid_archive(tmp_path):
    path = tmp_path / "mass.npz"
    np.savez(path, unexpected=np.ones(3))

    with pytest.raises(ValueError):
        normaopinf.readers.read_mass_matrix_npz(path)


def _interleaved_component_diagonal(x_values, y_values, z_values):
    diagonal = np.column_stack((x_values, y_values, z_values)).ravel()
    return sparse.diags(diagonal, format="csc")


def test_prepare_mass_matrix_reorders_interleaved_dofs():
    matrix = _interleaved_component_diagonal(
        np.array([1.0, 2.0]),
        np.array([3.0, 4.0]),
        np.array([5.0, 6.0]),
    )

    reordered = prepare_mass_matrix(matrix, n_vars=3, n_nodes=2)

    assert np.allclose(reordered.diagonal(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_prepare_mass_matrix_rejects_snapshot_shape_mismatch():
    with pytest.raises(ValueError, match="does not match"):
        prepare_mass_matrix(sparse.eye(6, format="csc"), n_vars=3, n_nodes=3)


def test_prepare_mass_matrix_rejects_asymmetry():
    matrix = sparse.eye(6, format="lil")
    matrix[0, 3] = 0.5

    with pytest.raises(ValueError, match="symmetry"):
        prepare_mass_matrix(matrix.tocsc(), n_vars=3, n_nodes=2)


def test_component_mass_blocks_uses_each_component():
    matrix = sparse.block_diag(
        (
            sparse.diags([1.0, 2.0]),
            sparse.diags([3.0, 4.0]),
            sparse.diags([5.0, 6.0]),
        ),
        format="csc",
    )

    blocks = component_mass_blocks(matrix, n_nodes=2)

    assert [block.diagonal().tolist() for block in blocks] == [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]


def test_component_mass_blocks_rejects_cross_component_coupling():
    matrix = sparse.eye(6, format="lil")
    matrix[0, 2] = matrix[2, 0] = 0.25

    with pytest.raises(ValueError, match="cross-component"):
        component_mass_blocks(matrix.tocsc(), n_nodes=2)


def test_sparse_weighted_orthogonalizer():
    weight = sparse.diags([1.0, 2.0, 3.0, 4.0], format="csc")
    basis = np.array(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, -1.0],
        ]
    )

    result = SparseMatrixWeightedL2Orthogonalizer(weight).orthogonalize(basis)
    gram = result.T @ (weight @ result)

    assert np.allclose(gram, np.eye(2))


def test_sparse_weighted_projection_matches_dense_reference():
    weight = sparse.diags([1.0, 2.0, 3.0, 4.0], format="csc")
    basis = np.array(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, -1.0],
        ]
    )
    snapshots = np.arange(12.0).reshape(4, 3)

    sparse_result = np.linalg.solve(basis.T @ (weight @ basis), basis.T @ (weight @ snapshots))
    dense_weight = weight.toarray()
    dense_result = np.linalg.solve(basis.T @ dense_weight @ basis, basis.T @ dense_weight @ snapshots)
    assert np.allclose(sparse_result, dense_result)


def test_sparse_weighted_orthogonalizer_rejects_singular_gram():
    weight = sparse.eye(3, format="csc")
    basis = np.ones((3, 2))

    with pytest.raises(ValueError, match="not positive definite"):
        SparseMatrixWeightedL2Orthogonalizer(weight).orthogonalize(basis)
