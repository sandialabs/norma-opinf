"""Work-conjugate Neumann forcing in mass-normalized reduced coordinates."""
import numpy as np


def subtract_projected_neumann_force(acceleration, basis, force, mass, free_dofs):
    """Inputs use (component, node, case, time), basis (component,node,mode)."""
    basis = np.asarray(basis)
    force = np.asarray(force)
    acceleration = np.asarray(acceleration)
    free_dofs = np.asarray(free_dofs, dtype=bool)
    if basis.ndim != 3 or force.ndim != 4 or basis.shape[:2] != force.shape[:2]:
        raise ValueError("Incompatible basis and applied force shapes")
    if acceleration.shape != (basis.shape[2], *force.shape[2:]):
        raise ValueError("Applied forces must align with acceleration snapshots")
    if free_dofs.shape != basis.shape[:2] or not free_dofs.all():
        raise ValueError("Exact Neumann training requires all ROM DOFs free")
    B = basis.reshape(-1, basis.shape[-1])
    if mass is None or mass.shape != (B.shape[0], B.shape[0]):
        raise ValueError("Exact Neumann training requires a full physical mass matrix")
    if not np.allclose(B.T @ (mass @ B), np.eye(B.shape[1]), rtol=1e-8, atol=1e-10):
        raise ValueError("ROM basis is not physically mass-normalized")
    if not all(np.isfinite(x).all() for x in (basis, force, acceleration)):
        raise ValueError("Nonfinite exact Neumann training data")
    projected = np.einsum("vnr,vnct->rct", basis, force)
    return acceleration - projected
