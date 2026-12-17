# Exact Neumann NN-OpInf training (experimental)

Use the Norma.jl branch nnopinf-nonoverlap-conservative-dn to generate
constrained nonoverlapping FOM-FOM training trajectories with the future ROM
on the Neumann side. Enable normal CSV output and mass-matrix output.
The new applied-neumann-force CSV snapshots are actual applied nodal loads,
not the legacy sideset internal-force output.

In an otherwise valid NN-OpInf training deck set:

```yaml
model-type: neural-network
neumann-forcing: exact-projection
forcing: false
trial-space-splitting-type: combined
acceleration-computation-type: acceleration-snapshots
mass-file: path/to/mass.npz
architecture:
  model-structure: PsdLagrangianOperator
  n-hidden-layers: 2
  n-neurons-per-layer: auto
```

Use the Neumann subdomain YAML as fom-yaml-file. All its DOFs must be free.
The basis is physically mass-normalized and includes interface DOFs.
Targets are qddot - Phi^T f_applied, with no mass factor on the force.
The existing SPSD operator learns only the autonomous restoring acceleration.
The trained model contains no boundary operator. Online the Norma branch
projects the reciprocal physical interface force directly.

This opt-in mode does not implement energy supervision; that is separate work.
Existing decks retain their prior behavior. End-to-end validation is pending.

Use Norma's `mass matrix file: mass.npz` option on the FOM training
subdomain and `basis inner product: mass` under the online ROM model.
Sparse NPZ matrices remain sparse in the offline workflow; Matrix Market is also accepted. The state projection uses the mass metric,
whereas the applied force projection uses the unweighted transpose of the basis.

All state, time, free-DOF and applied-force CSV files must share the same
complete stop manifest before downsampling. The training deck must contain
one fixed Neumann Schwarz DN boundary with displacement matching and no
other external boundary loads or body forces.
