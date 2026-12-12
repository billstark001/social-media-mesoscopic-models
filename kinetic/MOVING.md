# Public moving-moment measure method

`dynamics.opinion_method="measure_moving"` is a separate deterministic numerical
representation. Existing `measure` and `fokker_planck` requests retain their
semantics. The public JSONL executable, Python binding, `kinetic.Run`,
`RunWithProgress`, `NewTraceSession`, and `InspectFrozenState` all dispatch to the
same production engine. The engine builds without the paper/model repositories.

Use the ordinary kinetic request schema with:

```json
{
  "dynamics": {"opinion_method": "measure_moving"},
  "confidence_mode": "actual_support",
  "noise_diffusion": 0,
  "moving": {
    "representation_version": "moving_moment_v1",
    "supports_per_bin": 2,
    "hk_closure": "finite_count_gaussian",
    "structure_mode": "histogram_l0"
  }
}
```

This is a fragment: the strict decoder still requires all ordinary kinetic
fields. The `moving` object is optional and defaults to the displayed identity;
if provided, unsupported identities are rejected. Nonmoving methods reject it.
The resolved identity is returned under `diagnostics.moving`. Cache/task owners
must include it and the method in their scientific identity. Worker counts and
binary/backend identities belong to performance provenance.

HK and Deffuant support Random, OpinionRandom, and histogram-L0 StructureRandom,
including their exponent and random mixture parameters. Structure L1/wedge and
independent background diffusion are rejected. Moving confidence is evaluated
with the original `abs(y-x) <= tolerance` predicate at actual physical positions;
`center` and `cell_average` are rejected for this method. All calculations use
the supplied physical opinion domain directly, including clipping and cells.

## Physical step and numerical state

An opportunity step uses `alpha_s = influence * dt` and
`q_s = rewiring_rate * dt`, independently. Zero influence can still rewire.
Exposure laws and opinion packets use the frozen old state; edges rewire first,
then the same positive map transports nodes and both edge endpoints. The
internal state has `S=2*opinion_bins` position/mass slots and an `S*S` edge array.
Inactive slots have zero mass; exact duplicate active positions are merged
jointly with their edges. No positive-mass pruning threshold is used.

Compression pools incoming packets by physical cell and preserves aggregate
M0/M1/M2 with at most two bounded positive supports per cell. It does not
preserve each source's conditional moments or the complete edge joint law.
Diagnostics retain those residuals, clipping, machine-underflow handling, and
`E 1 = out_degree * mass` conservation errors. HK retains a finite-count Gaussian
closure; Deffuant uses the exact accepted atomic partner law and does not use
normal quadrature. This method is a representation choice, not a finite-N
account correction or a guarantee of long-time branch convergence.

Rewiring first evaluates the existing gain/loss arithmetic unchanged. If it
would create a negative subnormal edge, with a subnormal operand at that same
entry, a scale-aware source-row check precedes an exceptional positive update.
It retains discordant edges through a survival coefficient in `[0,q_s]` and
distributes the paired removed flux over accepted recommendations, using actual
edge mass rather than amplifying a rounded subnormal neighbor probability.
There is no positive-mass cutoff, negative clipping, or tolerance that accepts a
negative edge; larger/unexplained negatives and invalid inputs remain errors.
Successful legacy rows remain binary64-identical.

The per-step `moving_ledgers[].rewiring_roundoff` and cumulative final
`diagnostics.moving.rewiring_roundoff` expose affected rows/entries, requested
and applied flux, represented gains/losses, their rounding residuals, and the
change from the legacy row. A positive surviving edge can still round to zero
at the machine limit; its count and outward one-subnormal-ulp mass bound are
reported separately. These are floating-point bookkeeping bounds, not a
trajectory-error certificate. Inspection uses the same exceptional update but
does not add to cumulative counters.

### Independent compression controls

The default identity remains `moving_moment_v1`. Three explicitly selected
versions support numerical mechanism experiments with the same physical packet
law, capacity, and common positive node/edge transport:

| `representation_version` | Compression constraint | Information changed |
|---|---|---|
| `moving_moment_v1` | aggregate cell M0/M1/M2, cell-bounded supports | quantile source coupling |
| `moving_moment_hull_v1` | aggregate cell M0/M1/M2, actual positive incoming hull | different supports and coupling |
| `moving_linear_hull_v1` | source-conditioned M0/M1, actual incoming endpoints | adds second moment |
| `moving_moment_source_v1` | same supports and aggregate node law as default, to rounding | changes only source coupling for a frozen input |

The hull moment rule can project an infeasible rounded endpoint variance onto
its feasible interval within an absolute-position roundoff bound; the actual
M2 loss remains in the moment ledger. The linear rule has exact-arithmetic
second-moment increase `sum m_source*p*(x-a)*(b-x)`, between zero and
`cell_mass*(b-a)^2/4`. It must not be interpreted as an M2-preserving fix.
The source rule minimizes the node-mass-weighted L1 conditional first-moment
error **within each bin**, subject to the default aggregate two-point law. It
does not preserve all source means or conditional second moments, and it need
not improve edge XY or nonlinear acceptance. Across-bin cancellation means
this local objective differs from the exported whole-source residual.

All versions retain already representable one/two-position laws, use no positive
mass cutoff, apply also to over-capacity initial compression, and have distinct
scientific identities. They are research controls; no version name certifies
long-time or grid convergence. Representation names are exact and case-sensitive.
The source rule's additional per-worker and initial-compression workspace is
included in the public request working-set guard (512 MiB by default;
`max_request_working_set_bytes` may raise or lower the per-request byte limit).

The linear endpoint control assigns packets using the computed half-open
physical cell faces, correcting quotient rounding when necessary. This avoids
an endpoint being assigned to a cell whose left face is above that endpoint.
The default, hull-moment and source-coupling identities retain the original
floor-quotient bin assignment. This cell-face correction changes no confidence
threshold and is also used by the linear control's initial compression and
observation projections.

## Initial laws and common states

- `initial.type="uniform"`: two Gauss-Legendre supports in every cell and a
  product edge law. The canonical `[-1,1]` initialization preserves the frozen
  scientific baseline's reflected binary64 leaves.
- `initial.type="categorical"`: normalized B-cell probabilities define a cell
  law, represented by GL2 within each cell, with a product edge law.
- `initial.type="atoms"`: encoded one-dimensional `initial.positions` and
  `initial.masses` supply actual points; `initial.probabilities` has shape `0`.
  Optional `initial.edge` is encoded `M*M`. If omitted, a product law is an
  explicit part of this initialization identity. Supplied edge arrays must have
  finite nonnegative values, zero incident edges at zero-mass points, and the
  fixed-degree source marginal. They are preserved jointly.

`protocol.NodeEdgeProjection` optionally carries encoded `positions`. With
positions, `rho` and `edge` describe actual atoms; without them, the existing B
projection is interpreted at B physical cell centres, retaining its supplied
edge law. It is never silently turned into a product law or a continuous cell
law. A state with `M<=2B` retains all its actual positions at initialization. A
larger state first undergoes one explicit common positive M0/M1/M2 compression
of nodes and edges; `initial_compression_ledger` records the loss of conditional
and joint information. This initial map is distinct from an exact shared state.

All encoded arrays use the ordinary `base64+zlib+f64le` codec. Old projection
decoders reject the new positions field rather than discarding it.

## Output and observations

Ordinary `snapshots.rho/edge` and `final_rho/edge` remain B-dimensional physical
cell pushforwards for old plotting consumers. They are read-only and never fed
back into dynamics. Snapshot requests additionally return:

| Field | Shape | Meaning |
|---|---|---|
| `native_positions`, `native_masses` | records × S | actual support and node measure |
| `native_edge` | records × S × S | actual edges when edge snapshots are requested |
| `native_velocity`, `native_rewiring_flux` | records × S / records × S × S | actual-support fields under corresponding switches |
| `native_node_potential`, `native_edge_potential` | records × S | actual-support potentials under corresponding switches |
| `node_energy`, `edge_energy` | records | energies computed before any observation projection |
| `moving_ledgers`, `moving_ledger_steps` | records / records | last-step source/moment/underflow ledger and its exact step |
| `final_native_positions`, `final_native_masses` | S | final actual support with any requested final state/potential |
| `final_native_edge` | S × S | final edge state under `final_edge` |

Final native potentials follow the ordinary final-potential switches. B-grid
potentials describe the B projection and cannot reconstruct native energy.
At step zero the snapshot ledger is empty; any initial compression ledger is
reported separately in diagnostics. A ledger at step k>0 describes only k-1 to
k, not the accumulated interval since the preceding snapshot. Native positions
are stored at every requested snapshot, including unchanged
support counts. The diagnostics distinguish physical B from native S.

Online energies and homophily use actual positions. Polarization and subjective
observables use exact actual pair distances; their uniform reference PDF stays
on the original physical B-cell reference, rather than changing with atom
labels. This exact pair-distance observation can cost more than fixed-grid
statistics. It does not alter evolution.

Trace frames with state snapshots contain `positions` and native `rho/edge`,
velocity and potentials. `projected_rho/projected_edge` contain B-cell
pushforwards. The trace's top-level `axis` is only the B observation axis.
`InspectFrozenState` returns a native source `axis`; its compressed `transition`
acts into `next_positions`, which must accompany its columns.

## Stopping, continuation, and validation

State stopping uses the common-hat upper bound including support movement, not
cell masses alone. It is deliberately conservative during atom repacking.
Checkpoint rates and patience are per opportunity step, retaining the ordinary
`minimum_steps`, `check_every`, and `patience_steps` meanings. Scalar times are
`step*dt`. A stopped endpoint is recorded even between regular scalar records.

Trace continuation preserves stopping history, accumulated exact split energy
budgets, and the online pathway integral without repeating observations.
The energy budget is a telescoping identity for the implemented rewiring/motion
split, not a Lyapunov claim.

The imported independent compression/kernel/weak-force/Structure/stopping
fixtures live in `internal/movingmoment`. Public integration tests cover strict
codec and identities, standard-domain baseline binary64 equality, independent
alpha/q clocks, native/projection snapshots, nonproduct atomic initialization,
initial common compression, continuation and budgets, zero influence, physical
domain predicates, and repeatable 1/2/4-worker execution. Full long-time and grid
convergence are separate scientific experiments.

Moving working-set validation counts native and projected histories, sampled
ledgers, raw packet compression, and over-capacity initial rectangular transport.
The public request budget defaults to 512 MiB and can be configured with the
top-level positive integer `max_request_working_set_bytes` (bytes). The same
request limit applies to native atomic initialization, full moving workspace,
snapshots and inspection/trace workspace; no process-wide setting is changed.
A conservative
worst-case packet estimate can reject large HK B/Q configurations before running.
