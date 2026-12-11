# Moving moment engine

Production internal engine ported from scientific baseline 426 in the
2026-12-11 solver handoff. The core files retain its positive common node/edge
transport, bounded two-node per-cell M0/M1/M2 compression, exact atomic Deffuant
partner law, HK finite-count Gaussian mixture, and histogram-L0 regularization.
No positive-mass cutoff is introduced. Public request, domain, observation and
trace adapters live in kinetic/moving.go.

The imported independent fixtures remain in this package. Exact performance
changes must be validated separately from changes to this numerical model.

The engine accepts explicit canonical parameters. Public request defaults are
resolved by the kinetic adapter; scientific fixture conveniences and diagnostic
affine kernels exist only in tests. Production node/edge transport and histogram
Gram execution use the shared numerics package. Stopping decisions use
internal/stopcontrol, while the moving state metric and energy reductions stay
with this representation.

Physical stepping reuses private kernel buffers and compression accumulators.
Incoming scaled records occupy disjoint bin slices of one full-step arena, so
retaining scratch capacity does not multiply the packet peak by worker count.
Source accumulators are private to each compression worker. Compression results
and last-step ledger arrays retain independent ownership, and results are folded
in ascending bin order regardless of worker scheduling.
