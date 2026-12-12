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

Compression preserves the stable position order of every incoming packet.
One or two actual positions use stable filters when all records lie on those
supports; other clouds sort uint32 indices with stable MSD radix buckets.
Equal-position packets, including signed zeros, retain their input order.
The three bin-exclusive key/index arenas use 16 bytes per packet, included in
the request budget. Records remain 48 bytes. Probabilities, positive tails,
quadrature and projection accumulation order retain their existing semantics.

The kinetic adapter retains its own exact copy of the observation axis and
reuses pair geometry only while every position has the same binary64 bits.
Physical stepping, stopping checks and scheduled observations still execute;
even a signed-zero coordinate change invalidates the geometry cache.

Positive edge transport owns its intermediate workspace and clears exactly
the rows written by its preceding call, retaining complete destination clears.
Sparse pure-Go Structure Gram execution is guarded by the selected concrete
backend and pinned Gonum version/checksum; other builds use the original Gram.

After a real validated step leaves complete X/m/E and every cumulative
scientific diagnostic bit-identical, a private fixed-point replay may reuse
that step. All model inputs and state buffers are checked on every reuse;
overlapping storage, changed exports and rewiring callbacks take a real step.
Structure replay additionally requires the stateless Gonum backend. Stopping,
scheduled observations and progress still advance step by step. Ledgers and
transition rows remain independently owned. Read-only byte views compare float
encodings, preserving signed zeros and NaN payloads without numeric conversion.

See docs/performance/2026-12-12-moving-handoff/HANDOFF.md for the validation,
portable requests, retained round-one baseline and unfinished pressure run.
