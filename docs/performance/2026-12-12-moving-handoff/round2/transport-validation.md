# Exact sparse transport and validation

These changes build on the accepted uncommitted round-one source snapshot recorded in `baseline-source.json`. They introduce no positive-mass cutoff, probability pruning, normalization change, or altered reduction tree.

## Validation

An exactly zero-mass source cannot have any nonzero outgoing edge. Its row is scanned in groups of eight IEEE-754 bit patterns, ignoring only the sign bit when testing exact zero. A group containing any nonzero is checked in its original order, so the first invalid edge or positive outgoing-edge error is retained. Active-source rows retain their original column-order sum. After skipping either sign of zero, an unsigned bit-pattern comparison identifies every negative, NaN, and infinite edge in one check.

The node checks, row residual updates, total-mass reduction, and deferred smallest-column incoming-edge error retain their original order. Public positions, masses, and edge arrays remain read-only during validation. `validation_sparse_test.go` compares errors and both residual counters bit for bit against a frozen round-one validator across array sizes straddling eight-slot block boundaries and all representative edge bit classes.

Initial same-process microbenchmarks at 482 supports measured approximately 192→69 microseconds with two active supports, 207→99 with 120, and 455→256 with all 482 active. These are kernel measurements, not whole solver speedups. No allocations are added.

## Positive common transport

During the existing node accumulation, a transient mask records every destination of every transition entry from an exactly nonzero source. The second endpoint pass skips only scratch rows that cannot have received a contribution. All source, column, and entry reductions within a retained output stay in the original order. Input/output/scratch clears remain complete, preserving general caller ownership and stale-buffer behavior.

The mask deliberately does not use the represented next node mass: a weighted node product may underflow to zero while an edge product remains positive. It also does not mask target columns with zero node mass. Such invalid incoming edges must still reach validation. Tests retain both controls, signed zeros, stale NaNs in output buffers, negative cancellation inputs, and worker counts 1, 2, 4, and 100.

The initial transport benchmark used the frozen serial scientific oracle. A second benchmark revision uses an exact copy of the accepted round-one `ForRanges` executor, so closure and worker overhead are included on both sides. The general caller-owned-scratch function keeps complete clears and consumes one transient mask byte per support.

The moving solver now uses `PositiveTransportWorkspace` instead. It owns its scratch matrix and never lends that matrix to callers. Every potentially written row is recorded from transition reachability. On reuse, only its previous rows need clearing; if every row was touched, one contiguous full clear is used. Caller-owned mass/edge destinations are still completely cleared. The serial path invokes direct helpers instead of escaping worker closures, giving zero steady allocations. Size changes in both directions and dirty output buffers are checked against the frozen scientific oracle, including NaN/Inf input edges and positive products whose node masses underflow.

`benchmark-owned-transport-adaptive.txt` records the accepted adaptive-clear version. Sparse kernels improved approximately 3–4 times over the round-one executor and roughly twice over the first mask-only optimization; the dense case no longer regressed in this paired run. Absolute timings drifted between measurement windows, so use within-file ratios and the independent public-request comparisons for conclusions. The owned scratch replaces the old solver scratch allocation; persistent row/mask metadata occupies approximately nine bytes per support.

## Guarded sparse Gram

Packing active histogram rows into a smaller Gemm can alter the selected BLAS implementation's reduction tree. The accepted `SparseRowGram` instead verifies the dependency version, known module checksum, absence of replacement, and currently selected concrete implementation before using the same Gonum v0.15.1 DotUnitary kernel and original 64-wide inner-block additions. Other dependency versions, unknown/missing checksums, replacements, backends, custom wrappers, dense inputs, and negative/nonfinite inputs retain the unchanged `RowGram`. Both zero signs are retained as exact zeros; no positive weight is omitted. Extra destination suffix elements remain unchanged.

The production regression grid contains 913 valid dimension/sparsity matrices, straddling 64-wide block boundaries and including subnormal values and signed zeros. Separate tests authenticate module-version/replacement fallback and live selected-BLAS replacement. Independent review verified the pinned dependency's blocking and unit-stride Ddot path.

`gram-pair-build.json` freezes the common source and both binaries. `structure-sparse-gram-first.json` compares complete public requests, excluding only the elapsed-time field. All raw JSON hashes match. A saved evolving B241 Structure case improved from 3.829 to 2.104 seconds over 75 steps (1.82 times); the broader-confidence case improved from 11.609 to 10.140 seconds (1.14 times). The stationary case already used the independent full-step replay and improved from 0.0925 to 0.0652 seconds.

`structure-histogram-cache-audit.txt` rejects a separate histogram-equality cache: no independent whole-histogram hits occurred in uniform or evolving cases. Hits in the stationary case were already covered by the stronger complete-state cache.
