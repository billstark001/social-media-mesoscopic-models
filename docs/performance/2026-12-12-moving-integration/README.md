# Exact moving solver performance integration, 2026-12-12

This change selectively combines local profiling work with
`codex/moving-performance-handoff-20261212` at
`ebf564a7c01043ff56319e494a114f8199b6d5b2`, based on `a65155a`.
It retains the moving representation, quadrature, stopping criteria and
floating-point reduction order. Performance controls are separate from model
resolution; none introduces a tail cutoff or a tolerance-based freeze.

The selected compression path uses stable LSD sorting of original uint32
indices, cached integer float keys and an in-place record permutation.
Signed zeros share an ordering key while retaining their original record bits.
Worker scratch uses the sum of the largest W bin packet counts, rather than
full-step records per worker. Each bin owns its results and the final fold
remains in ascending bin order.

The handoff contributes normal-factor decomposition, nonnegative compensated
sums, singleton groups, exact division-by-one elimination, overwrite-safe
records, owned positive transport scratch, sparse zero-row validation,
geometry/distance lookup reuse, guarded sparse Gram evaluation and exact
fixed-point replay. The Python runner also preserves cancellation while
draining native children; a large-stdin callback interruption regression is
included. The sparse Gram optimization falls back to the original backend
unless the exact supported Gonum dependency and concrete implementation match;
Accelerate keeps its original RowGram path.

Replay requires a real validated step with unchanged complete X/m/E bits and
unchanged cumulative scientific diagnostics. Configuration, quadrature,
backend, buffers and aliases are checked again. A non-nil rewiring callback
forces a real physical step; replay preserves ordinary observation and stopping
schedules. Returned ledger/transition rows remain independently owned.
Existing real late fixtures did not demonstrate replay eligibility;
its speed benefit is not established for those trajectories.

`Solver` and `PositiveTransportWorkspace` contain mutable scratch. Do not
shallow-copy them after use or step the same instance concurrently.

The default sorting settings are `MOMENT_RADIX_BITS=auto` (8 below 4096
records, otherwise 11), `MOMENT_RADIX_MIN_RECORDS=256` and
`MOMENT_RADIX_SORTED_CHECK=0`. Explicit digits 6/8/11 are supported. These
settings change integer sorting work, not the final stable record sequence.
Compression/transport worker controls retain their existing meanings.

Request admission still defaults to 512 MiB and accepts the existing
`max_request_working_set_bytes` override. The estimate now includes sorting
keys/indices, worker metadata and optional replay/transport/Gram storage.
It is a conservative estimated working set, not an operating-system RSS cap;
full-P admission bounds are retained even when worker slots are much smaller.

The peer MSD sorter and more aggressive one-support fusion were not included
in this initial combination. Score-power specializations and unconvincing
small marginal candidates were also left out. The Windows/pure-Go handoff
goldens and speed ratios are not treated as Mac/Accelerate results.

Local acceptance includes all Go tests under Accelerate and pure Go, targeted
race tests, Python cancellation regressions, a frozen independent compression
oracle, 30,482 fuzz executions, 21 native fixtures with workers 1/2/4 (456
complete frames), 5,888 continuous steps compared to certified old streams,
and an unseen B481 one-step test with workers 1/4. Physical arrays, private
compensated ledgers, transitions and cumulative counters are compared by bits.

Final public-request parity, measured performance and installation identities
are recorded with the integration evidence. Raw artifacts remain in the paper
repository under `artifacts/2026-12-12-moving-acceleration-4h/`; they are not
copied into the production repository. No S4 simulation is restarted by this
change.

On this Mac (Go 1.27.4, darwin/arm64, Accelerate, one worker), one complete
ABBA comparison of a public B161 HK Opinion4 request (epsilon .2, q .64,
Q33) ran the same first 512 steps, retaining adaptive diagnostics. The old
v2 implementation took 180.365 and 184.661 seconds; the integrated version
52.660 and 52.147 seconds: about **3.48x** by the ratio of the two means.
All response fields, including energy curves, final native arrays and stopping
diagnostics, matched exactly after decoding float arrays. Only
`result.diagnostics.elapsed_seconds` was excluded. This is one finite-horizon
request, not an S4 completion-time prediction. A separate B81 16-step request
with all observables and rewiring callbacks also matched every result bit;
its short timings are not used as a speed claim.

Public-request evidence SHA256: `d9498c432b3aa7b63224f48012d49c5781eeacdf11232fe8dfcdf6a8a056074e`.

The completed 216-block instrumented frozen-state screen compared this exact
combination against v2. Four more expensive representative states showed
median paired speedups 3.51–3.69x with one worker and 2.67–2.88x with four;
the two faster late fixtures showed smaller gains (1.14–1.20x and
1.07–1.12x respectively). These are selected frozen-state observations.
All three ABBA groups and the contemporaneous W4 A/A control are retained,
including inversions. Combined versus worker-keycache margins are reported
separately; historical ratios are not multiplied.

Three independent W1 memory fixtures were also measured in isolated children.
For the warmed B321 Opinion4 fixture, whole-child peak RSS was about
343.16 MiB for v2 and 180.30 MiB for the combination; for B161 epsilon .2
step512, 142.84 versus 75.61 MiB; the much smaller DD fixture was 28.77
versus 26.36 MiB. Peaks include input loading, setup, explicit GC and probe
reporting, so these values are not exclusive buffer costs or a universal
RSS bound. Sorting scratch retention is included, unlike warm alloc/step.

Frozen-screen summary SHA256: `c2ea00019d17ef57203d79735ab7b9f6ad45f24e5dc7e84f4ff720c7bede4ac0`.

The W4 B321 A/A groups ranged from 0.664 to 1.333 (median 0.942), despite
identical binaries. W4 wall-time precision is consequently limited; small
margins and historical W4 inversions do not support an intrinsic-regression
claim. The added handoff pieces contributed only about 1–3% median margins
over the already optimized keycache parent in this screen; several groups
reversed, so individual feature gains are not established. Their inclusion
also uses correctness, ownership and backend fallback evidence.


Later benchmark audit and follow-up (2026-12-12): the original frozen/profile
helper calls `runtime.ReadMemStats` before and after each Step. Local Go 1.27.4
`runtime/mstats.go` stops the world and flushes mcaches in that call. Excluding
the call from the timer still changes allocator state for the next Step.
Thus those frozen/profile numbers describe an instrumented experiment;
allocation-related percentages, including Darwin MADV_FREE_REUSE, cannot be
read directly as an ordinary continuous solver's per-step cost. The independent
public CLI comparison above has no such per-step probe and remains valid.

A new block helper reads memory statistics only before warmup and after the
whole measured block. It reports Step wall time separately from reset work;
CPU includes reset, and allocation counts include warmup. It records cache
replay policy and full final scientific-state digests. A 144-block test of exact
Entry/Residual slice preallocation passed all bit gates, including 5,888
continuous steps, and reduced allocation counts by roughly 34–39% in that
specified scope. It did not show a general speed advantage: most W1 margins
were around one percent, with about two percent in one Structure fixture.
W4 null bias prevents interpreting its small apparent gains reliably. The
candidate remains outside main.

The same-slot MSD8 alternative also passed complete-order and numerical gates
but showed no broad benefit over LSD in its 120-block instrumented screen;
four W1 HK fixtures were slightly slower, with only a small DD-only margin.
It remains an experimental backend. Neither follow-up ratio is multiplied
into the public 3.48x result. All original observations and failed harness
preflights remain archived with their source and binary identities.


A final lazy-first-append seed experiment (64 Entry / 32 Residual capacity,
bounded by source count and allocated only on a real append) also passed the
full bitwise gates and 5,888 continuous steps. Its 60 W1 A/A+ABBA blocks did
not support a general speed advantage: four fixture medians were 0.977,
1.009, 1.005 and 0.986, with A/A variation around six percent. For the sparse
DD fixture, the specified allocation-byte scope increased by about half.
It was not installed, and no public speed claim was made for it.

Future work may investigate a native-step-only path that avoids computing
per-source compression residual outputs which its transport does not consume,
while retaining complete public compression diagnostics and all actual
LastLedger/state counters. This is a design proposal, not an implemented or
validated optimization. Source-private packet parallelism is a separate,
more invasive option; deterministic reductions, error priority, ownership and
working-set bounds must be preserved before any speed claim.
