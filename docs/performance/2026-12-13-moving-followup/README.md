# Moving follow-up, 2026-12-12/13 JST

This follow-up audits the selectively integrated handoff, tests the original
slow requests, and keeps numerical resolution separate from execution speed.
The original requests retain epsilon .2, alpha .02, r=0, Q33, 24,000 maximum
steps, 6,000 minimum steps and 2,000 patience steps. Runs are serial, with four
Go workers and one BLAS thread. Each request has a 600-second limit.

## Original slow requests on the integrated implementation

| Recommender | B | Wall seconds | Outcome |
|---|---:|---:|---|
| Structure1 | 161 | 221.31 | Original state/energy rule converged at step 10,150 |
| Structure1 | 241 | 274.05 | Original state/energy rule converged at step 7,990 |
| Structure1 | 321 | 500.47 | Original state/energy rule converged at step 7,990 |
| Opinion4 | 321 | 600.05 | Terminated at limit; last heartbeat is a lower bound of 7,700 steps |

All four request files match the earlier request bytes and hashes. Completed
responses passed independent checks of finite scalar/encoded values,
nonnegative native masses, stopping diagnostics and the energy patience
interval. The timed-out request has no complete final response; its final
energy, exact last step and convergence are unknown. Earlier attempts ran
concurrently, so their checkpoint times are not used as an isolated algorithm
speed ratio. The full S4 queue and result index are not resumed or updated.

## Process lifecycle fixes

Parallel batch cancellation now records the originating worker exception
before derived cancellation can complete a later future. It retains exception
identity, including falsey exception objects. Explicit interruption in the
coordinator remains the exception propagated after child cleanup.

Process launch and reader setup belong to the same cleanup scope as ordinary
execution. Failed reader startup terminates the existing child, closes all
created pipes and joins only readers which actually started. This applies to
both parallel and streaming execution. Event-ordered regressions reproduce
the old failure paths without relying on probabilistic sleeps. The final
isolated suite has 14 tests, including existing interruption and large-input
coverage. Formal installation passed the complete 39-test Python suite.

## Native compression candidate: not installed

Default and incoming-hull native transport do not consume
`BinCompression.Residuals`. Source projection diagnostics in `LastLedger` are
instead computed from the final common transition. The candidate therefore
omits only the private input-probability/first-residual/second-residual sums
and their unused output slice on that path. Public compression APIs and the
complete collector retain all fields. Source-mean and linear-hull controls
retain their original compressor. No tail threshold, probability pruning,
quadrature change or tolerance-based freezing is introduced.

The candidate passes independent comparison of 21 native fixtures and 456
complete frames, 5,888 continuous steps against previously certified streams,
12 rewiring-callback runs and four all-observable/all-snapshot public runs.
Physical X/m/E, private compensated ledger fields, transitions and cumulative
counters match by bits. Dedicated tests cover mode switching, workspace
poisoning, underflow/signed zero, worker changes, bounds and first-error order.

Ordinary public CLI requests were compared in two serial ABBA groups per case.
The timer covers process launch, execution and output, with no per-step memory
statistics probe, state reset or digest. All complete responses matched after
decoding floating arrays; only elapsed time was excluded.

| Fixed-horizon request | Workers | Paired speed ratios, groups 1 / 2 |
|---|---:|---:|
| B161 HK Structure1, r0, 512 steps | 1 | 1.153 / 1.326 |
| B161 HK Opinion4, r32, 512 steps | 1 | 1.158 / 0.976 |
| B321 HK Opinion4, r0, 256 steps | 4 | 0.876 / 0.923 |
| B241 DD Opinion4, r0, 128 steps | 1 | 1.068 / 1.044 |

A ratio above one means the candidate was faster. The Structure1 baseline
A/A endpoint ratios were .754 and 1.575, exposing substantial machine drift;
its paired means are not precise causal speed estimates. Opinion4 W1 had
mixed directions. The W4 candidate was slower in both groups despite much
smaller baseline endpoint drift. The short DD control had no large regression
but does not establish late-tail speed. These observations do not support
default installation. The candidate, its successful correctness gates and
all positive/negative samples remain in artifacts; production retains the
accepted complete-residual compressor. No adaptive candidate rerun was made.

A separate continuous profile advances the same B321 Opinion4 initial state
for two warmup and 24 sampled steps, with no per-step probe or reset. Complete
final scientific digests match. Baseline focus coverage is 99.24%; compression
accounts for 68.85% of focused CPU, including stable sorting at 14.23%, while
packet preparation accounts for 23.65%. These cumulative stacks overlap.
Sorting is no longer the earlier 75% bottleneck after the accepted radix work.
Private source preparation with ordered scientific reduction and compression
allocation ownership remain possible study directions; neither was implemented
or given a new speed promise in this follow-up.

Both Accelerate and pure-Go complete Go suites passed on the formal source.
The first three integration groups also passed their package checks on a tree
which does not yet contain the moving integration, checking commit dependencies.

Evidence resides in the paper repository at
`artifacts/2026-12-12-moving-2h-followup/`: `control/slow_points_summary.json`,
`review/handoff/SLOW_POINTS.json`, `review/transport/bindings_r4_acceptance.json`,
and `validation/native_independent_r1/ACCEPTANCE.json`.

These are execution and lifecycle changes. They do not establish grid
convergence or resolve the separate microscopic/mesoscopic peak discrepancy.
