# Exact incoming sort, second optimization round

The selected candidate is a stable most-significant-digit radix sort of packet
indices. It retains complete records and the exact stable order used by the
first round. No packets, probabilities, quadrature nodes or positive tails are
merged or removed.

For finite positions, complementing negative binary64 bit patterns and flipping
the sign bit of nonnegative patterns gives monotone unsigned integer keys.
Both signs of zero receive the same key; their original record bits are kept.
Stable counting/scattering by the highest differing eight key bits, followed
by stable refinement inside each bucket, therefore gives the same ordering as
the original numerical comparator. Small buckets use stable insertion sorting.
An entirely ordered input returns immediately. Finally, permutation cycles move
every full record to its sorted destination without recomputing floating values.

The index limit is explicit: counts exceeding uint32 range use the original
in-place stable sorter. Each ordinary bin borrows disjoint slices of global
key/order/scratch arenas. Their total retained size is bounded by the largest
whole-step packet count, with 8+4+4=16 bytes per packet. The first round's merge
buffer used 24 bytes per packet. Accordingly, the packet working-set estimate
changes from 21 to 20 binary64 units; the remainder of that term is unchanged.
MSD recursion consumes at least eight differing key bits per full partition
(or all remaining bits), so depth is at most eight. Its histogram is 256 uint32
counts per level and compression worker.

The experiment compared the first-round half-buffer merge, natural runs,
indirect LSD radix at 8/11/12/13/16-bit widths, direct record radix, and indirect
MSD radix at 8/11-bit widths. The broad fixture run retained the strongest
candidates: merge, LSD13, and MSD8. Inputs are actual largest-bin packet arrays
from HK / epsilon=.2 / Q33 / Random / rewiring probability .04, at B81 and B241,
both initially and after 30 real steps. Additional sorted and seven-position
tie-heavy forms retain the same record count and payload.

Representative paired sort-only times (two samples, microseconds):

| Input | First-round merge | Selected MSD8 |
|---|---:|---:|
| B81 initial actual, 11702 records | 402–408 | 178–181 |
| B241 initial actual, 11814 records | 429–438 | 166–167 |
| B81 step30 actual, 12968 records | 527–532 | 245–256 |
| B241 step30 actual, 14420 records | 625–645 | 250–251 |
| Already sorted forms | 35–47 | 16–23 |
| Seven-position tie forms | 258–340 | 140–180 |

These are sort-only measurements, not full-trajectory speedups. Results and
all tested candidates are retained in `sorting-initial.txt`,
`sorting-widths.txt`, `sorting-fixtures.txt`, and parsed `sorting-fixtures.json`.
The initial/width experiments preceded the final specialized 256-counter MSD
helper; the broad fixture output corresponds to the retained experiment source.

Correctness uses the standard library stable sorter as an independent ordering
oracle. It covers full finite binary64 bit patterns, subnormals, adjacent
floating positions, repeated positions, positive/negative zero, ascending and
descending input, sizes around insertion/radix boundaries, repeated workspace
reuse, and bin-exclusive arena slices with several worker counts. Full
compression and public-request numerical comparisons are recorded by the
integration checks separately.

Reproduce the broad fixture comparison from the mesoscopic model repository:

```powershell
$env:GOMAXPROCS='1'
$env:MOMENT_COMPRESSION_WORKERS='1'
$env:MOMENT_TRANSPORT_WORKERS='1'
go test -overlay D:/Research/extended-hk-model-paper/artifacts/2026-12-12-moving-practicality/optimization-round2/sorting-overlay.json ./internal/movingmoment -run '^TestRound2SortingCandidates$' -bench '^BenchmarkRound2Sorting/.*/.*/.*/(merge|radix13|msd8)$' -benchtime=200ms -count=2
```

The overlay adds only an experiment test file virtually. The production
`BenchmarkIncomingSort` also retains the original standard stable sort and the
first-round merge as references for the selected adaptive radix implementation.

The recorded sort experiments use the 48-byte record layout present at the
start of this round. If the production record layout is subsequently reduced,
reproduce those frozen experiments from
`C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/round2-baseline`, using
`sorting-baseline-overlay.json` instead. The optional insertion-threshold
experiment is separately retained in `sorting_thresholds_test.go` and
`sorting-thresholds-baseline-overlay.json`; it leaves the measured experiment
source and its recorded SHA-256 unchanged.

The later threshold sweep (`sorting-thresholds.txt`) compared insertion limits
8, 16, 32, 64 and 128 on the same four actual fixtures. It found no consistent
improvement over 32, so the production limit stays 32. Its warm-up used an
all-zero ordered array, which returned before allocating index workspaces; the
first timed iteration therefore includes one setup allocation. The displayed
amortized B/op values are not a steady-state allocation measurement and were
not used to justify the choice. The earlier broad fixture comparison prewarmed
the scratch arrays and reported zero allocations per operation.

A proposed cross-step stable-permutation cache was audited and rejected. The
safe acceptance test requires the current positions to be nondecreasing along
the cached permutation and original packet indices to increase inside every
exact-position tie (including opposite signs of zero). No numerical values
would have been cached. Across 60-step B81 and 30-step B241 trajectories for
both Random and Opinion4, no eligible bin passed this exact test. An 80-step
audit of the saved positive-tail B241/epsilon=.4 state passed in 81.3% of bins,
but those bins contained only 20.2% of eligible packets; expensive bins usually
changed their order. There were also 213 tie-order failures, demonstrating why
the stable-tie test cannot be omitted. A private double-buffered cache would add
8 bytes per packet, and the observed hit rates did not justify that memory and
implementation cost. No cache was added.

This audit deliberately used a nonnil read-only rewiring observer, forcing a
real physical step and disabling the independent stationary-step replay. Its
source, exact counts and console output are retained as
`sort_permutation_audit_test.go`, `sort-permutation-audit.json`, and
`sort-permutation-audit.txt`; `sort-permutation-audit-overlay.json` reproduces it.
