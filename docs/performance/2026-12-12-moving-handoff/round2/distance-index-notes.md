# Exact dynamic-distance indexing

Production keeps every original pair distance and zero-support distance. The
private lookup changes from `map[float64]int` to `map[uint64]int`, keyed by the
binary64 bits of the already computed absolute distance. This enables Go's
integer-key map path without changing distance generation, sorting, unique
distance order, bins, the fixed physical reference, or any observation formula.

Absolute distances canonicalize both signs of zero. All other non-NaN absolute
binary64 values have the same equality relation as their bit patterns, including
positive infinity. The original float map never matches a NaN key; the integer
path explicitly omits NaN insertions and returns the same missing-key index zero
for a NaN lookup. NaNs remain in the distance array, preserving downstream
nonfinite arithmetic rather than replacing it with a finite observation.

`distance_index_test.go` in production retains the frozen float-map updater as
an oracle. It checks axis, distances, every distance-bin index, concordance,
interaction weights, unchanged reference PDF, and all observed series/pathway
values by bits. Fixtures include signed zero, different NaN payloads, infinities,
overflowing differences, subnormals, empty/singleton axes, and repeated resizing.

The exploratory benchmark was pinned to logical CPU 2 (affinity mask 4) with
`GOMAXPROCS=1`. It repeatedly rebuilds identical S482 geometry after warming its
workspaces. In the first paired run:

| Geometry | Float-key map | Integer-key map |
|---|---:|---:|
| Nonuniform actual positions | 56.6–71.6ms | 27.3–31.9ms |
| Uniform positions | 14.3–16.6ms | 9.22ms |
| Late-state cell centres plus two moving positions | 14.0–14.4ms | 9.10–9.84ms |

Absolute times varied between runs; raw outputs are retained in
`distance-index-map.txt`. These are geometry timings, not whole-trajectory
speedups. Full public-request comparisons are recorded separately.

A deterministic open-addressed uint64 table was also prototyped and passed the
same oracle. A direct three-way comparison (`distance-index-custom.txt`) found
another roughly 15–35% geometry improvement relative to the integer map:
nonuniform 24.4–25.9ms to 16.8–20.0ms, uniform 8.96–9.30ms to 7.50–7.71ms, and
late geometry 8.15–8.43ms to 7.13–7.23ms. It was not adopted: it roughly doubles
index storage and adds hash/resize machinery, while the expected benefit in the
200-step positive-tail request is only around 1–2%. The simpler integer map is
the retained change. Custom table source and its overlay remain artifact-only.

Reproduce the integer-map experiment from the mesoscopic model repository:

```powershell
$taskProcess=Get-Process -Id $PID
$taskProcess.ProcessorAffinity=[IntPtr]4
$env:GOMAXPROCS='1'
go test -overlay D:/Research/extended-hk-model-paper/artifacts/2026-12-12-moving-practicality/optimization-round2/distance-index-overlay.json ./kinetic/statistics -run '^TestRound2DistanceIndexBits$' -bench '^BenchmarkRound2DistanceIndex/S482/' -benchtime=200ms -count=2
```

`distance-index-custom-overlay.json` selects the separate custom-table prototype
and the direct float-map/integer-map/custom-table comparison. The production
`BenchmarkDynamicDistanceIndex` compares the frozen float-map updater against
the retained integer-map updater without an overlay.
