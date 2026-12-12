# Profile reproduction and retained evidence

The text profiles are retained here; binaries and raw pprof files remain under
`C:/Users/zhaoj/AppData/Local/Temp`. No study records were rewritten.

`late-sparse.json` compares the original binary with the final stable-merge and
exact-axis-cache binary, interleaving before/after twice per variant. All 1000-step
responses agree bit for bit after removing only `diagnostics.elapsed_seconds`.
This starts from the saved final B241 / epsilon=.8 / Random / ratio=0 state,
disables snapshots, and records scalar observations every five steps. It isolates
late-state work from the large fixed output cost of a five-step snapshot request.

| Variant | Before native seconds | After native seconds |
|---|---|---|
| Polarization, homophily and energies | 2.736405, 2.661589 | 0.943585, 0.927009 |
| Energies only | 1.001302, 0.937421 | 0.849192, 0.744403 |
| No scalar observations | 0.706466, 0.742428 | 0.789065, 0.724726 |

Earlier paired timing during profiling is also retained in `late-sparse-profile-run.json`.

The sparse CPU profiles compare the stable-merge implementation immediately
before and after the exact-axis cache. Before caching, `Plan.UpdateGeometry`
accounted for 62.12% of sampled CPU; after caching it was below the displayed
cutoff. The physical solver still advances and validates every step. Only
observation geometry whose complete axis has identical binary64 bits is reused.
Native elapsed time in these instrumented runs was 2.689141s and .968564s.

The B81 HK / cell-moments / uniform benchmark restores identical X/m/E each
iteration and warms packet workspaces before timing. Before/after outputs and
profiles are retained in `benchmark-hk-b81-*.txt` and `profile-hk-b81-*.txt`.
The measurements were 266.989ms and 95.104ms per step. The first profile used the
default `GOMAXPROCS=16`; the second explicitly used one Go execution slot. Both
used one compression and transport worker. These exploratory profile numbers
are not a controlled throughput experiment; use the paired public-request
comparisons for final performance claims. Stable sorting fell from 71.95% of
sampled CPU to 37.57%, with compensated sums becoming a larger remaining cost.

Three sorting candidates were tried on the largest bin of actual initial HK
packets: standard in-place stable sorting, indirect pdqsort with original-index
tie breaking, and buffered stable merging. B81 sort-only samples were about
3.15–3.23ms, 1.27ms and .44–.56ms respectively; B241 samples were about
3.47–3.60ms, 1.37ms and .47–.62ms. Half-bin scratch retained the merge performance
while using 24 extra bytes per worst-case packet. The retained production
benchmark `BenchmarkIncomingSort` compares the standard sorter with the chosen
half-buffer merge. The discarded candidates are not production code.

Run the paired late-state diagnostic from `D:/Research/extended-hk-model`:

```powershell
& .venv/Scripts/python.exe D:/Research/extended-hk-model-paper/artifacts/2026-12-12-moving-practicality/optimization/late_sparse_profile.py --before C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/smp-kinetic-before.exe --after C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/smp-kinetic-cache.exe
```

Its `--prepare-only` option writes the three encoded requests without running
any solver. It reads the original saved state through `compare_solver.py`.

Run a sparse CPU profile from `D:/Research/social-media-mesoscopic-models`:

```powershell
$env:GOMAXPROCS='1'
$env:MOMENT_COMPRESSION_WORKERS='1'
$env:MOMENT_TRANSPORT_WORKERS='1'
$env:MOVING_SPARSE_REQUEST='C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/sparse/all_observables.json'
go test -overlay D:/Research/extended-hk-model-paper/artifacts/2026-12-12-moving-practicality/optimization/overlay-sparse.json ./kinetic -run '^TestReviewSparseProfile$' -v -cpuprofile C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/sparse/cpu-cache.out -o C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/sparse/profile-cache.test.exe
go tool pprof -top -nodecount=35 C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/sparse/profile-cache.test.exe C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/sparse/cpu-cache.out
```

The overlay adds `kinetic/review_sparse_profile_test.go` virtually, using the
retained `profile_sparse_overlay_test.go`; it does not edit the solver checkout.
The original temporary overlay was
`C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/sparse/overlay.json`.

The post-change B81 benchmark/profile command used the same one-worker variables:

```powershell
go test ./internal/movingmoment -run '^$' -bench '^BenchmarkMovingStep/hk/cell_moments/uniform$' -benchtime=3s -count=1 -cpuprofile C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/moving-after-cpu.out -o C:/Users/zhaoj/AppData/Local/Temp/moving-perf-20261212/moving-after.test.exe
```

The original B81 profile files are
`C:/Users/zhaoj/AppData/Local/Temp/moving-review-cpu.out` and
`C:/Users/zhaoj/AppData/Local/Temp/moving-review.test.exe`. The pre-cache sparse
files are `sparse/cpu.out` and `sparse/profile.test.exe` under the task temp folder.
