# social-media-mesoscopic-models

Go runtimes for mesoscopic reductions of the social-media opinion model:

- `smp-lifted`: finite-`N` stochastic lifted terminal probabilities;
- `smp-kinetic`: deterministic measure or strong-form Fokker--Planck evolution with online density observables and no full-trajectory output;
- `smp-transfer`: paired deterministic/stochastic `naive` and `base` finite-exposure experiments with explicit initial and continuation seeds.

The implementation is split into public Go packages and internal numerical components:

- `config`: strict, explicit request schema and validation;
- `numerics`: probability utilities, canonical sparse/dense transport, batched contractions, and reusable tridiagonal factorizations;
- `lifted`: the six nested retained states, unsplit law, and conditional fast-absorption law;
- `trajectory`: single-path advancement from an existing lifted state and process RNG, with caller-defined observation and stopping;
- `ensemble`: lifted path ensembles, absorbing terminal categories, and uncertainty envelopes;
- `paired`: paired terminal experiments, path provenance, and selected state snapshots;
- `kinetic`: fixed-grid measure, moving-moment measure and finite-volume Fokker--Planck dynamics;
- `internal/movingmoment`: positive moving supports and bounded two-support moment compression;
- `kinetic/statistics`: requested-only online density observables;
- `internal/stopcontrol`: stopping decisions over representation-specific measured rates;
- `protocol`: recoverable JSONL batch transport;
- `command`: the shared run/batch command adapter;
- `cmd/smp-lifted`, `cmd/smp-kinetic`, and `cmd/smp-transfer`: thin executable adapters.

The Python package `smp_meso_bindings` builds and orchestrates the Go binary. It sends all parameter points in one JSONL stream, so a scan does not create a new process for every point.

`trajectory.Cursor` can extend an in-memory path from its current state and process RNG without repeating the current observation. It does not serialize checkpoints; restarting a stochastic path from its seed alone would replay the random stream rather than resume it.

## Retained-state ladder

All masses use a per-agent normalization. The six nested layers are:

| request value        | retained coordinates beyond `rho,E`                                                            | ambiguity removed from the preceding layer               |
| -------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `naive` / `rho_edge` | none; `C,S_zeta` are reconstructed workspaces, not transported state                           | none                                                     |
| `base` / `l0`        | transported powered score mass `S_zeta`, with candidate mass `C` reconstructed after transport | none                                                     |
| `wedge` / `l1`       | candidate-weighted centre-opinion wedge `W`                                                    | first-score/motif allocation                             |
| `histogram` / `l2`   | agent histogram `H_i(k,d,c)`                                                                   | discordant-followee/concordant-feed eligibility coupling |
| `candidate` / `l3`   | score/availability measure `Xi_ij(a,s)`                                                        | candidate availability--score coupling                   |
| `topology` / `l4`    | component-size marks and bridge-edge mass                                                      | coarse fast absorbing-network class                      |

This is an information-sufficiency ladder, not a claim that the final layer is an exact lumping of the microscopic Markov chain. Each retained coordinate is handled by its layer plan, while its rewiring-created higher hierarchy is relaxed toward an independently reconstructed target using the supplied closure rates. For the `wedge` and `histogram` layers, rewiring updates `S_zeta` from the resolved first moment in `W`: the projection is exact at `zeta=1`, while higher powers preserve the pre-rewiring conditional shape factor `S_zeta / S_1^zeta`. Candidate and topology states instead project `C`, `S_zeta`, and the first moment of `W` from the richer `Xi` coordinate.

Layer-dependent work is resolved once per simulated path by a cumulative layer plan. Each successive plan inherits its predecessor and replaces only the newly refined numerical stages, so plan definitions do not repeat and the time-critical kernels contain no per-coordinate layer checks.

The request also selects `fast_slow.mode`. `unsplit` applies the ordinary synchronous generator. `conditional_absorption` is activated only when `rewiring_rate / influence` reaches the explicit `ratio_threshold`; at fixed `rho` it repeatedly samples rewiring until the conditional intensity vanishes or an explicit safety rule fires, and then takes one opinion step. This is a sampled non-ergodic absorbing-class projection, not a stationary average over a presumed unique fast invariant distribution. Below threshold it calls the unsplit step exactly, including the same random stream.

The reported point estimate is the empirical probability vector in the order `[k1,k2,k3,k4plus,censored]`. The interval result contains two distinct widths:

- `closure_width`: envelope over sampled unresolved closure profiles;
- `width`: the closure envelope enlarged by Wilson Monte Carlo bounds.

The closure envelope is a finite sensitivity audit over the requested profiles, not a certified optimum over a continuous ambiguity set. Wilson bounds use the requested confidence level separately for each scenario and terminal category; they are marginal bounds, without a simultaneous or multiple-comparison correction. Results include every sampled closure profile and its probability vector so downstream audits can reconstruct the envelope.

Terminal categories use the same atomic-measure component functional as the microscopic `smp-batch` runtime and Python analysis. Occupied bins are joined when their gap is at most the dynamics tolerance; every component must also have diameter at most that tolerance before the state is absorbed. Components below `major_cluster_mass` remain in `k_all` but not `k_major`. Comparisons within `terminal_position_resolution` or `terminal_mass_resolution` of a threshold are `grid_ambiguous` and remain censored. The two resolution fields are required request provenance; use `(opinion_max-opinion_min)/opinion_bins` and `1/population` for the standard uniform-bin finite-population protocol. The paper protocol uses `major_cluster_mass=0.02`; older `0.002` artifacts belong to a legacy classifier protocol and are not silently reinterpreted.

## Extended-HK experiment integration

The explicit `measure_moving` method is documented in [kinetic/MOVING.md](kinetic/MOVING.md). The existing `measure` default is unchanged. Both representations share execution scheduling, stopping decisions, numerical primitives and online statistics while retaining their own probability and compression policies.

This repository owns the public mesoscopic Go solvers and the `smp_meso_bindings` request/launcher package. The theory experiments use the `measure` update through `bin/smp-kinetic`; their Go adapters link the public `kinetic` and `protocol` packages directly.

[extended-hk-model](https://github.com/billstark001/extended-hk-model) owns the paper's parameter designs, generation orchestration, fitting, analysis and figures. Its complementary runtime is [social-media-models](https://github.com/billstark001/social-media-models). Keep all three checkouts separate. Neither runtime needs to import the model experiment repository or the paper checkout to build.

For sibling checkouts, run from `extended-hk-model`:

```sh
python -m pip install -e . -e ../social-media-models -e ../social-media-mesoscopic-models
```

Use the command-build instructions below for the executables. Configure `EHK_MICRO_SOURCE_DIR`, `EHK_MESO_SOURCE_DIR` and `EHK_KINETIC_BINARY` in the model repository's ignored `.env`; `SMP_BINARY_PATH` and `SMP_PROBE_BINARY` select the microscopic command products. The model's experiment build commands create Go module replacements and binaries in its ignored `outputs/` tree, linking the actual runtime sources without copying solvers. The model uses one shared experiment adapter for validation, conditional ensembles and matched population studies. Its active `python -m experiments.paper_theory run` command builds verified executables and runs the main/main_smoke plan; `resume` restores the original bound executables. Study orchestration remains in the model repository; this runtime remains independent.

See the model's [complete installation and output/data-link guide](https://github.com/billstark001/extended-hk-model/blob/main/docs/runtime-dependencies.md) and [paper-code migration guide](https://github.com/billstark001/extended-hk-model/blob/main/experiments/paper_theory/MIGRATION.md). Large raw datasets remain external and generated products remain ignored. CAS 2026 is a literature citation in the theory workflow, not an input dataset or a required replay of the conference simulation.

## Build

The dependency-free build uses the native Go contraction loops:

```sh
go build -o bin/smp-lifted ./cmd/smp-lifted
go build -o bin/smp-kinetic ./cmd/smp-kinetic
go build -o bin/smp-transfer ./cmd/smp-transfer
go test ./...
```

The repository Makefile provides the same default workflow and keeps all three binaries under `bin/`:

```sh
make build
make test
make install-python
make test-python
```

Set `GO_TAGS=accelerate` or `GO_TAGS=openblas` on `make build`, `make test`, or `make benchmark` to select an optional numerical backend.

On macOS, Accelerate is optional:

```sh
go build -tags accelerate -o bin/smp-lifted ./cmd/smp-lifted
go build -tags accelerate -o bin/smp-kinetic ./cmd/smp-kinetic
go build -tags accelerate -o bin/smp-transfer ./cmd/smp-transfer
go test -tags accelerate ./...
```

OpenBLAS is also optional. With Homebrew, the Python build helper discovers its prefix; a direct Go build can instead provide the usual CGO include and linker flags:

```sh
OPENBLAS_PREFIX="$(brew --prefix openblas)"
CGO_CFLAGS="-I${OPENBLAS_PREFIX}/include" \
CGO_LDFLAGS="-L${OPENBLAS_PREFIX}/lib -lopenblas" \
go build -tags openblas -o bin/smp-lifted ./cmd/smp-lifted
go build -tags openblas -o bin/smp-kinetic ./cmd/smp-kinetic
```

The `openblas` and `accelerate` tags are mutually exclusive. They select native BLAS for dense contractions and native LAPACK for reusable tridiagonal factorizations and batched solves. Sparse transition kernels remain sparse when their density is at most 25%; denser operators use BLAS. Both representations are built from the same pruned, row-normalized transition, so backend selection does not change the model or random streams, although floating-point reduction order can change last-bit results.

## Resource limits

All solvers validate dimension products before allocating and reject requests whose conservatively estimated concurrent working set exceeds the request's byte budget. The default remains **512 MiB (536870912 bytes)**. An optional top-level `max_request_working_set_bytes` integer raises or lowers that limit for one kinetic, lifted, or transfer request:

```python
request["max_request_working_set_bytes"] = 1073741824  # 1 GiB, in bytes
```

The field works in existing `run` inline/standard-input/`@file` requests, JSONL `batch` requests, and all Python request-mapping runners. `make_transfer_request` preserves it when converting a lifted request. Omission selects the default; an explicitly supplied JSON value must be a positive signed 64-bit integer (1 through 9223372036854775807). Zero, negative, null, fractional, and out-of-range values are rejected. In the Go API, the request field has type `numerics.WorkingSetBudget`; its zero value selects the default. Budgets are copied with individual requests, so raising one does not alter subsequent or concurrent requests. There is no extra upper cap on the working-set setting, and checked dimension products/sums still reject integer overflow even with a larger budget. This is an allocation estimate, not an operating-system RSS limit or a reservation of available memory.

Each `base64+zlib+f64le` field has a separate wire-format limit of 512 MiB after decompression; changing the request working-set budget does not change that per-array limit. Its decoded byte count must exactly match its declared shape. Resource validation failures remain recoverable request errors in JSONL batch mode rather than process-wide failures.

Transfer requests also budget retained path results and selected snapshot histories across all seeds and variants, including compression workspace. Large scans should be split into JSONL requests rather than collecting every path in one response. `workers` limits concurrent paths within a request; Python `processes` limits concurrent requests, so their product controls concurrency.

## Lifted request

No model or numerical parameter is defaulted. Even parameters irrelevant to a selected recommender must be present; this makes saved requests complete and auditable. A request has this shape:

```json
{
  "request_id": "example",
  "layer": "candidate",
  "population": 500,
  "opinion_bins": 15,
  "out_degree": 15,
  "recommendation_count": 10,
  "max_steps": 20000,
  "paths": 40,
  "interval_paths": 40,
  "ambiguity_samples": 11,
  "confidence_level": 0.95,
  "workers": 8,
  "seed": 20260818,
  "major_cluster_mass": 0.02,
  "terminal_position_resolution": 0.13333333333333333,
  "terminal_mass_resolution": 0.002,
  "dynamics": {
    "type": "hk",
    "tolerance": 0.45,
    "influence": 0.046415888336127795,
    "rewiring_rate": 0.046415888336127795
  },
  "recommender": {
    "type": "structure_random",
    "steepness": 4.0,
    "random_ratio": 0.0,
    "opinion_tolerance": 0.4,
    "noise_std": 0.1,
    "noise_quadrature_points": 9
  },
  "initial": {
    "type": "uniform",
    "opinion_min": -1.0,
    "opinion_max": 1.0,
    "probabilities": []
  },
  "resolution": {
    "score_max": 45,
    "availability_bins": 11,
    "component_size_bins": 12,
    "opinion_quadrature_points": 7,
    "opinion_quadrature_rule": "unit_variance_quantile"
  },
  "closure": {
    "motif_relaxation": 0.25,
    "histogram_relaxation": 0.25,
    "candidate_relaxation": 0.25,
    "topology_relaxation": 0.25
  },
  "fast_slow": {
    "mode": "unsplit",
    "ratio_threshold": 10.0,
    "max_substeps": 400,
    "zero_event_batches": 8,
    "residual_tolerance": 1e-12,
    "zero_event_residual": 0.25
  },
  "ambiguity": {
    "eligibility_correlation_radius": 0.75,
    "score_availability_radius": 0.75,
    "motif_persistence_radius": 0.75,
    "bridge_bias_radius": 0.75,
    "component_mix_radius": 0.75
  }
}
```

Supported `dynamics.type` values are `hk` and `deffuant`. Supported `recommender.type` values are `random`, `opinion_random`, and `structure_random`; both weighted recommenders use `steepness`. Supported opinion quadrature rules are `unit_variance_quantile` and `gauss_hermite`. Both use centered nodes with unit weighted variance before linear deposition; a one-point rule is deterministic. The first rule uses equal-weight midpoint normal quantiles, while the second uses transformed Gauss--Hermite nodes and nonuniform weights. Lifted and kinetic requests use the same rules and implementation. `noise_std` and `noise_quadrature_points` affect `opinion_random`. They are explicit but inert for `random` and `structure_random`, matching the microscopic weighted StructureRandom implementation, which samples from unperturbed raw common-neighbour counts. OpinionRandom noise is integrated by deterministic normal quadrature; retaining the realised microscopic noisy weight matrix would require an additional state coordinate.

Supported `fast_slow.mode` values are `unsplit` and `conditional_absorption`. All stopping controls are required even for `unsplit`, keeping saved requests complete. Point diagnostics report applied paths, fast substeps, fast rewiring events, safety-cap hits, and final residual conditional intensity.

Run one JSON object or a batch of newline-delimited objects. The quiet form keeps stdout as result-only JSON/JSONL:

```sh
bin/smp-lifted run @request.json
bin/smp-lifted batch < requests.jsonl > responses.jsonl
```

A malformed item in batch mode yields an error response for that line and does not abort subsequent items.

Progress is opt-in and always goes to stderr. `human` is suitable for a terminal; `jsonl` is stable machine-readable telemetry. A positive heartbeat interval additionally reports paths that have not yet terminated:

```sh
bin/smp-lifted run --progress human --progress-step-interval 1000 @request.json
bin/smp-kinetic batch --progress jsonl --progress-step-interval 1000 \
  < requests.jsonl > responses.jsonl 2> progress.jsonl
```

Events identify the request and batch line, point/interval stage, interval scenario, completed paths, last terminal category, elapsed time, and periodic within-path step. Enabling telemetry does not change random streams.

## Transfer-operator experiments

`smp-transfer` promotes the shared-state deterministic experiment into a standalone, supported runtime. It uses the same `naive`/`base` layer names and aliases as `smp-lifted`; a separate `evolution` selects `deterministic` or `stochastic`. There are no numbered experiment-route names in the API.

| layer   | evolution       | structural score                   | state advancement            |
| ------- | --------------- | ---------------------------------- | ---------------------------- |
| `naive` | `deterministic` | reconstructed from `rho,E`         | continuous-mass plug-in mean |
| `base`  | `deterministic` | transported and candidate-rescaled | continuous-mass plug-in mean |
| `naive` | `stochastic`    | reconstructed from `rho,E`         | original unsplit lifted step |
| `base`  | `stochastic`    | transported and candidate-rescaled | original unsplit lifted step |

This runner supports HK and Deffuant, all three lifted recommenders and both normal quadrature rules. It uses the zero closure profile and the unsplit law. Higher retained layers, ambiguity envelopes and conditional fast absorption remain available through `smp-lifted`; they are not accepted experiment options. The lifted and kinetic request schemas and random streams are unchanged.

### Deterministic update

Both evolutions construct the same finite-exposure node kernel `T`, including concordant binomial counts, conditional opinion variance and finite-candidate corrections. Deterministic evolution replaces coarse draws with mass updates:

```text
a_i = min(rho_i * q * eligibility_i, discordant_edge_mass_i)
E_rewired_ij = E_ij + a_i * (gain_ij - loss_ij)
rho_next = rho T
E_next = row_normalize(T^T E_rewired T, out_degree * rho_next)
```

`T` is computed at the old state, before rewiring. The `base` layer also uses

```text
theta = motif_relaxation * (1 - (1 - global_edge_change)^2)
S_rewired = (1 - theta) S + theta S_independent(rho, E_rewired)
S_transport = T^T S_rewired T
C_transport = T^T C_old T
C_next = reconstruct_candidates(rho_next, E_next)
S_next = S_transport * C_next / C_transport
```

The final expression is entrywise; a numerically zero denominator sets that score entry to zero. `naive` instead reconstructs `S_next` directly. Candidate mass is algebraic in both layers. Only StructureRandom reads the score, so Random/OpinionRandom provide exact paired controls for score-memory ablation.

This is a deterministic nonlinear state map, whose push-forward of an initial ensemble defines the transfer-operator experiment; no additional Ulam state partition is needed. It retains finite-exposure opinion dispersion and is not the historical drift-only PDE. It is also not the full conditional mean of the stochastic step: random reclassification covariances, discrete caps, and nonlinear score/normalization operations do not commute with expectation. The implementation lives in [lifted/deterministic.go](lifted/deterministic.go).

### Explicit request and paired seeds

[examples/transfer.json](examples/transfer.json) is a complete runnable request:

```sh
make build-transfer
bin/smp-transfer run @examples/transfer.json
bin/smp-transfer batch --progress jsonl --progress-step-interval 1000 \
  < requests.jsonl > responses.jsonl 2> progress.jsonl
```

Every field in the example is required, including false snapshot switches and empty encoded arrays. Unknown, missing and null fields are rejected, including inside seed and variant records. Physical parameters use the lifted names and validation. The reduced `resolution` block contains `score_max`, `opinion_quadrature_points`, and `opinion_quadrature_rule`; `closure` contains only `motif_relaxation`. There is no hidden conversion of terminal margins when `opinion_bins` changes: the caller must set both resolution fields explicitly.

The experiment-specific fields are:

```json
"variants": [
  {"layer": "naive", "evolution": "deterministic"},
  {"layer": "base", "evolution": "deterministic"},
  {"layer": "naive", "evolution": "stochastic"},
  {"layer": "base", "evolution": "stochastic"}
],
"seeds": [
  {"replicate": 0, "init_seed": 202610630000, "process_seed": 203510630000},
  {"replicate": 1, "init_seed": 202610630001, "process_seed": 203510630001}
]
```

Each seed record runs every selected variant. `replicate` is a unique, nonnegative pairing identifier; it does not seed a random stream. Both seeds are explicit uint64 JSON integers, including values above `2^53`; they are never encoded as float64 arrays. Initialization uses PCG `(s, s XOR 0xcafe)`; stochastic continuation uses a separate PCG `(p, p XOR 0xbeef)`. Deterministic evolution never consumes the continuation stream. A SHA-256 hash of the initial `[rho, edge, candidate, score]` JSON masses is returned for every path. The axis and model request must also match when interpreting hashes across requests.

To extend a fixed coarse initial state, repeat `init_seed`, use new `process_seed` values and unique replicate identifiers. To extend an initial ensemble, append new explicit seed records. Request IDs, worker counts, variant order and progress reporting do not enter the random streams. Reusing seeds across different grids does **not** project a common microscopic graph onto those grids: the multinomial initial state law changes with the grid.

### Path output and terminal semantics

Responses use the shared `{request_id, result}` / `{request_id, error}` envelope. Errors abort that request and are never scored as scientific censoring; batch mode continues to the next request. Successful output contains:

- `axis`: encoded opinion centres;
- `paths`: seed-major, variant-minor records in request order, irrespective of worker completion order; layer aliases are canonicalized;
- per-path `layer`, `evolution`, both seeds, `replicate`, `initial_hash`, `category`, `status`, `steps`, elapsed time and maximum node/edge-row residuals;
- `final_primary`: the full shared terminal classifier at the stopping state;
- `point_hit`: first zero-margin absorption `{step, category}`, or null;
- `final_point`: the zero-margin classifier at the final primary stopping state, which need not agree with the earlier `point_hit`;
- `summaries`: per-variant primary and first-hit counts/probabilities in the category order `[k1,k2,k3,k4plus,censored]`, plus mean steps;
- `diagnostics`: numerical backend, seed scheme and total elapsed time.

The primary criterion uses the supplied position/mass margins and stops at absorption, including at step zero; `max_steps` is the hard horizon. The diagnostic removes only the two margins. Both use occupied mass `0.5/population` and the requested `major_cluster_mass`. A diagnostic first hit does not stop the path and is not asserted to be invariant under the numerical closure. Paths unresolved by the primary criterion at the horizon remain censored.

`snapshots.record_steps` is a strictly increasing encoded vector of integer steps between zero and `max_steps`. At reached requested steps the response records `steps`, `score_sum` and `change` (maximum absolute one-step rho change). Independent `rho`, `edge`, `candidate`, and `score` switches select state histories. `final_rho`, `final_edge`, `final_candidate`, and `final_score` select only the actual stopping state and do not allocate their histories. History arrays have shape `(reached_steps, B)` or `(reached_steps, B, B)`; final arrays have shape `(B,)` or `(B, B)`. No unreached snapshots are invented. All these arrays and the initial categorical probabilities use the shared `base64+zlib+f64le` protocol. Empty `record_steps` disables history copies.

### Python transfer interface

```python
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from smp_meso_bindings import (
    build_binary, compare_transfer_variants,
    run_transfer, run_transfer_batch_parallel,
)

binary = build_binary(command_name="transfer", backend="purego")
request = json.loads(Path("examples/transfer.json").read_text())
# Bindings accept NumPy arrays or already encoded payloads without mutating input.
request["snapshots"]["record_steps"] = np.array([0, 50, 200, 1000, 2000])
response = run_transfer(binary, request)
comparison = compare_transfer_variants(
    response, ("naive", "deterministic"), ("base", "deterministic"),
    criterion="primary",  # also "point_hit" or "final_point"
)
print(comparison["total_variation"], comparison["disagreement"])
rho = response["result"]["paths"][0]["snapshots"]["final_rho"]  # NumPy (B,)

fine = deepcopy(request)
fine["request_id"] = "structure-comparison-fine"
fine["opinion_bins"] = 21
fine["terminal_position_resolution"] = 2 / 21
fine["terminal_mass_resolution"] = 1 / fine["population"]
responses = run_transfer_batch_parallel(binary, [request, fine], processes=2)
```

`run_transfer_batch` reuses one Go process. The parallel variant uses the same dynamic scheduler, ordered responses, `check`, `environment`, and progress callback options as the existing bindings. With `check=False`, failed items remain error envelopes while successful arrays are still decoded.

To derive an experiment from an existing lifted request, use `make_transfer_request(lifted_request, variants=..., seeds=..., snapshots=...)`. It copies shared physics and terminal controls, retaining only the relevant resolution and motif fields. The old layer, ensemble seed/counts, ambiguity and fast-slow controls explicitly do not carry over; no model values are defaulted. Neither this conversion nor execution mutates the caller's inputs.

`compare_transfer_variants` checks replicate pairing and initial hashes, then returns a category confusion matrix, disagreement rate, both marginal probability vectors and their TV distance. Similar marginal probabilities can hide many paired switches. These are descriptive comparisons, not equivalence tests or micro-reference accuracy scores. To score against a separately validated microscopic probability vector `p_micro` in the same category order:

```python
for summary in response["result"]["summaries"]:
    p = np.asarray(summary["primary"]["probabilities"])
    tv = 0.5 * np.abs(p - p_micro).sum()
```

Micro-reference generation, bootstrap sampling units and classifier matching remain explicit analysis choices. The runtime does not read a microscopic benchmark while predicting or calibrate to it. Conditional continuations with the same initial seed should not be treated as independent initial graphs.

### Transfer validation

`go test ./...` includes archived trajectory parity fixtures for all four layer/evolution combinations, node-mean sampling checks, conservation and repeatability, worker/progress invariance, seed separation, strict decoding, memory limits and step-zero absorption. The fixture records its source hash and is self-contained; production execution never imports an artifact tree. `make test-python` covers compressed arrays, request conversion, serial and parallel batches, recoverable errors, uint64 seeds and paired comparisons. Tests check numerical implementation, not grid convergence or scientific superiority of either evolution.

## Kinetic request

Kinetic requests select `dynamics.opinion_method` as either `measure` or `fokker_planck`. `measure` applies the complete nonlocal finite-exposure push-forward. `fokker_planck` derives drift and diffusion from the same finite-exposure first two moments and advances a conservative no-flux finite volume system. Initial categorical densities and every returned scalar series use `base64+zlib+f64le`; JSON numerical arrays are not part of the kinetic API. Only requested observables are evaluated, and full `rho`, `edge`, and wedge trajectories never cross the process boundary. Every response diagnostic also reports the maximum node-mass and fixed-degree row residual observed over all numerical steps. These are conservation audits, not a substitute for a grid-convergence estimate of an observable.

The scalar observables additionally include the bounded-confidence interaction energies

```text
W_ij  = 0.5 min((x_i-x_j)^2, epsilon^2)
U_rho = 0.5 sum_ij W_ij rho_i rho_j
U_E   = sum_ij W_ij E_ij / out_degree.
```

They are selected with `observables.node_energy` and `observables.edge_energy`. Solver arrays are finite-volume masses, so these sums contain no extra grid-spacing factor. The energies are diagnostics of the adaptive dynamics, not asserted to be global Lyapunov functions.

When `observables.pathway` is enabled, the solver accumulates the signed trapezoidal line integral `H dP` at every numerical step and, by default, adds the terminal completion term `(1-P(T))*H(T)`. The optional boolean `observables.endpoint_complement` can be set to `false` to return the bare integral; omitting it or setting it to `true` includes the completion term. The chronological order and signed increments are preserved, without clipping. Only the final scalar is returned; no polarization or homophily history is retained solely for the pathway, and `record_every` affects other returned series but not the pathway value.

Selected state inspection is a separate opt-in interface. The required `snapshots` block contains binary-encoded `record_steps` plus independent `rho`, `edge`, `velocity`, `rewiring_flux`, `node_potential`, and `edge_potential` history switches, plus `final_rho`, `final_edge`, `final_node_potential`, and `final_edge_potential` switches. Returned snapshot fields use the same compressed binary encoding. The final-only fields do not retain their history, so terminal density comparisons do not force a large edge trajectory across the process boundary. When every history and final switch is false, `record_steps` has shape `0`; the solver creates no snapshot collector and performs no trajectory copies. This keeps scalar scans on the original allocation path while supporting reproducible field figures.

The history switches `node_potential` and `edge_potential` return

```text
Phi_rho_i = sum_j W_ij rho_j
Phi_E_i   = sum_j W_ij E_ij / sum_j E_ij.
```

`Phi_E_i` is encoded as `NaN` for an empty source row. Potential histories are computed only at `snapshots.record_steps`; requesting scalar energies does not retain either state field.

### Kinetic stopping

`steps` is always the hard safety ceiling. The required `stopping` block chooses `fixed_steps`, `state`, `energy`, `state_and_energy`, or `state_or_energy`. Adaptive modes compare checkpoints separated by `check_every` steps. The state criterion is

```text
max(||Delta rho||_1, ||Delta E||_1/out_degree) / elapsed_steps
    <= state_l1_tolerance,
```

and the energy criterion requires both energy rates to be below

```text
energy_absolute_tolerance
    + energy_relative_tolerance * max(|previous|, |current|).
```

A criterion must remain satisfied for `patience_steps` after `minimum_steps`. Diagnostics report `executed_steps`, `stop_reason`, `converged`, the final checkpoint rates, and the accumulated stable steps. If adaptive stopping fires before a requested snapshot time, the response contains the reached prefix; all `final_*` fields still refer to the actual stopping state. A fixed run uses:

```json
"stopping": {
  "mode": "fixed_steps",
  "minimum_steps": 0,
  "check_every": 1,
  "patience_steps": 1,
  "state_l1_tolerance": 0.0,
  "energy_absolute_tolerance": 0.0,
  "energy_relative_tolerance": 0.0
}
```

### Frozen drift-landscape semantics

The snapshot `velocity` is the actual finite-exposure first-moment drift. For HK it includes the no-update event and has the coefficient-bearing convention

```text
v(x,t) = influence * E[1_{C>0} S/C].
```

It is deliberately not the historical ratio-of-expectations closure `influence * E[S] / E[C]`, which conditions away the probability of seeing no concordant item. Downstream landscape analysis removes the update coefficient, defines `F = velocity / influence`, reconstructs `V` from `F = -dV/dx`, and defines a drift barrier between an unstable zero `x_s` and an adjacent stable zero `x_w` by

```text
Delta V_drift = V(x_s) - V(x_w) = integral_[x_s,x_w] F(x) dx.
```

This definition is frozen for comparisons between `measure` and `fokker_planck`. It is a coefficient-free effective drift diagnostic, not a general escape or quasipotential: the measure operator is nonlocal, and the Fokker--Planck operator also contains spatially varying endogenous diffusion. The solver therefore returns the requested drift field but does not report a scalar barrier. Analysis code must identify the relevant stable/unstable pair; `max(V)-min(V)` is equivalent only in special symmetric two-well cases. Cells with negligible `rho` describe an explicitly counterfactual drift extension and should be reported as low-support when a barrier passes through them.

Kinetic `structure_random_l0` powers the pair-level overlap proxy. The distinct `structure_random_l1` path transports four directional wedge channels, converts their score mass to a finite-population common-neighbor mean, and uses the capped Poisson moment `E[min(C, score_max)^steepness]`. Thus `steepness=1` recovers the transported first score moment, while larger steepness values use an explicit distributional closure instead of taking a power of that mean.

## Python orchestration

Install from the repository, including editable installation:

```sh
python -m pip install -e .
smp-mesoscopic-build --command lifted --backend purego
smp-mesoscopic-build --command kinetic --backend accelerate
```

Then reuse one Go process for a list of requests:

```python
from smp_meso_bindings import (
    build_binary,
    print_progress,
    run_kinetic_batch,
    run_lifted_batch_parallel,
)

kinetic_binary = build_binary(command_name="kinetic", backend="accelerate")
responses = run_kinetic_batch(
    kinetic_binary,
    requests,
    progress=print_progress,
    progress_step_interval=1000,
)

# Four long-lived Go batch processes with dynamic request scheduling;
# response order remains input order.
# Set each request's explicit workers value with the total CPU budget in mind.
lifted_binary = build_binary(command_name="lifted", backend="accelerate")
responses = run_lifted_batch_parallel(
    lifted_binary,
    requests,
    4,
    progress=print_progress,
    progress_step_interval=1000,
)
```

The corresponding runner's `check=False` returns both successful and error responses; the default raises `BatchExecutionError` after collecting the complete batch. Each `*_batch` function is the clean single-process execution path. The parallel orchestrator uses Python threads only to supervise independent Go processes; the numerical work remains in Go. A free process pulls the next parameter point from a shared queue, avoiding the long tail of a static partition when hitting times differ strongly. Budget approximately `processes × request.workers` runnable paths to avoid oversubscription.
