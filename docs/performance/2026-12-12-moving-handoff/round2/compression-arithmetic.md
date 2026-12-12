# Compression arithmetic experiments, round 2

The accepted round-one source was copied to `moments-round1-reference.go` before these experiments. `compression_arithmetic_reference_test.go` retains that compressor and its original `positiveProductParts` implementation. It uses the current exact stable ordering helper on both sides, so these microbenchmarks isolate arithmetic rather than the separate sorting change.

## Production arithmetic changes

- `AddNonnegative` evaluates the same Neumaier correction as `Add`, omitting the two absolute values when all leaves and the running sum are nonnegative.
- An already representable one/two-position measure does not evaluate the identically zero opposite probability and projection-residual leaves. The remaining probability leaves retain the stable position-group/source order. At extreme positions that could make a discarded `0*Inf` produce NaN, the general path remains active.
- With one position, the input-probability accumulator is the lower-output accumulator: the two have identical input leaves and order.
- With one position, the raw centered second-moment leaves are accumulated during scaling in their original order, including zero-weight records. The subsequent centered-variance pass is dead because the exact variance is zero; it is omitted. A separate outer branch leaves the generic scaling loop unchanged.
- A singleton exact-position group uses its scaled mass directly; adding that nonnegative value to a fresh zero compensated sum and evaluating it gives exactly the same value.
- For normal binary64 factors, `positiveProductParts` extracts exactly the fractions/exponents returned by `math.Frexp`. Subnormal/nonfinite factors retain the library path.

The product conversion is checked against `math.Frexp` for 100,000 arbitrary bit-pattern pairs and explicit zero/subnormal/normal/nonfinite values. Nonnegative compensated sums are checked against the general implementation after each of 262,144 random leaves, plus overflow/nonfinite leaves. The frozen compressor comparison checks every float bit, integer, slice length, nil slice and error string across 10,000 randomized fixtures under both cell/hull bounds (20,000 complete results).

`benchmark-compression-arithmetic-frexp-singleton.txt`, three samples per case, 8,192 packets:

| Actual positions | Round-one compressor median | Arithmetic candidate median | Ratio |
|---|---:|---:|---:|
| 1 | 289 us | 198 us | 1.46x |
| 2 | 400 us | 318 us | 1.26x |
| 8,192 | 866 us | 796 us | 1.09x |

This measurement precedes the one-position accumulator alias. It does not measure whole-solver acceleration.

## Rejected or unaccepted experiments

The cached last-source mass validation and combined finite tests had no reproducible advantage (mostly within one percent). They were removed from production. See `benchmark-compression-validation-cache.txt`.

An array of five sums per source, replacing five independent accumulator slices, passed 10,000 complete-result bit comparisons. It was about 1% slower with 64 sources and 4% faster with 512 sources for the generic case, with small single-position gains. That did not justify migrating three compression methods to a different accumulator interface. It remains artifact-only in `compression_aos_candidate_test.go` and `benchmark-compression-aos-prototype.txt`.

## 32-byte record prototype

The existing record has 24 bytes of `IncomingAtom`, an 8-byte scaled mass and 16 bytes of product mantissa/exponent. A prototype keeps only `IncomingAtom` and one mass field (32 bytes), storing the already computed absolute product during the first pass.

For products away from underflow/overflow, `Ldexp(absoluteProduct, -maximumExponent)` matches the original normalized-product rescaling. The first normal exponent binade is deliberately excluded. For example:

```
a = 2^-1022
b = nextafter(1, 0) = 1 - 2^-53
a*b rounds to 2^-1022
original normalized product = (1 - 2^-53) * 2^-1022
```

After scaling into a larger relative range, these weights differ by half a subnormal unit at the original absolute scale. Treating a rounded-up minimum normal product as a regular reversible product would change the result.

Zero/subnormal/first-binade/overflow products therefore retain their original mantissa/exponent. One variant recomputes them in the second pass; another stores them temporarily in the bin-exclusive `sortKeys`/`sortOrder` arena, whose sorting lifetime begins after all moment passes. True zero source/probability inputs explicitly become positive-zero scaled weights; positive products below the representable range remain positive relative weights. No positive packet is discarded.

The scratch variant passed 20,000 complete-result randomized comparisons, 338 explicit product-boundary/hull comparisons including signed-zero factors, and one million direct normal-product rescaling trials. The later variant recognizes batches with all-normal or all-exceptional products to avoid redundant per-record exponent tests.

**Decision: keep all 32-byte layout variants artifact-only.** The deterministic memory saving is 16 bytes per packet, but the measured speed benefit did not justify migrating the production record representation and its scratch lifetime. With the process pinned to logical CPU 2, GOMAXPROCS=1, warmed workspaces and alternating before/after timing blocks of at least 50 ms, actual initial HK packets gave a paired median ratio of 1.041 for B81 (11,679 records) and 1.015 for B241 (11,714 records). Their 10th/90th percentile ratios straddle 1. The saved late B241 bin was about 1.9% slower; an all-positive-underflow workload was neutral. Recomputing exceptional products instead of preserving them was about 28% slower on the all-underflow case.

See `benchmark-compression-compact-prototype.txt`, `compression-block-paired-pinned.txt` and `compression-compact-initial-pinned.txt`. The complete production record, sorting tests and request packet budget remain unchanged by this experiment.

## Endpoint-only quantile projection prototype

Almost every sorted group has a cutoff fraction exactly zero or one. For physical cells in `[-1,1]` and conditional probabilities at most one, a prototype evaluates the one active destination directly, preserving its multiplication order, and drops the opposite zero leaf. A split group and broader public-API inputs retain the general expression. This passed 20,000 complete-result bit comparisons. It was neutral at 8,192 records and about 9.6% faster at 65,536 records, so it also remains artifact-only.

## One-position pass fusion measurement

`compression_onepass_candidate_test.go` compared the pass fusion against the prior production compressor on 5,000 randomized one-position measures under both bounds, with zero-weight off-support records, signed zeros and extreme public-API intervals (10,000 complete-result bit comparisons plus edge cases). The production integration then passed the frozen round-one 20,000-result oracle and existing complete-output fingerprints.

`compression-block-paired-pinned.txt` records paired median speedups of 1.117 for 8,192 records and 1.109 for 65,536 records. This is the only additional production change selected after the first arithmetic group above. The block measurement was needed because sub-millisecond per-call `time.Now` measurements on this host sometimes returned zero; `compression-paired-pinned.txt` is retained as an invalid timing diagnostic and must not be used to claim a speedup. Long Go benchmark intervals and the later block timings avoid that quantization problem.

Reproduction uses the JSON Go overlays in this directory, for example:

```
go test -overlay <absolute-path>/overlay-compression-arithmetic.json ./internal/movingmoment -run '^TestRound2CompressionMatchesRound1Bits$' -count=1
go test -overlay <absolute-path>/overlay-compression-compact.json ./internal/movingmoment -run '^TestRound2Compact(ProductBoundaries|NormalRescaleBits|MatchesCurrentBits)$' -count=1
```
