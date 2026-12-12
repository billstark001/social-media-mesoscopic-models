package numerics

import (
	"math"
	"math/rand/v2"
	"runtime/debug"
	"testing"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/blas/gonum"
)

func TestSparseGramRequiresKnownUnmodifiedDependency(t *testing.T) {
	module := func(version string, replacement *debug.Module) *debug.BuildInfo {
		return &debug.BuildInfo{Deps: []*debug.Module{{Path: "gonum.org/v1/gonum", Version: version, Sum: sparseGramGonumSum, Replace: replacement}}}
	}
	missingSum, wrongSum := module("v0.15.1", nil), module("v0.15.1", nil)
	missingSum.Deps[0].Sum, wrongSum.Deps[0].Sum = "", "unknown"
	for name, info := range map[string]*debug.BuildInfo{
		"unknown": nil, "missing": {}, "other_version": module("v0.15.2", nil),
		"development": module("(devel)", nil), "replacement": module("v0.15.1", &debug.Module{Path: "local/gonum"}),
		"missing_checksum": missingSum, "unknown_checksum": wrongSum,
	} {
		if supportedSparseGramBuild(info) {
			t.Fatalf("%s enabled a reduction tied to another implementation", name)
		}
	}
	if !supportedSparseGramBuild(module("v0.15.1", nil)) {
		t.Fatal("supported dependency was not recognized")
	}
}

func TestSparseGramRetainsSelectedGonumBitsAcrossBlockBoundaries(t *testing.T) {
	previous, enabled := blas64.Implementation(), sparseGramPinnedVersion
	blas64.Use(gonum.Implementation{})
	sparseGramPinnedVersion = true
	defer func() { blas64.Use(previous); sparseGramPinnedVersion = enabled }()
	random := rand.New(rand.NewPCG(123, 456))
	compared := 0
	for _, n := range []int{1, 2, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 162, 482} {
		for _, columns := range []int{1, 7, 31, 63, 64, 65, 127, 128, 129, 241, 257} {
			for _, active := range []int{0, 1, 2, min(17, n), n / 3, n} {
				if active > n {
					continue
				}
				rows, want, got := make([]float64, n*columns+3), make([]float64, n*n+3), make([]float64, n*n+3)
				for i := 0; i < active; i++ {
					row := i * n / active
					for j := 0; j < columns; j++ {
						value := math.Ldexp(random.Float64(), -random.IntN(1070))
						if (i+j)%13 == 0 {
							value = math.Copysign(0, -1)
						}
						rows[row*columns+j] = value
					}
				}
				for i := range got {
					want[i], got[i] = 123, 123
				}
				RowGram(want, rows, n, columns)
				SparseRowGram(got, rows, n, columns)
				for index, value := range want {
					if math.Float64bits(value) != math.Float64bits(got[index]) {
						t.Fatalf("n%d columns%d active%d index%d changed: %x != %x", n, columns, active, index, math.Float64bits(value), math.Float64bits(got[index]))
					}
				}
				compared++
			}
		}
	}
	t.Logf("compared %d valid matrix shapes/sparsities bit for bit", compared)
}

type sparseGramObserver struct {
	gonum.Implementation
	calls *int
}

func (g sparseGramObserver) Dgemm(a, b blas.Transpose, m, n, k int, alpha float64, x []float64, ldx int, y []float64, ldy int, beta float64, z []float64, ldz int) {
	(*g.calls)++
	g.Implementation.Dgemm(a, b, m, n, k, alpha, x, ldx, y, ldy, beta, z, ldz)
}

func TestSparseGramPreservesExtremeValuesAndSelectedBackendFallbacks(t *testing.T) {
	previous, enabled := blas64.Implementation(), sparseGramPinnedVersion
	defer func() { blas64.Use(previous); sparseGramPinnedVersion = enabled }()
	const n, columns = 65, 71
	blas64.Use(gonum.Implementation{})
	sparseGramPinnedVersion = true
	for _, value := range []float64{-1, -math.SmallestNonzeroFloat64, math.NaN(), math.Float64frombits(0x7ff0000000000001), math.Inf(1), math.Inf(-1), math.MaxFloat64, math.SmallestNonzeroFloat64, 1e300} {
		rows, want, got := make([]float64, n*columns), make([]float64, n*n), make([]float64, n*n)
		rows[0] = value
		RowGram(want, rows, n, columns)
		SparseRowGram(got, rows, n, columns)
		for i, before := range want {
			if math.Float64bits(before) != math.Float64bits(got[i]) {
				t.Fatalf("invalid-input fallback changed index%d value%x", i, math.Float64bits(value))
			}
		}
	}
	// Use can replace a previously eligible implementation between calls.
	SparseRowGram(make([]float64, n*n), make([]float64, n*columns), n, columns)
	calls := 0
	blas64.Use(sparseGramObserver{calls: &calls})
	SparseRowGram(make([]float64, n*n), make([]float64, n*columns), n, columns)
	if calls != 1 {
		t.Fatalf("a selected BLAS wrapper was bypassed: calls%d", calls)
	}
}
