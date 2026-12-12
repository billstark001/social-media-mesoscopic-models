package numerics

import (
	"math"
	"runtime/debug"

	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/blas/gonum"
)

// This is checked once, rather than assuming a future dependency upgrade or a
// local module replacement retains Gonum's internal matrix reduction tree.
const sparseGramGonumSum = "h1:FNy7N6OUZVUaWG9pTiD+jlhdQ3lMP+/LcTpJ6+a8sQ0="

var sparseGramPinnedVersion = func() bool {
	info, ok := debug.ReadBuildInfo()
	return ok && supportedSparseGramBuild(info)
}()

func supportedSparseGramBuild(info *debug.BuildInfo) bool {
	if info == nil {
		return false
	}
	for _, module := range info.Deps {
		if module != nil && module.Path == "gonum.org/v1/gonum" {
			return module.Version == "v0.15.1" && module.Sum == sparseGramGonumSum && module.Replace == nil
		}
	}
	return false
}

// SparseRowGram computes the same selected-BLAS arithmetic as RowGram while
// omitting exactly zero rows when a verified sparse execution is available.
// That execution is specific to unmodified Gonum v0.15.1. Unknown versions,
// missing/unknown checksums, replacements, other BLAS implementations, dense matrices,
// and negative/nonfinite inputs retain the ordinary RowGram implementation.
// Input and output must not overlap; extra output suffix elements are retained.
func SparseRowGram(dst, rows []float64, rowCount, columnCount int) {
	if sparseGramPinnedVersion && sparseGonumRowGram(dst, rows, rowCount, columnCount) {
		return
	}
	RowGram(dst, rows, rowCount, columnCount)
}

func sparseGonumRowGram(dst, rows []float64, rowCount, columnCount int) bool {
	// Recheck the selected implementation on every call: applications can use
	// blas64.Use after package initialization, including a stateful wrapper.
	implementation, ok := blas64.Implementation().(gonum.Implementation)
	if !ok || rowCount <= 0 || columnCount <= 0 || rowCount > len(rows)/columnCount || rowCount > len(dst)/rowCount {
		return false
	}
	var localIndices [64]int
	active := localIndices[:0]
	limit := max(1, rowCount/2)
	for row := 0; row < rowCount; row++ {
		live := false
		for _, value := range rows[row*columnCount : (row+1)*columnCount] {
			if value != 0 {
				if math.Float64bits(value) >= 0x7ff0000000000000 {
					return false
				}
				live = true
			}
		}
		if live {
			if len(active) == cap(active) {
				expanded := make([]int, len(active), limit)
				copy(expanded, active)
				active = expanded
			}
			active = append(active, row)
			if len(active) >= limit {
				return false
			}
		}
	}
	clear(dst[:rowCount*rowCount])
	block := columnCount
	if rowCount > 64 {
		block = 64
	}
	// Gonum v0.15.1 blas/gonum/dgemm.go uses dgemmSerialNotTrans and
	// DotUnitary. Once ceil(rowCount/64)^2 >=4, dgemmParallel adds separate
	// 64-wide K-block dots in ascending order. Ddot with unit strides calls
	// the identical DotUnitary kernel. Retaining those blocks is necessary:
	// compacting the active rows and calling a smaller Gemm changes its sum.
	for _, row := range active {
		for _, column := range active {
			value := 0.
			for first := 0; first < columnCount; first += block {
				last := min(first+block, columnCount)
				value += implementation.Ddot(last-first,
					rows[row*columnCount+first:row*columnCount+last], 1,
					rows[column*columnCount+first:column*columnCount+last], 1)
			}
			dst[row*rowCount+column] = value
		}
	}
	return true
}
