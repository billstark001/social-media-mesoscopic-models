package numerics

import (
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas64"
)

// RowGram computes rows*rows^T for a row-major rowCount by columnCount
// matrix. It uses the process-wide BLAS implementation selected at package
// initialization, including Gonum's native implementation in pure Go builds.
// Inputs and output must not overlap. No probability policy is applied.
func RowGram(dst, rows []float64, rowCount, columnCount int) {
	input := blas64.General{Rows: rowCount, Cols: columnCount, Stride: columnCount, Data: rows}
	output := blas64.General{Rows: rowCount, Cols: rowCount, Stride: rowCount, Data: dst}
	blas64.Gemm(blas.NoTrans, blas.Trans, 1, input, input, 0, output)
}
