package numerics

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas64"
)

func TestRowGramRetainsSelectedBLASArithmetic(t *testing.T) {
	for _, rows := range []int{1, 3, 8} {
		for _, columns := range []int{1, 5, 7} {
			input := make([]float64, rows*columns)
			for i := range input {
				input[i] = float64((i*7)%11) / 13
			}
			input[0] = math.SmallestNonzeroFloat64
			want, got := make([]float64, rows*rows), make([]float64, rows*rows)
			a := blas64.General{Rows: rows, Cols: columns, Stride: columns, Data: input}
			c := blas64.General{Rows: rows, Cols: rows, Stride: rows, Data: want}
			blas64.Gemm(blas.NoTrans, blas.Trans, 1, a, a, 0, c)
			RowGram(got, input, rows, columns)
			for i, x := range want {
				if math.Float64bits(x) != math.Float64bits(got[i]) {
					t.Fatalf("%dx%d Gram[%d] changed", rows, columns, i)
				}
			}
		}
	}
}
