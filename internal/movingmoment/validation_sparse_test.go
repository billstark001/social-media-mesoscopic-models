package movingmoment

import (
	"fmt"
	"math"
	"testing"
)

// The accepted round-one validator remains an independent error-order and
// reduction oracle for sparse-state execution changes.
func frozenSparseValidation(s *Solver) error {
	n := len(s.Mass)
	total := 0.
	badIncomingCol := n
	for i, m := range s.Mass {
		if m < 0 || math.IsNaN(m) || math.IsInf(m, 0) || math.IsNaN(s.X[i]) || math.IsInf(s.X[i], 0) || s.X[i] < s.Config.DomainMin || s.X[i] > s.Config.DomainMax {
			return fmt.Errorf("invalid node %d", i)
		}
		total += m
		row := 0.
		for j := 0; j < n; j++ {
			v := s.Edge[i*n+j]
			if v == 0 {
				continue
			}
			if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("invalid edge %d,%d", i, j)
			}
			if m == 0 && v > 0 {
				return fmt.Errorf("zero-mass node %d has outgoing edge mass", i)
			}
			row += v
			if s.Mass[j] == 0 && j < badIncomingCol {
				badIncomingCol = j
			}
		}
		res := math.Abs(row - float64(s.Config.Degree)*m)
		s.MaxDegreeResidual = max(s.MaxDegreeResidual, res)
		if res > 2e-9 {
			return fmt.Errorf("degree residual %g at %d", res, i)
		}
	}
	s.MaxMassResidual = max(s.MaxMassResidual, math.Abs(total-1))
	if math.Abs(total-1) > 2e-9 {
		return fmt.Errorf("node mass %g", total)
	}
	if badIncomingCol < n {
		return fmt.Errorf("zero-mass node %d has incoming edge mass", badIncomingCol)
	}
	return nil
}

func sparseValidationState(n, active int) *Solver {
	s := &Solver{Config: Config{Degree: 15, DomainMin: -1, DomainMax: 1}, X: make([]float64, n), Mass: make([]float64, n), Edge: make([]float64, n*n)}
	for i := range s.X {
		s.X[i] = -1 + (float64(i)+.5)*2/float64(n)
	}
	for i := 0; i < active; i++ {
		s.Mass[i*n/active] = 1 / float64(active)
	}
	for i, mass := range s.Mass {
		for j, target := range s.Mass {
			s.Edge[i*n+j] = 15 * mass * target
		}
	}
	return s
}

func TestSparseValidationMatchesFrozenForAllEdgeClasses(t *testing.T) {
	values := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 1e-300, -1e-300, 1, -1, math.MaxFloat64, -math.MaxFloat64, math.Inf(1), math.Inf(-1), math.NaN(), math.Float64frombits(0xfff8000000000001)}
	for _, n := range []int{1, 2, 7, 8, 9, 16, 17, 33} {
		for _, active := range []int{1, n} {
			for index := 0; index < n*n; index++ {
				for _, value := range values {
					s := sparseValidationState(n, active)
					s.Edge[index] = value
					want := *s
					wantErr, gotErr := frozenSparseValidation(&want), s.Validate()
					if fmt.Sprint(wantErr) != fmt.Sprint(gotErr) || math.Float64bits(want.MaxMassResidual) != math.Float64bits(s.MaxMassResidual) || math.Float64bits(want.MaxDegreeResidual) != math.Float64bits(s.MaxDegreeResidual) {
						t.Fatalf("n%d active%d edge%d bits%x: frozen=%v/%x/%x changed=%v/%x/%x", n, active, index, math.Float64bits(value), wantErr, math.Float64bits(want.MaxMassResidual), math.Float64bits(want.MaxDegreeResidual), gotErr, math.Float64bits(s.MaxMassResidual), math.Float64bits(s.MaxDegreeResidual))
					}
				}
			}
		}
	}
}

func BenchmarkSparseValidation(b *testing.B) {
	for _, active := range []int{2, 16, 120, 482} {
		for _, frozen := range []bool{true, false} {
			b.Run(fmt.Sprintf("active%d/frozen%v", active, frozen), func(b *testing.B) {
				s := sparseValidationState(482, active)
				b.ReportAllocs()
				b.ResetTimer()
				for iteration := 0; iteration < b.N; iteration++ {
					var err error
					if frozen {
						err = frozenSparseValidation(s)
					} else {
						err = s.Validate()
					}
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
