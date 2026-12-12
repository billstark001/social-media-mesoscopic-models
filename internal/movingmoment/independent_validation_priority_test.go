package movingmoment

import (
	"fmt"
	"math"
	"testing"
)

type independentValidationOutcome struct {
	err, panic   string
	mass, degree uint64
}

func independentValidationCall(s *Solver, legacy bool) (out independentValidationOutcome) {
	defer func() {
		if p := recover(); p != nil {
			out.panic = fmt.Sprint(p)
		}
		out.mass = math.Float64bits(s.MaxMassResidual)
		out.degree = math.Float64bits(s.MaxDegreeResidual)
	}()
	var err error
	if legacy {
		err = frozenSparseValidation(s)
	} else {
		err = s.Validate()
	}
	out.err = fmt.Sprint(err)
	return
}
func TestIndependentSparseValidationMixedErrorPriorityAndShortRows(t *testing.T) {
	for caseID := 0; caseID < 7; caseID++ {
		s := sparseValidationState(17, 1)
		switch caseID {
		case 0:
			s.Edge[17+3] = 1
			s.Edge[17+8] = -1
		case 1:
			s.Edge[1] = -1
			s.X[1] = math.NaN()
		case 2:
			s.Mass[0] = 2
			s.Edge[0] = 30
			s.Edge[1] = 1
		case 3:
			s.Edge[17+2] = math.NaN()
			s.Edge[2*17] = -1
		case 4:
			s.Edge = s.Edge[:1]
			s.Edge[0] = -1
		case 5:
			s.Edge = s.Edge[:1]
			s.Edge[0] = math.NaN()
		case 6:
			s.Edge = s.Edge[:1]
		}
		oldX, oldMass, oldEdge := append([]float64(nil), s.X...), append([]float64(nil), s.Mass...), append([]float64(nil), s.Edge...)
		want := *s
		a, b := independentValidationCall(s, false), independentValidationCall(&want, true)
		if a != b {
			t.Fatalf("case%d changed outcome: got%+v want%+v", caseID, a, b)
		}
		for _, pair := range []struct {
			name      string
			got, want []float64
		}{{"X", s.X, oldX}, {"Mass", s.Mass, oldMass}, {"Edge", s.Edge, oldEdge}} {
			if len(pair.got) != len(pair.want) {
				t.Fatalf("case%d mutated %s length", caseID, pair.name)
			}
			for i := range pair.got {
				if math.Float64bits(pair.got[i]) != math.Float64bits(pair.want[i]) {
					t.Fatalf("case%d mutated %s[%d]", caseID, pair.name, i)
				}
			}
		}
	}
}
