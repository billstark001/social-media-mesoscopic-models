package movingmoment

import (
	"encoding/json"
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/blas/gonum"
	"math"
	"math/rand/v2"
	"reflect"
	"testing"
)

func stationaryFixture(t *testing.T) *Solver {
	t.Helper()
	s, err := NewSolver(Config{DomainMin: -1, DomainMax: 1, Bins: 41, NormalQ: 33, NormalRule: "gauss_hermite", Alpha: .02, Epsilon: .8, Degree: 15, Recommendations: 10, Recommender: "random", Steepness: 1, Support: .4, Dynamics: "hk", Packets: 2, StructureMode: "histogram_l0", InitialPositions: []float64{.125}, InitialMasses: []float64{1}})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10 && s.stationary == nil; i++ {
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
	}
	if s.stationary == nil {
		t.Fatal("point state did not reach a complete fixed point")
	}
	return s
}

func stationaryJSON(t *testing.T, v any) string {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestStationaryReplayMatchesPhysicalSteps(t *testing.T) {
	got, want := stationaryFixture(t), stationaryFixture(t)
	for step := 0; step < 100; step++ {
		want.stationary = nil
		if err := got.StepObserved(nil); err != nil {
			t.Fatal(err)
		}
		if err := want.Step(); err != nil {
			t.Fatal(err)
		}
		if !sameFloatBits(got.X, want.X) || !sameFloatBits(got.Mass, want.Mass) || !sameFloatBits(got.Edge, want.Edge) || got.stationaryDiagnostics() != want.stationaryDiagnostics() {
			t.Fatalf("state/diagnostics changed at %d", step)
		}
		if stationaryJSON(t, got.LastLedger) != stationaryJSON(t, want.LastLedger) || stationaryJSON(t, got.LastTransition) != stationaryJSON(t, want.LastTransition) {
			t.Fatalf("ledger/transition changed at %d", step)
		}
	}
}

func TestStationaryReplayAcrossKernelsAndRepresentations(t *testing.T) {
	original := blas64.Implementation()
	defer blas64.Use(original)
	blas64.Use(gonum.Implementation{})
	for _, dynamics := range []string{"hk", "deffuant"} {
		for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
			for _, recommender := range []string{"random", "opinion_random", "structure_random_l0"} {
				cfg := Config{DomainMin: -1, DomainMax: 1, Bins: 41, NormalQ: 33, NormalRule: "gauss_hermite", Alpha: 0, Epsilon: .2, Degree: 15, Recommendations: 10, Recommender: recommender, Steepness: 4, Support: .4, Dynamics: dynamics, Packets: 2, StructureMode: "histogram_l0", CompressionBounds: bounds}
				got, err := NewSolver(cfg)
				if err != nil {
					t.Fatal(err)
				}
				want, err := NewSolver(cfg)
				if err != nil {
					t.Fatal(err)
				}
				used := false
				for step := 0; step < 8; step++ {
					used = used || got.stationary != nil
					want.stationary = nil
					if err := got.Step(); err != nil {
						t.Fatal(err)
					}
					if err := want.Step(); err != nil {
						t.Fatal(err)
					}
					if !sameFloatBits(got.X, want.X) || !sameFloatBits(got.Mass, want.Mass) || !sameFloatBits(got.Edge, want.Edge) || got.stationaryDiagnostics() != want.stationaryDiagnostics() || stationaryJSON(t, got.LastLedger) != stationaryJSON(t, want.LastLedger) || stationaryJSON(t, got.LastTransition) != stationaryJSON(t, want.LastTransition) {
						t.Fatalf("replay changed %s/%s/%s step %d", dynamics, bounds, recommender, step)
					}
				}
				if !used {
					t.Fatalf("fixture did not exercise replay: %s/%s/%s", dynamics, bounds, recommender)
				}
			}
		}
	}
}

func TestStationaryReplayRejectsMutatedScientificInputs(t *testing.T) {
	s := stationaryFixture(t)
	// Every exported scientific scalar must participate in the guard, including
	// cumulative fields changed by an external diagnostic caller.
	v := reflect.ValueOf(s).Elem()
	typ := v.Type()
	for i := 0; i < v.NumField(); i++ {
		f := v.Field(i)
		if !f.CanSet() || typ.Field(i).PkgPath != "" {
			continue
		}
		switch f.Kind() {
		case reflect.Float64:
			old := f.Float()
			f.SetFloat(math.Nextafter(old, math.Inf(1)))
			if s.replayStationaryStep() {
				t.Fatalf("unguarded scalar %s", typ.Field(i).Name)
			}
			f.SetFloat(old)
		case reflect.Int:
			old := f.Int()
			f.SetInt(old + 1)
			if s.replayStationaryStep() {
				t.Fatalf("unguarded count %s", typ.Field(i).Name)
			}
			f.SetInt(old)
		}
	}
	for _, object := range []any{&s.Config, &s.RewiringRoundoff} {
		v := reflect.ValueOf(object).Elem()
		typ := v.Type()
		for i := 0; i < v.NumField(); i++ {
			f := v.Field(i)
			switch f.Kind() {
			case reflect.Float64:
				old := f.Float()
				f.SetFloat(math.Nextafter(old, math.Inf(1)))
				if s.replayStationaryStep() {
					t.Fatalf("unguarded %s.%s", typ.Name(), typ.Field(i).Name)
				}
				f.SetFloat(old)
			case reflect.Int:
				old := f.Int()
				f.SetInt(old + 1)
				if s.replayStationaryStep() {
					t.Fatalf("unguarded %s.%s", typ.Name(), typ.Field(i).Name)
				}
				f.SetInt(old)
			case reflect.String:
				old := f.String()
				f.SetString(old + "!")
				if s.replayStationaryStep() {
					t.Fatalf("unguarded %s.%s", typ.Name(), typ.Field(i).Name)
				}
				f.SetString(old)
			}
		}
	}
	for _, a := range [][]float64{s.X, s.Mass, s.Edge, s.Quadrature.Nodes, s.Quadrature.Weights} {
		for _, i := range []int{0, len(a) - 1} {
			old := a[i]
			a[i] = math.Nextafter(old, math.Inf(1))
			if s.replayStationaryStep() {
				t.Fatal("unguarded array content")
			}
			a[i] = old
			if old == 0 {
				a[i] = math.Copysign(0, -1)
				if s.replayStationaryStep() {
					t.Fatal("unguarded signed zero")
				}
				a[i] = old
			}
		}
	}
}

func TestStationaryReplayOwnsLedgerAndTransition(t *testing.T) {
	s := stationaryFixture(t)
	wantLedger, wantTransition := stationaryJSON(t, s.LastLedger), stationaryJSON(t, s.LastTransition)
	oldLedger, oldRows := s.LastLedger, s.LastTransition.Rows
	oldLedger.PerBin[0].Mass = 123
	oldRows[0][0].Weight = .123
	if !s.replayStationaryStep() {
		t.Fatal("output-only edits invalidated the physical-state guard")
	}
	if stationaryJSON(t, s.LastLedger) != wantLedger || stationaryJSON(t, s.LastTransition) != wantTransition {
		t.Fatal("cached output was mutated by caller")
	}
	if oldLedger.PerBin[0].Mass != 123 || oldRows[0][0].Weight != .123 {
		t.Fatal("cached step reused an owned output slice")
	}
}

func TestStationaryReplayRejectsDirtyDestinationBuffers(t *testing.T) {
	for _, target := range []string{"mass", "edge", "transition"} {
		t.Run(target, func(t *testing.T) {
			s := stationaryFixture(t)
			wantLedger, wantTransition := stationaryJSON(t, s.LastLedger), stationaryJSON(t, s.LastTransition)
			switch target {
			case "mass":
				s.massNext[0] = 123
			case "edge":
				s.edgeNext[0] = 123
			case "transition":
				s.LastTransition.Dense[0] = 123
			}
			if s.replayStationaryStep() {
				t.Fatal("dirty old output bypassed physical computation")
			}
			if err := s.Step(); err != nil {
				t.Fatal(err)
			}
			if stationaryJSON(t, s.LastLedger) != wantLedger || stationaryJSON(t, s.LastTransition) != wantTransition {
				t.Fatal("ordinary fallback did not restore output")
			}
		})
	}
}

type stationaryBLASWrapper struct{ blas.Float64 }

func TestStationaryReplayRejectsReassignedStateBuffers(t *testing.T) {
	for _, target := range []string{"mass", "edge"} {
		s := stationaryFixture(t)
		if target == "mass" {
			s.Mass = append([]float64(nil), s.Mass...)
		} else {
			s.Edge = append([]float64(nil), s.Edge...)
		}
		if s.replayStationaryStep() {
			t.Fatal("reassigned public input skipped the physical path")
		}
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
	}
	// A retained degree-one edge row equals Mass numerically, while aliasing
	// an edge destination that the ordinary transport must clear.
	s := stationaryFixture(t)
	s.Config.Degree = 1
	for i := range s.Edge {
		s.Edge[i] /= 15
	}
	for i := 0; i < 3; i++ {
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
	}
	n := len(s.Mass)
	active := 0
	for i, m := range s.Mass {
		if m > 0 {
			active = i
			break
		}
	}
	s.Mass = s.edgeNext[active*n : (active+1)*n]
	if !sameFloatBits(s.Mass, s.stationary.mass) {
		t.Fatal("overlap fixture values differ")
	}
	if s.replayStationaryStep() {
		t.Fatal("cross-buffer alias bypassed ordinary transport")
	}
}

func TestStationaryReplayRejectsAliasesBeforeCacheCreation(t *testing.T) {
	var solvers []*Solver
	for i := 0; i < 2; i++ {
		s := stationaryFixture(t)
		s.Config.Degree = 1
		for j := range s.Edge {
			s.Edge[j] /= 15
		}
		for j := 0; j < 3; j++ {
			if err := s.Step(); err != nil {
				t.Fatal(err)
			}
		}
		s.stationary = nil
		n, active := len(s.Mass), 0
		for j, m := range s.Mass {
			if m > 0 {
				active = j
				break
			}
		}
		s.Mass = s.Edge[active*n : (active+1)*n]
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
		if s.stationary != nil {
			t.Fatal("cross-aliased destinations established a replay")
		}
		solvers = append(solvers, s)
	}
	got, want := solvers[0].Step(), solvers[1].Step()
	if got == nil || want == nil || got.Error() != want.Error() {
		t.Fatalf("alias-sensitive error differs: %v vs %v", got, want)
	}
}

func TestStationaryStructureReplayTracksSelectedBLAS(t *testing.T) {
	original := blas64.Implementation()
	defer blas64.Use(original)
	blas64.Use(gonum.Implementation{})
	s := stationaryFixture(t)
	s.Config.Recommender = "structure_random_l0"
	for i := 0; i < 3; i++ {
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
	}
	if s.stationary == nil || !s.replayStationaryStep() {
		t.Fatal("stateless pure Go backend did not reuse a fixed point")
	}
	blas64.Use(stationaryBLASWrapper{original})
	if s.replayStationaryStep() {
		t.Fatal("changed backend reused previous physical map")
	}
	if err := s.Step(); err != nil {
		t.Fatal(err)
	}
	if s.stationary != nil {
		t.Fatal("unknown backend established stationary replay")
	}
}

func TestStationaryBitComparisonPreservesEveryEncoding(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x4d53, 0x44))
	for _, n := range []int{0, 1, 2, 7, 8, 31, 32, 129, 4096} {
		a, b := make([]float64, n+1), make([]float64, n+1)
		for i := range a {
			a[i] = math.Float64frombits(rng.Uint64())
			b[i] = a[i]
		}
		if !sameFloatBits(a[1:], b[1:]) {
			t.Fatal("equal bit views differ")
		}
		for i := 1; i < len(a); i++ {
			old := b[i]
			b[i] = math.Float64frombits(math.Float64bits(old) ^ 1)
			if sameFloatBits(a[1:], b[1:]) {
				t.Fatal("different encoding was hidden")
			}
			b[i] = old
		}
	}
	if !sameFloatBits(nil, []float64{}) || sameFloatBits([]float64{0}, nil) || sameFloatBits([]float64{0}, []float64{math.Copysign(0, -1)}) {
		t.Fatal("empty/signed-zero comparison")
	}
}

func TestStationaryReplayNeverSkipsRewiringCallbacks(t *testing.T) {
	s := stationaryFixture(t)
	calls := 0
	for i := 0; i < 10; i++ {
		if err := s.StepObserved(func(edge []float64) {
			calls++
			if len(edge) != len(s.Edge) {
				t.Fatal("callback shape")
			}
		}); err != nil {
			t.Fatal(err)
		}
		if s.stationary != nil {
			t.Fatal("observed physical step established a replay")
		}
	}
	if calls != 10 {
		t.Fatalf("callbacks=%d", calls)
	}
}

func TestStationaryReplayExcludesAccumulatingTailDiagnostics(t *testing.T) {
	s, err := NewSolver(Config{DomainMin: -1, DomainMax: 1, Bins: 41, NormalQ: 33, NormalRule: "gauss_hermite", Alpha: .02, Epsilon: .1, Degree: 15, Recommendations: 10, Recommender: "random", Steepness: 1, Support: .4, Dynamics: "hk", Packets: 2, StructureMode: "histogram_l0", InitialPositions: []float64{-.5, .5}, InitialMasses: []float64{1, 1e-300}})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 20; i++ {
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
		if s.stationary != nil {
			t.Fatal("tail diagnostics were suppressed by fixed-point replay")
		}
	}
	if s.ProbabilityUnderflows == 0 {
		t.Fatal("fixture did not accumulate probability underflows")
	}
}
