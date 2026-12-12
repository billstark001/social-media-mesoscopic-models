package movingmoment

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

// This small row reproduces the captured B161 failure: E=2*Smallest,
// E/(k*m) rounds up to Smallest, and the legacy loss rounds to 3*Smallest.
func subnormalRewiringFixture(t *testing.T, secondTail bool) *Solver {
	t.Helper()
	m0 := 0.2624666895238268
	x, m := []float64{0, .1, .8, .9}, []float64{m0, .3, .2, 1 - m0 - .5}
	if secondTail {
		x, m = []float64{0, .1, .8, .9, .95}, []float64{m0, .3, .2, .1, 1 - m0 - .6}
	}
	n := len(m)
	edge := make([]float64, n*n)
	for i, w := range m {
		for j, target := range m {
			edge[i*n+j] = 15 * w * target
		}
	}
	clear(edge[:n])
	edge[0], edge[2], edge[3] = 15*m0, 2*math.SmallestNonzeroFloat64, 1e-26
	if secondTail {
		edge[4] = math.SmallestNonzeroFloat64
	}
	s := s4Solver(t, Config{Bins: 11, Recommender: "random", Steepness: 1,
		RewiringProbability: .64, InitialPositions: x, InitialMasses: m, InitialEdges: edge})
	s.Config.Alpha = 0
	return s
}

func legacyRewiringSource(s *Solver, source int, f SourceFields, out []float64) {
	n := len(s.Mass)
	eligibility := probabilityAtLeastOne(f.DN, s.Config.Degree) * probabilityAtLeastOne(f.PR, s.Config.Recommendations)
	q := s.Config.RewiringProbability
	rate := q * s.Mass[source] * eligibility
	if rate > 0 {
		for j, mass := range s.Mass {
			if mass == 0 {
				continue
			}
			gain, loss := 0., 0.
			if math.Abs(s.X[j]-s.X[source]) <= s.Config.Epsilon {
				if f.PR > 0 {
					gain = s.rec[j] / f.PR
				}
			} else if f.DN > 0 {
				loss = s.neighbor[j] / f.DN
			}
			out[source*n+j] += rate * (gain - loss)
		}
	}
}

func TestRewiringSubnormalUsesPositivePairedFlux(t *testing.T) {
	s := subnormalRewiringFixture(t, true)
	f, err := s.FieldsForSource(0)
	if err != nil {
		t.Fatal(err)
	}
	legacy := append([]float64(nil), s.Edge...)
	legacyRewiringSource(s, 0, f, legacy)
	if legacy[2] != -math.SmallestNonzeroFloat64 {
		t.Fatalf("fixture did not reproduce the one-ulp negative: %g", legacy[2])
	}
	out := append([]float64(nil), s.Edge...)
	var ledger Ledger
	if err := s.rewireSource(0, f, out, &ledger); err != nil {
		t.Fatal(err)
	}
	if out[2] != math.SmallestNonzeroFloat64 || out[4] != 0 {
		t.Fatalf("incorrect rounded positive survivals: %g, %g", out[2], out[4])
	}
	r := ledger.RewiringRoundoff
	if r.Rows != 1 || r.NegativeEntries != 1 || r.AppliedMass <= 0 || r.RequestedMass <= 0 ||
		r.SurvivalUnderflows != 1 || r.SurvivalUnderflowMassBound != math.SmallestNonzeroFloat64 {
		t.Fatalf("missing roundoff accounting: %+v", r)
	}
	var removed, gained compensatedMomentSum
	for j, before := range s.Edge[:len(s.Mass)] {
		if out[j] < 0 {
			t.Fatal("negative stable edge")
		}
		if math.Abs(s.X[j]-s.X[0]) > s.Config.Epsilon {
			removed.Add(before - out[j])
		} else {
			gained.Add(out[j] - before)
		}
	}
	if removed.Value() != r.RepresentedRemovedMass || gained.Value() != r.RepresentedGainedMass ||
		r.PairMassResidual != gained.Value()-removed.Value() || r.FluxDifference != r.AppliedMass-r.RequestedMass {
		t.Fatal("paired flux ledger is not based on actual entry changes")
	}
	if math.Abs(r.FluxDifference)/r.RequestedMass > 1e-12 {
		t.Fatal("compatible row acquired a large flow correction")
	}
}

func TestRewiringSuccessfulLegacyRowsRemainBitwise(t *testing.T) {
	for _, q := range []float64{0, .04, .64} {
		for _, law := range []string{"random", "opinion_random", "structure_random_l0"} {
			s := s4Solver(t, Config{Bins: 7, RewiringProbability: q, Recommender: law})
			got, want := append([]float64(nil), s.Edge...), append([]float64(nil), s.Edge...)
			var ledger Ledger
			for i := range s.Mass {
				f, err := s.FieldsForSource(i)
				if err != nil {
					t.Fatal(err)
				}
				legacyRewiringSource(s, i, f, want)
				if err := s.rewireSource(i, f, got, &ledger); err != nil {
					t.Fatal(err)
				}
			}
			for i := range got {
				if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
					t.Fatalf("successful legacy path changed at %d", i)
				}
			}
			if ledger.RewiringRoundoff.Rows != 0 {
				t.Fatal("normal row entered exceptional path")
			}
		}
	}
	// A positive subnormal entry alone must not activate any repair.
	s := subnormalRewiringFixture(t, false)
	s.Edge[2] = math.SmallestNonzeroFloat64
	f, _ := s.FieldsForSource(0)
	got, want := append([]float64(nil), s.Edge...), append([]float64(nil), s.Edge...)
	legacyRewiringSource(s, 0, f, want)
	var ledger Ledger
	if err := s.rewireSource(0, f, got, &ledger); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) || ledger.RewiringRoundoff.Rows != 0 || got[2] == 0 {
		t.Fatal("successful tiny edge was changed or pruned")
	}
}

func TestRewiringDoesNotMaskInvalidNegativesOrRowMismatch(t *testing.T) {
	for _, bad := range []float64{-math.SmallestNonzeroFloat64, -.01} {
		s := subnormalRewiringFixture(t, false)
		s.Edge[2] = bad
		f, _ := s.FieldsForSource(0)
		out := append([]float64(nil), s.Edge...)
		var ledger Ledger
		if err := s.rewireSource(0, f, out, &ledger); err == nil || ledger.RewiringRoundoff.Rows != 0 {
			t.Fatalf("negative input %g was accepted", bad)
		}
	}
	s := subnormalRewiringFixture(t, false)
	f, _ := s.FieldsForSource(0)
	s.neighbor[2], f.DN = 1, .5
	out := append([]float64(nil), s.Edge...)
	var ledger Ledger
	if err := s.rewireSource(0, f, out, &ledger); err == nil {
		t.Fatal("large unexplained negative was accepted")
	}
	s = subnormalRewiringFixture(t, false)
	s.Edge[0] = .1 // Absolute source-marginal incompatibility, not roundoff.
	f, _ = s.FieldsForSource(0)
	out = append([]float64(nil), s.Edge...)
	if err := s.rewireSource(0, f, out, &ledger); err == nil {
		t.Fatalf("gross source-row mismatch was masked: %v", err)
	}
	if _, err := s.stableRewireSource(0, f, out, 1e-27, 1); err == nil || !strings.Contains(err.Error(), "incompatible") {
		t.Fatalf("stable branch accepted incompatible source mass: %v", err)
	}
}

func TestRewiringValidatesInputBeforeGainSkipAndZeroRate(t *testing.T) {
	for _, place := range []string{"accepted_gain", "inactive_target", "zero_rate"} {
		for _, bad := range []float64{-math.SmallestNonzeroFloat64, -.01, math.NaN(), math.Inf(1)} {
			s := subnormalRewiringFixture(t, false)
			f, _ := s.FieldsForSource(0)
			index := 0 // A positive accepted gain could conceal a negative input.
			if place == "inactive_target" {
				index = len(s.Mass) - 1
				s.Mass[index] = 0
			}
			if place == "zero_rate" {
				s.Config.RewiringProbability = 0
			}
			s.Edge[index] = bad
			out := append([]float64(nil), s.Edge...)
			var ledger Ledger
			if err := s.rewireSource(0, f, out, &ledger); err == nil {
				t.Fatalf("invalid input %g was concealed by %s", bad, place)
			}
		}
	}
}

func TestRewiringInspectionAndCumulativeCommit(t *testing.T) {
	s := subnormalRewiringFixture(t, false)
	before := s.RewiringRoundoff
	fields, err := s.Inspect()
	if err != nil {
		t.Fatal(err)
	}
	if fields.Rewired[2] != math.SmallestNonzeroFloat64 || s.RewiringRoundoff != before {
		t.Fatal("inspection differs or mutates cumulative counters")
	}
	if err := s.Step(); err != nil {
		t.Fatal(err)
	}
	if s.RewiringRoundoff.Rows != 1 || s.LastLedger.RewiringRoundoff.Rows != 1 {
		t.Fatal("successful step did not accumulate its correction")
	}
	s.Config.RewiringProbability = 0
	if err := s.Step(); err != nil {
		t.Fatal(err)
	}
	if s.RewiringRoundoff.Rows != 1 || s.LastLedger.RewiringRoundoff.Rows != 0 {
		t.Fatal("last-step and cumulative ledgers were confused")
	}
}
