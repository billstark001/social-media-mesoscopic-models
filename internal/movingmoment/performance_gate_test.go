package movingmoment

// This file is copied only into isolated probe builds. Neither frozen solver
// source tree is edited. Hex strings preserve negative zero and NaN payloads.
import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
)

type fastValidationRecord struct {
	Name, Error, MaxDegreeBits, MaxMassBits string
	XBits, MassBits, EdgeBits               []string
}

type fastTransitionRecord struct {
	Name, Error                             string
	XBits, MassBits, EdgeBits, DenseBits    []string
	FirstBits, SecondBits                   []string
	MaxNormBits, MaxDegreeBits, MaxMassBits string
	Rows                                    any
	Ledger                                  Ledger
}

func fastHex(x float64) string { return fmt.Sprintf("%016x", math.Float64bits(x)) }
func fastHexes(x []float64) []string {
	out := make([]string, len(x))
	for i, v := range x {
		out[i] = fastHex(v)
	}
	return out
}
func fastError(err error) string {
	if err != nil {
		return err.Error()
	}
	return ""
}

func fastValidationState() *Solver {
	s := &Solver{Config: Config{Degree: 15, DomainMin: -1, DomainMax: 1}, X: []float64{-.6, -.2, .2, .6}, Mass: []float64{.5, .5, 0, 0}, Edge: make([]float64, 16), MaxDegreeResidual: math.Copysign(0, -1), MaxMassResidual: math.Copysign(0, -1)}
	s.Edge[0], s.Edge[5] = 7.5, 7.5
	return s
}

func TestNewFastIndependentProbe(t *testing.T) {
	validators := []fastValidationRecord{}
	check := func(name, wantPrefix string, mutate func(*Solver)) {
		s := fastValidationState()
		mutate(s)
		err := s.Validate()
		message := fastError(err)
		if wantPrefix == "" && err != nil || wantPrefix != "" && !strings.HasPrefix(message, wantPrefix) {
			t.Fatalf("%s unexpected error %q, expected prefix %q", name, message, wantPrefix)
		}
		validators = append(validators, fastValidationRecord{name, message, fastHex(s.MaxDegreeResidual), fastHex(s.MaxMassResidual), fastHexes(s.X), fastHexes(s.Mass), fastHexes(s.Edge)})
	}
	noop := func(*Solver) {}
	check("valid_signed_zero", "", func(s *Solver) {
		s.X[2] = math.Copysign(0, -1)
		s.Mass[2] = math.Copysign(0, -1)
		for i, v := range s.Edge {
			if v == 0 && i%2 == 0 {
				s.Edge[i] = math.Copysign(0, -1)
			}
		}
	})
	check("valid_retained_maxima", "", func(s *Solver) { s.MaxDegreeResidual = .25; s.MaxMassResidual = .125 })
	check("negative_node_precedes_edge", "invalid node 0", func(s *Solver) { s.Mass[0] = -.5; s.Edge[0] = -1 })
	check("nan_later_node_precedes_deferred_incoming", "invalid node 1", func(s *Solver) { s.Edge[0] = 0; s.Edge[2] = 7.5; s.Mass[1] = math.NaN() })
	check("infinite_position", "invalid node 0", func(s *Solver) { s.X[0] = math.Inf(1) })
	check("outside_position", "invalid node 0", func(s *Solver) { s.X[0] = 1.01 })
	check("negative_edge", "invalid edge 0,2", func(s *Solver) { s.Edge[2] = -1 })
	check("negative_subnormal_edge", "invalid edge 0,2", func(s *Solver) { s.Edge[2] = -math.SmallestNonzeroFloat64 })
	check("nan_edge_precedes_incoming", "invalid edge 1,1", func(s *Solver) { s.Edge[0] = 0; s.Edge[2] = 7.5; s.Edge[5] = math.NaN() })
	check("infinite_edge", "invalid edge 1,3", func(s *Solver) { s.Edge[7] = math.Inf(1) })
	check("positive_zero_mass_outgoing", "zero-mass node 2 has outgoing", func(s *Solver) { s.Edge[8] = 1e-300 })
	check("subnormal_zero_mass_outgoing", "zero-mass node 2 has outgoing", func(s *Solver) { s.Edge[8] = math.SmallestNonzeroFloat64 })
	check("degree_precedes_deferred_incoming", "degree residual 1.5 at 0", func(s *Solver) { s.Edge[0] = 5; s.Edge[2] = 1 })
	check("degree_precedes_later_invalid_edge", "degree residual 1.5 at 0", func(s *Solver) { s.Edge[0] = 6; s.Edge[5] = -1 })
	check("global_mass_precedes_incoming", "node mass 0.8", func(s *Solver) { s.Mass[0], s.Mass[1] = .4, .4; s.Edge[0] = 0; s.Edge[2] = 6; s.Edge[5] = 6 })
	check("smallest_incoming_column_not_first_discovered", "zero-mass node 2 has incoming", func(s *Solver) { s.Edge[0], s.Edge[5] = 0, 0; s.Edge[3], s.Edge[6] = 7.5, 7.5 })
	check("subnormal_incoming_not_pruned", "zero-mass node 2 has incoming", func(s *Solver) { s.Edge[2] = math.SmallestNonzeroFloat64 })
	check("all_zero_mass_global_error", "node mass 0", func(s *Solver) { clear(s.Mass); clear(s.Edge) })
	check("negative_later_mass", "invalid node 1", func(s *Solver) { s.Mass[1] = -.5 })
	check("unchanged_valid_control", "", noop)

	transitions := []fastTransitionRecord{}
	capture := func(name string, s *Solver, err error) {
		if s.LastTransition == nil {
			t.Fatalf("%s produced no transition: %v", name, err)
		}
		transitions = append(transitions, fastTransitionRecord{Name: name, Error: fastError(err), XBits: fastHexes(s.X), MassBits: fastHexes(s.Mass), EdgeBits: fastHexes(s.Edge), DenseBits: fastHexes(s.LastTransition.Dense), FirstBits: fastHexes(s.LastLedger.SourceProjectedFirst), SecondBits: fastHexes(s.LastLedger.SourceProjectedSecond), MaxNormBits: fastHex(s.LastLedger.MaxProbabilityNormalization), MaxDegreeBits: fastHex(s.MaxDegreeResidual), MaxMassBits: fastHex(s.MaxMassResidual), Rows: s.LastTransition.Rows, Ledger: s.LastLedger})
	}
	for _, negativeZeroMass := range []bool{false, true} {
		m0 := 0.
		if negativeZeroMass {
			m0 = math.Copysign(0, -1)
		}
		s, err := newFixtureSolver(Config{Bins: 1, InitialPositions: []float64{0, math.Copysign(0, -1)}, InitialMasses: []float64{m0, 1}, InitialEdges: []float64{0, 0, 0, 15}})
		if err != nil {
			t.Fatal(err)
		}
		ledger := Ledger{SourceExpectedFirst: make([]float64, 2), SourceExpectedSecond: make([]float64, 2), MaxProbabilityNormalization: math.Copysign(0, -1)}
		s.packets[0] = []IncomingAtom{{Source: 1, X: math.Copysign(0, -1), Prob: 1}}
		err = s.compressAndTransport(ledger, s.Edge)
		capture(fmt.Sprintf("inactive_signed_zero_mass_%v", negativeZeroMass), s, err)
	}
	s, err := newFixtureSolver(Config{Bins: 1})
	if err != nil {
		t.Fatal(err)
	}
	clear(s.Mass)
	clear(s.Edge)
	for i := range s.packets {
		s.packets[i] = nil
	}
	err = s.compressAndTransport(Ledger{SourceExpectedFirst: make([]float64, 2), SourceExpectedSecond: make([]float64, 2), MaxProbabilityNormalization: math.Copysign(0, -1)}, s.Edge)
	capture("all_inactive_rows_keep_identity_and_zero_sign", s, err)
	s, err = newFixtureSolver(Config{Bins: 3, InitialPositions: []float64{.1}, InitialMasses: []float64{1}, InitialEdges: []float64{15}})
	if err != nil {
		t.Fatal(err)
	}
	s.X[1] = math.Copysign(0, -1)
	s.Edge[0] = 12
	s.Edge[1] = 3
	err = s.StepAffine(1, 0, 0)
	capture("inactive_target_with_positive_incoming_is_not_dropped", s, err)
	if err == nil {
		t.Fatal("invalid incoming-edge control unexpectedly became valid")
	}
	s, err = newFixtureSolver(Config{Bins: 5, InitialPositions: []float64{-.1, .1}, InitialMasses: []float64{.4, .6}, InitialEdges: []float64{3, 3, 4.5, 4.5}})
	if err != nil {
		t.Fatal(err)
	}
	err = s.StepAffine(0, math.Copysign(0, -1), 0)
	capture("active_coalescence_and_inactive_identity", s, err)
	payload, err := json.Marshal(struct {
		Validation  []fastValidationRecord
		Transitions []fastTransitionRecord
	}{validators, transitions})
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println("PROBE_JSON " + string(payload))
}
