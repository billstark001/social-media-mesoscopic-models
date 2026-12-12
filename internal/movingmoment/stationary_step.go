package movingmoment

import (
	"bytes"
	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/blas/gonum"
	"math"
	"runtime"
	"smp-meso/numerics"
	"unsafe"
)

// A replay is available only after a real, validated step has left both the
// complete physical state and every cumulative scientific diagnostic unchanged.
// This deliberately excludes stationary-looking states with accumulating tail
// underflows. It changes no stopping/observation schedule and never handles a
// rewiring callback. All retained values are private copies: public state,
// ledgers and transitions may be edited by diagnostic callers between steps.
type stationaryStep struct {
	x, mass, edge, dense, nodes, weights []float64
	rows                                 [][]numerics.TransitionEntry
	nonzeros                             int
	ledger                               Ledger
	config                               stationaryConfig
	diagnostics                          stationaryDiagnostics
	massBuffers, edgeBuffers             [2]*float64
}

type stationaryConfig struct {
	numbers                                                  [14]uint64
	normalRule, dynamics, recommender, structureMode, bounds string
}

func (s *Solver) stationaryConfig() stationaryConfig {
	c := s.Config
	return stationaryConfig{numbers: [14]uint64{
		math.Float64bits(c.DomainMin), math.Float64bits(c.DomainMax),
		math.Float64bits(c.RewiringProbability), math.Float64bits(c.RandomRatio),
		math.Float64bits(c.Alpha), math.Float64bits(c.Epsilon),
		math.Float64bits(c.Steepness), math.Float64bits(c.Support), math.Float64bits(s.H),
		uint64(c.Bins), uint64(c.NormalQ), uint64(c.Degree), uint64(c.Recommendations), uint64(c.Packets),
	}, normalRule: c.NormalRule, dynamics: c.Dynamics, recommender: c.Recommender,
		structureMode: c.StructureMode, bounds: c.CompressionBounds}
}

type stationaryDiagnostics [36]uint64

func (s *Solver) stationaryDiagnostics() stationaryDiagnostics {
	r := s.RewiringRoundoff
	return stationaryDiagnostics{
		math.Float64bits(s.MaxMassResidual), math.Float64bits(s.MaxDegreeResidual),
		math.Float64bits(s.MaxNodeFirstResidual), math.Float64bits(s.MaxNodeSecondResidual),
		math.Float64bits(s.MaxWeightedRowMeanResidual), math.Float64bits(s.MaxRowMeanResidual),
		math.Float64bits(s.MaxWeightedRowSecondResidual), math.Float64bits(s.MaxRowSecondResidual),
		math.Float64bits(s.ZeroNodeMassMergedConditionalProbability), math.Float64bits(s.ZeroNodeMassWeightedMassUpperBound),
		math.Float64bits(s.ZeroNodeMassFirstMomentUpperBound), math.Float64bits(s.ZeroNodeMassSecondMomentUpperBound),
		math.Float64bits(s.ZeroNodeMassMaxDistance), math.Float64bits(s.ZeroNodeMassSourceEdgeDisplacement),
		math.Float64bits(s.ZeroNodeMassTargetEdgeDisplacement), math.Float64bits(s.MaxProbabilityNormalization),
		uint64(s.ProbabilityUnderflows), uint64(s.WeightedProductUnderflows),
		uint64(s.ScaledWeightUnderflows), uint64(s.ZeroNodeMassColumnsMerged),
		uint64(r.Rows), uint64(r.NegativeEntries), math.Float64bits(r.RequestedMass),
		math.Float64bits(r.AppliedMass), math.Float64bits(r.FluxDifference), math.Float64bits(r.AbsoluteFluxDifference),
		math.Float64bits(r.RepresentedRemovedMass), math.Float64bits(r.RepresentedGainedMass),
		math.Float64bits(r.RemovedMassResidual), math.Float64bits(r.GainedMassResidual),
		math.Float64bits(r.PairMassResidual), math.Float64bits(r.LegacyL1Difference),
		math.Float64bits(r.MaxRowL1Difference), math.Float64bits(r.MaxSourceMarginalResidual),
		uint64(r.SurvivalUnderflows), math.Float64bits(r.SurvivalUnderflowMassBound),
	}
}

func sameFloatBits(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	if len(a) == 0 {
		return true
	}
	// Float64 slices have contiguous 8-byte elements. These read-only views
	// keep their Go allocation pointers and let runtime memeq compare all bits,
	// including signed zero and NaN payloads, without numeric conversion.
	return bytes.Equal(unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(a))), len(a)*8),
		unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(b))), len(b)*8))
}

func (s *Solver) stationaryBackendUnchanged() bool {
	if s.Config.Recommender != "structure_random_l0" {
		return true
	}
	// This concrete BLAS implementation is a stateless value. An arbitrary
	// wrapper, pointer implementation or external BLAS may carry mutable state;
	// those execute the ordinary physical step instead of reusing its Gram.
	_, ok := blas64.Implementation().(gonum.Implementation)
	return ok
}

func floatStorageOverlaps(a, b []float64) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	// Addresses are compared as integers only; they are never converted back
	// to pointers. Keep both allocations alive through the interval check.
	a0 := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	b0 := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	overlap := false
	if a0 <= b0 {
		overlap = b0-a0 < uintptr(len(a))*8
	} else {
		overlap = a0-b0 < uintptr(len(b))*8
	}
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return overlap
}

func (s *Solver) stationaryStorageIndependent() bool {
	arrays := [...][]float64{s.X, s.Mass, s.Edge, s.massNext, s.edgeNext, s.transitionDense, s.rewired, s.Quadrature.Nodes, s.Quadrature.Weights}
	for i, a := range arrays {
		for _, b := range arrays[:i] {
			if floatStorageOverlaps(a, b) {
				return false
			}
		}
	}
	return true
}

func cloneStationaryLedger(l Ledger) Ledger {
	l.PerBin = append([]BinLedger(nil), l.PerBin...)
	l.SourceExpectedFirst = append([]float64(nil), l.SourceExpectedFirst...)
	l.SourceExpectedSecond = append([]float64(nil), l.SourceExpectedSecond...)
	l.SourceProjectedFirst = append([]float64(nil), l.SourceProjectedFirst...)
	l.SourceProjectedSecond = append([]float64(nil), l.SourceProjectedSecond...)
	return l
}

func cloneStationaryRows(rows [][]numerics.TransitionEntry) [][]numerics.TransitionEntry {
	out := make([][]numerics.TransitionEntry, len(rows))
	for i, row := range rows {
		out[i] = append([]numerics.TransitionEntry(nil), row...)
	}
	return out
}

func (s *Solver) rememberStationaryStep() {
	t := s.LastTransition
	s.stationary = &stationaryStep{
		x: append([]float64(nil), s.X...), mass: append([]float64(nil), s.Mass...), edge: append([]float64(nil), s.Edge...),
		dense: append([]float64(nil), t.Dense...), rows: cloneStationaryRows(t.Rows), nonzeros: t.NonZeros,
		nodes: append([]float64(nil), s.Quadrature.Nodes...), weights: append([]float64(nil), s.Quadrature.Weights...),
		ledger: cloneStationaryLedger(s.LastLedger), config: s.stationaryConfig(), diagnostics: s.stationaryDiagnostics(),
		massBuffers: [2]*float64{&s.Mass[0], &s.massNext[0]}, edgeBuffers: [2]*float64{&s.Edge[0], &s.edgeNext[0]},
	}
}

func (s *Solver) replayStationaryStep() bool {
	c := s.stationary
	if c == nil || !s.stationaryBackendUnchanged() || !s.stationaryStorageIndependent() || c.config != s.stationaryConfig() || c.diagnostics != s.stationaryDiagnostics() ||
		len(s.massNext) != len(c.mass) || len(s.edgeNext) != len(c.edge) || len(s.transitionDense) != len(c.dense) ||
		!sameFloatBits(c.nodes, s.Quadrature.Nodes) || !sameFloatBits(c.weights, s.Quadrature.Weights) ||
		!sameFloatBits(c.x, s.X) || !sameFloatBits(c.mass, s.Mass) || !sameFloatBits(c.edge, s.Edge) ||
		!sameFloatBits(c.mass, s.massNext) || !sameFloatBits(c.edge, s.edgeNext) || !sameFloatBits(c.dense, s.transitionDense) {
		return false
	}
	if &s.Mass[0] == &s.massNext[0] || &s.Edge[0] == &s.edgeNext[0] {
		return false
	}
	// Reassigning an exported slice can introduce an overlap with a private
	// destination, e.g. Mass = oldEdge[row]. Values alone do not describe the
	// ordinary in-place clears. Accept only the original two buffers in either
	// rotation; reassigned slices must execute a real physical step first.
	if (&s.Mass[0] != c.massBuffers[0] && &s.Mass[0] != c.massBuffers[1]) ||
		(&s.massNext[0] != c.massBuffers[0] && &s.massNext[0] != c.massBuffers[1]) ||
		(&s.Edge[0] != c.edgeBuffers[0] && &s.Edge[0] != c.edgeBuffers[1]) ||
		(&s.edgeNext[0] != c.edgeBuffers[0] && &s.edgeNext[0] != c.edgeBuffers[1]) {
		return false
	}
	// Preserve the ordinary state-buffer rotation and output ownership. In
	// particular old exported Mass/Edge slices can alias destination buffers.
	s.X = append([]float64(nil), c.x...)
	s.Mass, s.massNext = s.massNext, s.Mass
	s.Edge, s.edgeNext = s.edgeNext, s.Edge
	s.LastTransition = &numerics.SparseTransition{Size: len(c.mass), Rows: cloneStationaryRows(c.rows), Dense: s.transitionDense, NonZeros: c.nonzeros}
	s.LastLedger = cloneStationaryLedger(c.ledger)
	s.structureReady = false
	return true
}

func (s *Solver) step(onRewire func([]float64)) error {
	if onRewire == nil && s.replayStationaryStep() {
		return nil
	}
	s.stationary = nil
	// Saved pre-step slices are valid witnesses only when the physical step
	// cannot overwrite them or its quadrature through an exported alias.
	independent := onRewire == nil && len(s.Mass) >= 64 && s.stationaryBackendUnchanged() && s.stationaryStorageIndependent()
	x, mass, edge := s.X, s.Mass, s.Edge
	diagnostics := s.stationaryDiagnostics()
	ledger, rewired, err := s.preparePhysicalPackets()
	if err != nil {
		return err
	}
	if onRewire != nil {
		onRewire(rewired)
	}
	if err = s.compressAndTransport(ledger, rewired); err != nil {
		return err
	}
	// Small states do not amortize the private copies. A changed X returns
	// before any square-matrix comparison in normal evolving workloads.
	if independent && s.stationaryBackendUnchanged() && s.stationaryStorageIndependent() && diagnostics == s.stationaryDiagnostics() &&
		sameFloatBits(x, s.X) && sameFloatBits(mass, s.Mass) && sameFloatBits(edge, s.Edge) {
		s.rememberStationaryStep()
	}
	return nil
}
