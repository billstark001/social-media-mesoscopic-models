package movingmoment

import (
	"fmt"
	"math"
)

// Scientific controls used only by the independent numerical fixtures.
// StepAffine is the acceptance-test hook. shift and noiseSD are per opportunity,
// independent of physical alpha, and use exactly the same compression/E map.
func (s *Solver) StepAffine(scale, shift, noiseSD float64) error {
	if noiseSD < 0 || math.IsNaN(scale) || math.IsNaN(shift) || math.IsNaN(noiseSD) {
		return fmt.Errorf("invalid affine kernel")
	}
	ledger := Ledger{Before: nodeTotals(s.X, s.Mass), SourceExpectedFirst: make([]float64, len(s.Mass)), SourceExpectedSecond: make([]float64, len(s.Mass))}
	for j := range s.packets {
		s.packets[j] = s.packets[j][:0]
	}
	for i, mass := range s.Mass {
		if mass == 0 {
			continue
		}
		s.rowPackets = s.rowPackets[:0]
		s.normalPackets(scale*s.X[i]+shift, noiseSD*noiseSD, 1)
		if err := s.collectSourcePackets(i, &ledger); err != nil {
			return err
		}
	}
	finishLedgerTotals(&ledger)
	ledger.ClippingFirstChange = ledger.Postclip.First - ledger.Preclip.First
	ledger.ClippingSecondChange = ledger.Postclip.Second - ledger.Preclip.Second
	ledger.ProbabilityUnderflows = s.ProbabilityUnderflows
	return s.compressAndTransport(ledger, s.Edge)
}

func (s *Solver) StructureOverlap(i, j int) float64 {
	if i < 0 || j < 0 || i >= len(s.Mass) || j >= len(s.Mass) {
		return math.NaN()
	}
	if !s.structureReady {
		if err := s.PrepareStructureScores(); err != nil {
			return math.NaN()
		}
	}
	return s.structureScores[i*len(s.Mass)+j] / s.H
}

// ExposureLaws returns owned copies suitable for independent kernel validation.
func (s *Solver) ExposureLaws(i int) (neighbor, recommendation []float64, err error) {
	if _, err = s.FieldsForSource(i); err != nil {
		return nil, nil, err
	}
	return append([]float64(nil), s.neighbor...), append([]float64(nil), s.rec...), nil
}
