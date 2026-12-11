package movingmoment

import (
	"fmt"
	"math"
	"smp-meso/numerics"
)

// repairUnrepresentableDestinations applies one additional common positive map
// only to columns whose actual binary64 node mass is zero despite positive
// contributions. The same column map acts on both edge endpoints. It retains
// conditional probability rather than pruning a small physical bridge.
func (s *Solver) repairUnrepresentableDestinations(t *numerics.SparseTransition, positions, rewired []float64, ledger *Ledger) error {
	n := t.Size
	mass := make([]float64, n)
	hasPositive := make([]bool, n)
	productCount := make([]int, n)
	for i, m := range s.Mass {
		if m == 0 {
			continue
		}
		for _, p := range t.Rows[i] {
			mass[p.Index] += m * p.Weight
			if p.Weight > 0 {
				hasPositive[p.Index] = true
				productCount[p.Index]++
			}
		}
	}
	alias := make([]int, n)
	for j := range alias {
		alias[j] = j
	}
	for j, m := range mass {
		if m != 0 || !hasPositive[j] {
			continue
		}
		best := -1
		distance := math.Inf(1)
		for k, mk := range mass {
			if mk == 0 {
				continue
			}
			d := math.Abs(positions[k] - positions[j])
			if d < distance || (d == distance && best >= 0 && mk > mass[best]) {
				best, distance = k, d
			}
		}
		if best < 0 {
			return fmt.Errorf("all destination node masses underflowed")
		}
		alias[j] = best
		ledger.ZeroNodeMassColumnsMerged++
		ledger.ZeroNodeMassMaxDistance = max(ledger.ZeroNodeMassMaxDistance, distance)
		// Every positive product in a zero-mass column rounded to zero. A strict
		// conservative bound is one smallest subnormal per product, without
		// pretending its rounded node-weighted shift was representable.
		bound := float64(productCount[j]) * math.SmallestNonzeroFloat64
		ledger.ZeroNodeMassWeightedMassUpperBound += bound
		if distance > 0 {
			ledger.ZeroNodeMassFirstMomentUpperBound += math.Nextafter(bound*distance, math.Inf(1))
		}
		secondDistance := math.Abs(positions[best]*positions[best] - positions[j]*positions[j])
		if secondDistance > 0 {
			ledger.ZeroNodeMassSecondMomentUpperBound += math.Nextafter(bound*secondDistance, math.Inf(1))
		}
	}
	if ledger.ZeroNodeMassColumnsMerged == 0 {
		return nil
	}
	incoming, outgoing := make([]float64, n), make([]float64, n)
	for i := 0; i < n; i++ {
		for j, v := range rewired[i*n : (i+1)*n] {
			outgoing[i] += v
			incoming[j] += v
		}
	}
	var conditional, sourceShift, targetShift compensatedMomentSum
	for i, row := range t.Rows {
		for _, p := range row {
			target := alias[p.Index]
			if target == p.Index {
				continue
			}
			d := math.Abs(positions[target] - positions[p.Index])
			if s.Mass[i] > 0 {
				conditional.Add(p.Weight)
			}
			sourceShift.Add(outgoing[i] * p.Weight * d)
			targetShift.Add(incoming[i] * p.Weight * d)
			t.Dense[i*n+target] += p.Weight
			t.Dense[i*n+p.Index] = 0
		}
	}
	ledger.ZeroNodeMassMergedConditionalProbability = conditional.Value()
	ledger.ZeroNodeMassSourceEdgeDisplacement = sourceShift.Value()
	ledger.ZeroNodeMassTargetEdgeDisplacement = targetShift.Value()
	// Rebuild from the common map and normalize only floating-point row-sum
	// error, as in the ordinary transition assembly.
	t.NonZeros = 0
	for i := 0; i < n; i++ {
		row := t.Dense[i*n : (i+1)*n]
		var total compensatedMomentSum
		for _, p := range row {
			total.Add(p)
		}
		if total.Value() <= 0 {
			return fmt.Errorf("underflow repair emptied source row %d", i)
		}
		ledger.MaxProbabilityNormalization = max(ledger.MaxProbabilityNormalization, math.Abs(total.Value()-1))
		t.Rows[i] = t.Rows[i][:0]
		for j, p := range row {
			if p > 0 {
				p /= total.Value()
				row[j] = p
				t.Rows[i] = append(t.Rows[i], numerics.TransitionEntry{Index: j, Weight: p})
				t.NonZeros++
			}
		}
	}
	return nil
}

func (s *Solver) refreshProjectionDiagnostics(t *numerics.SparseTransition, positions []float64, ledger *Ledger) {
	ledger.WeightedAbsRowMeanResidual, ledger.MaxRowMeanResidual = 0, 0
	ledger.WeightedAbsRowSecondResidual, ledger.MaxRowSecondResidual = 0, 0
	for i, row := range t.Rows {
		var first, second compensatedMomentSum
		for _, p := range row {
			first.Add(p.Weight * positions[p.Index])
			second.Add(p.Weight * positions[p.Index] * positions[p.Index])
		}
		ledger.SourceProjectedFirst[i], ledger.SourceProjectedSecond[i] = first.Value(), second.Value()
		if s.Mass[i] > 0 {
			r1 := math.Abs(first.Value() - ledger.SourceExpectedFirst[i])
			r2 := math.Abs(second.Value() - ledger.SourceExpectedSecond[i])
			ledger.WeightedAbsRowMeanResidual += s.Mass[i] * r1
			ledger.WeightedAbsRowSecondResidual += s.Mass[i] * r2
			ledger.MaxRowMeanResidual = max(ledger.MaxRowMeanResidual, r1)
			ledger.MaxRowSecondResidual = max(ledger.MaxRowSecondResidual, r2)
		}
	}
}
