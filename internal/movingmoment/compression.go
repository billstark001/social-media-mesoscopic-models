package movingmoment

import (
	"fmt"
	"math"
	"smp-meso/numerics"
)

func (s *Solver) compressAndTransport(ledger Ledger, rewired []float64) error {
	n := len(s.Mass)
	newX, plannedMass := make([]float64, n), make([]float64, n)
	dense := s.transitionDense
	clear(dense)
	ledger.PerBin = make([]BinLedger, s.Config.Bins)
	results, errors := s.collectBinCompressions(s.compressionWorkers)
	for bin := 0; bin < s.Config.Bins; bin++ {
		result, err := results[bin], errors[bin]
		if err != nil {
			return fmt.Errorf("compress bin %d: %w", bin, err)
		}
		if s.Config.Packets == 1 && result.Mass > 0 {
			result.Positions = [2]float64{result.Mean, result.Mean}
			result.Masses = [2]float64{result.Mass, 0}
			result.Weights = [2]float64{1, 0}
			result.NodeMomentResidual = [3]float64{0, 0, -result.Mass * result.Variance}
			for k := range result.Entries {
				result.Entries[k].Slot = 0
			}
		}
		for side := 0; side < 2; side++ {
			newX[2*bin+side] = result.Positions[side]
			plannedMass[2*bin+side] = result.Masses[side]
		}
		for _, entry := range result.Entries {
			if entry.Prob > 0 {
				dense[entry.Source*n+2*bin+entry.Slot] += entry.Prob
			}
		}
		ledger.PerBin[bin] = BinLedger{Bin: bin, Mass: result.Mass, Mean: result.Mean, Variance: result.Variance, Positions: result.Positions, Masses: result.Masses, NodeMomentResidual: result.NodeMomentResidual, WeightedProductUnderflows: result.WeightedProductUnderflows, ScaledWeightUnderflows: result.ScaledWeightUnderflows}
		ledger.WeightedProductUnderflows += result.WeightedProductUnderflows
		ledger.ScaledWeightUnderflows += result.ScaledWeightUnderflows
		ledger.MaxBinMassResidual = max(ledger.MaxBinMassResidual, math.Abs(result.NodeMomentResidual[0]))
		ledger.MaxBinFirstResidual = max(ledger.MaxBinFirstResidual, math.Abs(result.NodeMomentResidual[1]))
		ledger.MaxBinSecondResidual = max(ledger.MaxBinSecondResidual, math.Abs(result.NodeMomentResidual[2]))
	}
	// Equal active positions cannot retain separate edge-label classes.
	alias := make([]int, n)
	seen := map[float64]int{}
	for j, mass := range plannedMass {
		alias[j] = j
		if mass == 0 {
			continue
		}
		if other, ok := seen[newX[j]]; ok {
			alias[j] = other
			ledger.ExactDuplicatesMerged++
		} else {
			seen[newX[j]] = j
		}
	}
	if ledger.ExactDuplicatesMerged > 0 {
		for i := 0; i < n; i++ {
			row := dense[i*n : (i+1)*n]
			for j, target := range alias {
				if target != j {
					row[target] += row[j]
					row[j] = 0
				}
			}
		}
	}
	rows := make([][]numerics.TransitionEntry, n)
	nonzeros := 0
	ledger.SourceProjectedFirst = make([]float64, n)
	ledger.SourceProjectedSecond = make([]float64, n)
	for i := 0; i < n; i++ {
		row := dense[i*n : (i+1)*n]
		if s.Mass[i] == 0 {
			clear(row)
			row[alias[i]] = 1
			// Preserve the same identity row and compensated moment leaves as
			// the full scan, including signed zero, for exactly zero mass only.
			weight := 1.0
			rows[i] = append(rows[i], numerics.TransitionEntry{Index: alias[i], Weight: weight})
			var first, second compensatedMomentSum
			first.Add(weight * newX[alias[i]])
			second.Add(weight * newX[alias[i]] * newX[alias[i]])
			ledger.SourceProjectedFirst[i], ledger.SourceProjectedSecond[i] = first.Value(), second.Value()
			ledger.MaxProbabilityNormalization = max(ledger.MaxProbabilityNormalization, 0.)
			nonzeros++
			continue
		}
		var total compensatedMomentSum
		for _, p := range row {
			if p < 0 || math.IsNaN(p) || math.IsInf(p, 0) {
				return fmt.Errorf("invalid transition row %d", i)
			}
			total.Add(p)
		}
		if total.Value() <= 0 {
			return fmt.Errorf("empty transition source %d", i)
		}
		ledger.MaxProbabilityNormalization = max(ledger.MaxProbabilityNormalization, math.Abs(total.Value()-1))
		var first, second compensatedMomentSum
		for j, p := range row {
			if p == 0 {
				continue
			}
			p /= total.Value()
			row[j] = p
			rows[i] = append(rows[i], numerics.TransitionEntry{Index: j, Weight: p})
			first.Add(p * newX[j])
			second.Add(p * newX[j] * newX[j])
			nonzeros++
		}
		ledger.SourceProjectedFirst[i], ledger.SourceProjectedSecond[i] = first.Value(), second.Value()
		if s.Mass[i] > 0 {
			r1 := first.Value() - ledger.SourceExpectedFirst[i]
			r2 := second.Value() - ledger.SourceExpectedSecond[i]
			ledger.WeightedAbsRowMeanResidual += s.Mass[i] * math.Abs(r1)
			ledger.WeightedAbsRowSecondResidual += s.Mass[i] * math.Abs(r2)
			ledger.MaxRowMeanResidual = max(ledger.MaxRowMeanResidual, math.Abs(r1))
			ledger.MaxRowSecondResidual = max(ledger.MaxRowSecondResidual, math.Abs(r2))
		}
	}
	transition := &numerics.SparseTransition{Size: n, Rows: rows, Dense: dense, NonZeros: nonzeros}
	if err := s.repairUnrepresentableDestinations(transition, newX, rewired, &ledger); err != nil {
		return err
	}
	if ledger.ZeroNodeMassColumnsMerged > 0 {
		s.refreshProjectionDiagnostics(transition, newX, &ledger)
	}
	s.LastTransition = transition
	numerics.TransportPositiveNodeEdges(s.massNext, s.edgeNext, s.scratch, s.Mass, rewired, transition, s.transportWorkers)
	s.X = newX
	s.Mass, s.massNext = s.massNext, s.Mass
	s.Edge, s.edgeNext = s.edgeNext, s.Edge
	s.structureReady = false
	ledger.Compressed = nodeTotals(s.X, s.Mass)
	s.MaxNodeFirstResidual = max(s.MaxNodeFirstResidual, math.Abs(ledger.Compressed.First-ledger.Postclip.First))
	s.MaxNodeSecondResidual = max(s.MaxNodeSecondResidual, math.Abs(ledger.Compressed.Second-ledger.Postclip.Second))
	s.MaxWeightedRowMeanResidual = max(s.MaxWeightedRowMeanResidual, ledger.WeightedAbsRowMeanResidual)
	s.MaxRowMeanResidual = max(s.MaxRowMeanResidual, ledger.MaxRowMeanResidual)
	s.MaxWeightedRowSecondResidual = max(s.MaxWeightedRowSecondResidual, ledger.WeightedAbsRowSecondResidual)
	s.MaxRowSecondResidual = max(s.MaxRowSecondResidual, ledger.MaxRowSecondResidual)
	s.MaxProbabilityNormalization = max(s.MaxProbabilityNormalization, ledger.MaxProbabilityNormalization)
	s.WeightedProductUnderflows += ledger.WeightedProductUnderflows
	s.ScaledWeightUnderflows += ledger.ScaledWeightUnderflows
	s.ZeroNodeMassColumnsMerged += ledger.ZeroNodeMassColumnsMerged
	s.ZeroNodeMassMergedConditionalProbability += ledger.ZeroNodeMassMergedConditionalProbability
	s.ZeroNodeMassWeightedMassUpperBound += ledger.ZeroNodeMassWeightedMassUpperBound
	s.ZeroNodeMassFirstMomentUpperBound += ledger.ZeroNodeMassFirstMomentUpperBound
	s.ZeroNodeMassSecondMomentUpperBound += ledger.ZeroNodeMassSecondMomentUpperBound
	s.ZeroNodeMassMaxDistance = max(s.ZeroNodeMassMaxDistance, ledger.ZeroNodeMassMaxDistance)
	s.ZeroNodeMassSourceEdgeDisplacement += ledger.ZeroNodeMassSourceEdgeDisplacement
	s.ZeroNodeMassTargetEdgeDisplacement += ledger.ZeroNodeMassTargetEdgeDisplacement
	s.LastLedger = ledger
	if err := s.Validate(); err != nil {
		return err
	}
	s.RewiringRoundoff.add(ledger.RewiringRoundoff)
	return nil
}
