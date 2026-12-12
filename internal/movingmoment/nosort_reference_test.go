// Test-only oracle copied verbatim from the frozen a651 baseline.
// Baseline moments.go SHA256: 66b1af5893c0b89b6dd5dd0b2133c0955e901f59c10989a2e53306e9a7a235b4
package movingmoment

import (
	"fmt"
	"math"
	"slices"
)

func legacySortedCompressBin(left, right float64, sourceMass []float64, incoming []IncomingAtom, incomingHull bool, workspace *compressionWorkspace) (BinCompression, error) {
	var out BinCompression
	if !(right > left) || math.IsNaN(left) || math.IsNaN(right) || math.IsInf(left, 0) || math.IsInf(right, 0) {
		return out, fmt.Errorf("invalid compression interval")
	}
	h, center := right-left, left+(right-left)/2
	eps := math.Nextafter(1, 2) - 1
	tolX := 64 * eps * math.Max(h, math.Max(math.Abs(left), math.Abs(right)))
	records := workspace.incomingRecords(len(incoming))
	var absoluteMass compensatedMomentSum
	hasPositiveMass, maxExponent := false, 0
	var support [2]float64
	distinct := 0
	inputMin, inputMax := math.Inf(1), math.Inf(-1)
	for i, record := range incoming {
		if record.Source < 0 || record.Source >= len(sourceMass) || record.Prob < 0 || math.IsNaN(record.Prob) || math.IsInf(record.Prob, 0) || math.IsNaN(record.X) || math.IsInf(record.X, 0) {
			return out, fmt.Errorf("invalid incoming atom")
		}
		mass := sourceMass[record.Source]
		if mass < 0 || math.IsNaN(mass) || math.IsInf(mass, 0) {
			return out, fmt.Errorf("invalid source mass")
		}
		if record.X < left-tolX || record.X > right+tolX {
			return out, fmt.Errorf("incoming atom %g outside [%g,%g]", record.X, left, right)
		}
		r := &records[i]
		r.IncomingAtom = record
		r.mantissa, r.exponent = positiveProductParts(mass, record.Prob)
		absolute := mass * record.Prob
		absoluteMass.Add(absolute)
		if r.mantissa == 0 {
			continue
		}
		if absolute == 0 {
			out.WeightedProductUnderflows++
		}
		if !hasPositiveMass || r.exponent > maxExponent {
			maxExponent = r.exponent
		}
		hasPositiveMass = true
		inputMin, inputMax = math.Min(inputMin, record.X), math.Max(inputMax, record.X)
		if distinct == 0 {
			support[0], distinct = record.X, 1
		} else if distinct == 1 && record.X != support[0] {
			support[1], distinct = record.X, 2
		} else if distinct == 2 && record.X != support[0] && record.X != support[1] {
			distinct = 3
		}
	}
	out.Mass = absoluteMass.Value()
	if !hasPositiveMass {
		out.Positions = [2]float64{center, center}
		return out, nil
	}
	if incomingHull {
		center = inputMin + (inputMax-inputMin)/2
	}
	var scaledMass, centeredFirst compensatedMomentSum
	for i := range records {
		r := &records[i]
		if r.mantissa == 0 {
			continue
		}
		r.scaledMass = math.Ldexp(r.mantissa, r.exponent-maxExponent)
		if r.scaledMass == 0 {
			out.ScaledWeightUnderflows++
		}
		scaledMass.Add(r.scaledMass)
		centeredFirst.Add(r.scaledMass * (r.X - center))
	}
	totalScaled := scaledMass.Value()
	out.Mean = center + centeredFirst.Value()/totalScaled
	if distinct == 1 {
		out.Mean = support[0]
	}
	var centeredVariance, rawCenteredSecond compensatedMomentSum
	for _, r := range records {
		centeredVariance.Add(r.scaledMass * (r.X - out.Mean) * (r.X - out.Mean))
		rawCenteredSecond.Add(r.scaledMass * (r.X - center) * (r.X - center))
	}
	out.Variance = centeredVariance.Value() / totalScaled
	var positions, weights [2]float64
	if distinct == 1 {
		out.Variance = 0
		positions, weights = [2]float64{support[0], support[0]}, [2]float64{1, 0}
	} else if distinct == 2 {
		if support[0] > support[1] {
			support[0], support[1] = support[1], support[0]
		}
		var sideMass [2]compensatedMomentSum
		for _, r := range records {
			if r.X == support[0] {
				sideMass[0].Add(r.scaledMass)
			} else if r.X == support[1] {
				sideMass[1].Add(r.scaledMass)
			}
		}
		positions = support
		weights = [2]float64{sideMass[0].Value() / totalScaled, sideMass[1].Value() / totalScaled}
	} else {
		var err error
		ruleLeft, ruleRight := left, right
		if incomingHull {
			ruleLeft, ruleRight = inputMin, inputMax
		}
		ruleVariance := out.Variance
		if incomingHull {
			// An extremely unequal positive cloud can have a representable
			// variance while its rounded mean coincides with an endpoint.
			// Account for absolute-position rounding in the feasible-variance
			// bound; the actual moment loss remains in NodeMomentResidual.
			boundedMean := math.Max(ruleLeft, math.Min(ruleRight, out.Mean))
			maximum := (boundedMean - ruleLeft) * (ruleRight - boundedMean)
			roundoff := 64 * eps * math.Max(ruleRight-ruleLeft, math.Max(math.Abs(ruleLeft), math.Abs(ruleRight))) * (ruleRight - ruleLeft)
			if ruleVariance > maximum && ruleVariance <= maximum+roundoff {
				ruleVariance = maximum
			}
		}
		positions, weights, err = BoundedTwoNodeRule(ruleLeft, ruleRight, totalScaled, out.Mean, ruleVariance)
		if err != nil {
			return out, err
		}
	}
	out.Positions, out.Weights = positions, weights
	sums := workspace.sourceSums(len(sourceMass))
	lower, upper := sums[0], sums[1]
	inputProb, firstResidual, secondResidual := sums[2], sums[3], sums[4]
	slices.SortStableFunc(records, func(a, b scaledIncomingAtom) int {
		if a.X < b.X {
			return -1
		}
		if a.X > b.X {
			return 1
		}
		return 0
	})
	target := totalScaled * weights[0]
	var consumed compensatedMomentSum
	for start := 0; start < len(records); {
		end := start + 1
		for end < len(records) && records[end].X == records[start].X {
			end++
		}
		var groupMass compensatedMomentSum
		for _, record := range records[start:end] {
			groupMass.Add(record.scaledMass)
		}
		fraction := 1.
		if distinct <= 2 {
			// For an already representable measure, do not mix old labels.
			if distinct == 2 && records[start].X > support[0] {
				fraction = 0
			}
		} else if weights[1] == 0 {
			fraction = 1
		} else if groupMass.Value() > 0 {
			fraction = math.Max(0, math.Min(1, (target-consumed.Value())/groupMass.Value()))
		} else if consumed.Value() >= target {
			fraction = 0
		}
		for _, record := range records[start:end] {
			lo := record.Prob * fraction
			hi := record.Prob - lo
			lower[record.Source].Add(lo)
			upper[record.Source].Add(hi)
			inputProb[record.Source].Add(record.Prob)
			firstResidual[record.Source].Add(lo*(positions[0]-record.X) + hi*(positions[1]-record.X))
			secondResidual[record.Source].Add(lo*(positions[0]-record.X)*(positions[0]+record.X) + hi*(positions[1]-record.X)*(positions[1]+record.X))
		}
		consumed.Add(groupMass.Value())
		start = end
	}
	var outputMass, outputScaled [2]compensatedMomentSum
	for source := range sourceMass {
		lo, hi := lower[source].Value(), upper[source].Value()
		for slot, probability := range [2]float64{lo, hi} {
			if probability > 0 {
				out.Entries = append(out.Entries, CompressionEntry{source, slot, probability})
				outputMass[slot].Add(sourceMass[source] * probability)
				m, e := positiveProductParts(sourceMass[source], probability)
				if m > 0 {
					outputScaled[slot].Add(math.Ldexp(m, e-maxExponent))
				}
			}
		}
		if inputProb[source].Value() > 0 {
			out.Residuals = append(out.Residuals, SourceProjectionResidual{source, lo + hi - inputProb[source].Value(), firstResidual[source].Value(), secondResidual[source].Value()})
		}
	}
	out.Masses = [2]float64{outputMass[0].Value(), outputMass[1].Value()}
	// Form residuals before returning to the absolute subnormal scale. The core
	// additionally records moments after its actual binary64 common transport.
	s0, s1 := outputScaled[0].Value(), outputScaled[1].Value()
	d0, d1 := positions[0]-center, positions[1]-center
	out.NodeMomentResidual[0] = math.Ldexp(s0+s1-totalScaled, maxExponent)
	out.NodeMomentResidual[1] = math.Ldexp(s0*d0+s1*d1-centeredFirst.Value(), maxExponent)
	out.NodeMomentResidual[2] = math.Ldexp(s0*d0*d0+s1*d1*d1-rawCenteredSecond.Value(), maxExponent)
	return out, nil
}
