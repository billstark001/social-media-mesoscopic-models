package movingmoment

import (
	"fmt"
	"math"
)

// CompressBinLinearHull is an independent numerical control. The two common
// destination supports are the positive incoming measure's minimum and maximum.
// Every incoming point is mapped barycentrically onto these endpoints. Thus
// each positive source retains its conditional mass and first moment, while
// all nodes and both edge endpoints can use the same positive transition.
//
// Unlike CompressBin and CompressBinHull, it does not preserve the second
// moment. In exact arithmetic its increase is
//
//	sum_source m_source sum_packet p_packet (x-a)(b-x),
//
// between zero and Mass*(b-a)^2/4, hence at most Mass*(right-left)^2/4.
// NodeMomentResidual[2] records that increase (with floating-point rounding).
// One or two distinct positive incoming positions retain their exact existing
// representation. No positive conditional probability is thresholded.
func CompressBinLinearHull(left, right float64, sourceMass []float64, incoming []IncomingAtom) (BinCompression, error) {
	var workspace compressionWorkspace
	return compressBinLinearHull(left, right, sourceMass, incoming, &workspace)
}

func compressBinLinearHull(left, right float64, sourceMass []float64, incoming []IncomingAtom, workspace *compressionWorkspace) (BinCompression, error) {
	var out BinCompression
	if !(right > left) || math.IsNaN(left) || math.IsNaN(right) || math.IsInf(left, 0) || math.IsInf(right, 0) {
		return out, fmt.Errorf("invalid compression interval")
	}
	h, center := right-left, left+(right-left)/2
	eps := math.Nextafter(1, 2) - 1
	tolX := 64 * eps * math.Max(h, math.Max(math.Abs(left), math.Abs(right)))
	records := workspace.incomingRecordsOverwrite(len(incoming))
	var absoluteMass compensatedMomentSum
	maxExponent := 0
	hasPositiveMass := false
	minX, maxX := math.Inf(1), math.Inf(-1)
	var support [2]float64
	distinct := 0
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
		r.scaledMass = 0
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
		minX, maxX = math.Min(minX, record.X), math.Max(maxX, record.X)
		if distinct == 0 {
			support[0], distinct = record.X, 1
		} else if distinct == 1 && record.X != support[0] {
			support[1], distinct = record.X, 2
		} else if distinct == 2 && record.X != support[0] && record.X != support[1] {
			distinct = 3
		}
	}
	if distinct <= 2 {
		// Keep the established identity rule, including exact positions and
		// conditional labels, for every already representable positive law.
		return compressBin(left, right, sourceMass, incoming, true, workspace)
	}
	out.Mass = absoluteMass.Value()
	out.Positions = [2]float64{minX, maxX}
	var totalScaled, centeredFirst, rawCenteredSecond compensatedMomentSum
	for i := range records {
		r := &records[i]
		if r.mantissa == 0 {
			continue
		}
		r.scaledMass = math.Ldexp(r.mantissa, r.exponent-maxExponent)
		if r.scaledMass == 0 {
			out.ScaledWeightUnderflows++
		}
		totalScaled.Add(r.scaledMass)
		centeredFirst.Add(r.scaledMass * (r.X - center))
		rawCenteredSecond.Add(r.scaledMass * (r.X - center) * (r.X - center))
	}
	out.Mean = center + centeredFirst.Value()/totalScaled.Value()
	var centeredVariance compensatedMomentSum
	for _, r := range records {
		centeredVariance.Add(r.scaledMass * (r.X - out.Mean) * (r.X - out.Mean))
	}
	out.Variance = centeredVariance.Value() / totalScaled.Value()
	sums := workspace.sourceSums(len(sourceMass))
	lower, upper := sums[0], sums[1]
	inputProb, firstResidual, secondResidual := sums[2], sums[3], sums[4]
	span := maxX - minX
	for _, r := range records {
		// Endpoints are represented by their exact identity leaves, retaining
		// even a positive endpoint probability below any convenient cutoff.
		lo, hi := r.Prob, 0.
		if r.X >= maxX {
			lo, hi = 0, r.Prob
		} else if r.X > minX {
			lowerFraction, upperFraction := (maxX-r.X)/span, (r.X-minX)/span
			// Form the smaller leaf directly. Computing hi=p-p*f alone
			// would erase a representable rare upper leaf when f rounds to 1.
			if lowerFraction <= upperFraction {
				lo = r.Prob * math.Max(0, math.Min(1, lowerFraction))
				hi = r.Prob - lo
			} else {
				hi = r.Prob * math.Max(0, math.Min(1, upperFraction))
				lo = r.Prob - hi
			}
		}
		lower[r.Source].Add(lo)
		upper[r.Source].Add(hi)
		inputProb[r.Source].Add(r.Prob)
		firstResidual[r.Source].Add(lo*(minX-r.X) + hi*(maxX-r.X))
		secondResidual[r.Source].Add(lo*(minX-r.X)*(minX+r.X) + hi*(maxX-r.X)*(maxX+r.X))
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
	s0, s1 := outputScaled[0].Value(), outputScaled[1].Value()
	out.Masses = [2]float64{outputMass[0].Value(), outputMass[1].Value()}
	out.Weights = [2]float64{s0 / totalScaled.Value(), s1 / totalScaled.Value()}
	d0, d1 := minX-center, maxX-center
	out.NodeMomentResidual[0] = math.Ldexp(s0+s1-totalScaled.Value(), maxExponent)
	out.NodeMomentResidual[1] = math.Ldexp(s0*d0+s1*d1-centeredFirst.Value(), maxExponent)
	out.NodeMomentResidual[2] = math.Ldexp(s0*d0*d0+s1*d1*d1-rawCenteredSecond.Value(), maxExponent)
	return out, nil
}
