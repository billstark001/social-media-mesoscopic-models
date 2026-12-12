// Independent frozen v2 oracle. Production functions copied verbatim except names.
// moments.go SHA256: 13ef293c995f259315c1c31b57235b1d409d4ba3f26eacccd4e01ed534219e53
// linear_hull.go SHA256: b0eb4d49a2e31fd15845469e3b379bce7fca60e6ec24b15877ea427a6f804020
// source_mean.go SHA256: 0400ddc91b365f1bb934a4416e98a06b78c8050cab769a074163d767afa46e35
package movingmoment

import (
	"fmt"
	"math"
	"slices"
)

// Frozen old helper: production positiveProductParts may be optimized independently.
func campaignBaselinePositiveProductParts(a, b float64) (mantissa float64, exponent int) {
	if a == 0 || b == 0 {
		return 0, 0
	}
	ma, ea := math.Frexp(a)
	mb, eb := math.Frexp(b)
	mantissa, exponent = ma*mb, ea+eb
	if mantissa < .5 {
		mantissa *= 2
		exponent--
	}
	return
}

func campaignBaselineCompressBin(left, right float64, sourceMass []float64, incoming []IncomingAtom, incomingHull bool, workspace *compressionWorkspace) (BinCompression, error) {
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
		r.mantissa, r.exponent = campaignBaselinePositiveProductParts(mass, record.Prob)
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
	// distinct counts positive mathematical weights only. Zero source mass or
	// zero probability records may still carry another position and contribute
	// source-conditional diagnostics; keep their original sorted path.
	alreadySupported := distinct == 1 || distinct == 2
	if alreadySupported {
		for _, record := range records {
			if record.X != support[0] && (distinct != 2 || record.X != support[1]) {
				alreadySupported = false
				break
			}
		}
	}
	if alreadySupported {
		// One original-order pass for one support, or low then high stable
		// filters for two supports. These are exactly the stable-sort groups.
		// Interleaving independent accumulators preserves each one's add order.
		var consumed compensatedMomentSum
		for side := 0; side < distinct; side++ {
			fraction := 1.
			if side == 1 {
				fraction = 0
			}
			var groupMass compensatedMomentSum
			for _, record := range records {
				if record.X != support[side] {
					continue
				}
				groupMass.Add(record.scaledMass)
				lo := record.Prob * fraction
				hi := record.Prob - lo
				lower[record.Source].Add(lo)
				upper[record.Source].Add(hi)
				inputProb[record.Source].Add(record.Prob)
				firstResidual[record.Source].Add(lo*(positions[0]-record.X) + hi*(positions[1]-record.X))
				secondResidual[record.Source].Add(lo*(positions[0]-record.X)*(positions[0]+record.X) + hi*(positions[1]-record.X)*(positions[1]+record.X))
			}
			consumed.Add(groupMass.Value())
		}
	} else {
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
	}
	var outputMass, outputScaled [2]compensatedMomentSum
	for source := range sourceMass {
		lo, hi := lower[source].Value(), upper[source].Value()
		for slot, probability := range [2]float64{lo, hi} {
			if probability > 0 {
				out.Entries = append(out.Entries, CompressionEntry{source, slot, probability})
				outputMass[slot].Add(sourceMass[source] * probability)
				m, e := campaignBaselinePositiveProductParts(sourceMass[source], probability)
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

func campaignBaselineLinearHull(left, right float64, sourceMass []float64, incoming []IncomingAtom, workspace *compressionWorkspace) (BinCompression, error) {
	var out BinCompression
	if !(right > left) || math.IsNaN(left) || math.IsNaN(right) || math.IsInf(left, 0) || math.IsInf(right, 0) {
		return out, fmt.Errorf("invalid compression interval")
	}
	h, center := right-left, left+(right-left)/2
	eps := math.Nextafter(1, 2) - 1
	tolX := 64 * eps * math.Max(h, math.Max(math.Abs(left), math.Abs(right)))
	records := workspace.incomingRecords(len(incoming))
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
		r.mantissa, r.exponent = campaignBaselinePositiveProductParts(mass, record.Prob)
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
		return campaignBaselineCompressBin(left, right, sourceMass, incoming, true, workspace)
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
				m, e := campaignBaselinePositiveProductParts(sourceMass[source], probability)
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

func campaignBaselineSourceMean(left, right float64, sourceMass []float64, incoming []IncomingAtom, workspace *compressionWorkspace) (BinCompression, error) {
	out, err := campaignBaselineCompressBin(left, right, sourceMass, incoming, false, workspace)
	if err != nil || out.Positions[0] == out.Positions[1] {
		return out, err
	}
	// Preserve the exact existing representation and source labels whenever
	// the complete positive incoming law already has at most two positions.
	var seen [2]float64
	distinct := 0
	maxExponent, hasPositive := 0, false
	for _, r := range incoming {
		m, e := campaignBaselinePositiveProductParts(sourceMass[r.Source], r.Prob)
		if m == 0 {
			continue
		}
		if !hasPositive || e > maxExponent {
			maxExponent = e
		}
		hasPositive = true
		if distinct == 0 {
			seen[0], distinct = r.X, 1
		} else if distinct == 1 && r.X != seen[0] {
			seen[1], distinct = r.X, 2
		} else if distinct == 2 && r.X != seen[0] && r.X != seen[1] {
			distinct = 3
		}
	}
	if distinct <= 2 {
		return out, nil
	}
	a, b := out.Positions[0], out.Positions[1]
	span := b - a
	center := out.Mean
	n := len(sourceMass)
	sums := workspace.sourceSums(n)
	input, idealLower, idealUpper := sums[0], sums[1], sums[2]
	firstFromA, secondFromA := sums[3], sums[4]
	for _, r := range incoming {
		input[r.Source].Add(r.Prob)
		if r.X >= a && r.X <= b {
			// Direct distances retain a tiny positive endpoint leaf that a
			// subtraction of two O(1) centered leaves could cancel.
			idealLower[r.Source].Add(r.Prob * ((b - r.X) / span))
			idealUpper[r.Source].Add(r.Prob * ((r.X - a) / span))
		} else {
			// Keep the central offset as a separate compensated leaf. When
			// a tiny source has a broad law but common supports are narrow,
			// b-x can erase b and cancel both ideal leaves to zero. Divide
			// before multiplying so p*(b-center) cannot first underflow.
			idealLower[r.Source].Add(r.Prob * ((b - center) / span))
			idealLower[r.Source].Add(r.Prob * ((center - r.X) / span))
			idealUpper[r.Source].Add(r.Prob * ((center - a) / span))
			idealUpper[r.Source].Add(r.Prob * ((r.X - center) / span))
		}
		firstFromA[r.Source].Add(r.Prob * (r.X - center))
		firstFromA[r.Source].Add(r.Prob * (center - a))
		secondFromA[r.Source].Add(r.Prob * (r.X - center) * (r.X + center))
		secondFromA[r.Source].Add(r.Prob * (center - a) * (center + a))
	}
	scaledProduct := func(mass, probability float64) float64 {
		m, e := campaignBaselinePositiveProductParts(mass, probability)
		if m == 0 {
			return 0
		}
		return math.Ldexp(m, e-maxExponent)
	}
	var originalScaled [2]compensatedMomentSum
	for _, entry := range out.Entries {
		originalScaled[entry.Slot].Add(scaledProduct(sourceMass[entry.Source], entry.Prob))
	}
	probabilities := workspace.sourceProbabilities(n)
	lo, hi := probabilities[0], probabilities[1]
	var lowerScaled, upperScaled compensatedMomentSum
	for i := range sourceMass {
		p, q, r := input[i].Value(), idealLower[i].Value(), idealUpper[i].Value()
		if q <= 0 {
			lo[i], hi[i] = 0, p
		} else if r <= 0 {
			lo[i], hi[i] = p, 0
		} else {
			// Keep both centered leaves directly. Subtraction from p would
			// erase a representable positive leaf when the other rounds to p.
			lo[i], hi[i] = math.Min(p, q), math.Min(p, r)
		}
		lowerScaled.Add(scaledProduct(sourceMass[i], lo[i]))
		upperScaled.Add(scaledProduct(sourceMass[i], hi[i]))
	}
	target := originalScaled[0].Value()
	current := lowerScaled.Value()
	if current > target {
		keep, move := target/current, (current-target)/current
		for i := range lo {
			removed := lo[i] * move
			lo[i] *= keep
			hi[i] += removed
		}
	} else if current < target && upperScaled.Value() > 0 {
		capacity := upperScaled.Value()
		needed := math.Min(capacity, target-current)
		move, keep := needed/capacity, (capacity-needed)/capacity
		for i := range lo {
			added := hi[i] * move
			hi[i] *= keep
			lo[i] += added
		}
	}
	out.Entries, out.Residuals = nil, nil
	var outputMass, outputScaled [2]compensatedMomentSum
	for i := range sourceMass {
		for slot, probability := range [2]float64{lo[i], hi[i]} {
			if probability > 0 {
				out.Entries = append(out.Entries, CompressionEntry{i, slot, probability})
				outputMass[slot].Add(sourceMass[i] * probability)
				outputScaled[slot].Add(scaledProduct(sourceMass[i], probability))
			}
		}
		if input[i].Value() > 0 {
			massResidual := lo[i] + hi[i] - input[i].Value()
			firstResidual := hi[i]*span - firstFromA[i].Value() + a*massResidual
			secondResidual := hi[i]*span*(b+a) - secondFromA[i].Value() + a*a*massResidual
			out.Residuals = append(out.Residuals, SourceProjectionResidual{i, massResidual, firstResidual, secondResidual})
		}
	}
	s0, s1 := outputScaled[0].Value(), outputScaled[1].Value()
	out.Masses = [2]float64{outputMass[0].Value(), outputMass[1].Value()}
	out.Weights = [2]float64{s0 / (s0 + s1), s1 / (s0 + s1)}
	cellCenter := left + (right-left)/2
	d0, d1 := a-cellCenter, b-cellCenter
	delta0, delta1 := s0-originalScaled[0].Value(), s1-originalScaled[1].Value()
	out.NodeMomentResidual[0] += math.Ldexp(delta0+delta1, maxExponent)
	out.NodeMomentResidual[1] += math.Ldexp(delta0*d0+delta1*d1, maxExponent)
	out.NodeMomentResidual[2] += math.Ldexp(delta0*d0*d0+delta1*d1*d1, maxExponent)
	return out, nil
}
