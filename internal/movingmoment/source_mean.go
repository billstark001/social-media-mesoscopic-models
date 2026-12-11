package movingmoment

import "math"

// CompressBinSourceMean retains the positions and aggregate two-node law of
// CompressBin, changing only its coupling to old sources. For fixed supports
// a<b, a source with bin probability p and first moment f would put
// q*=(b*p-f)/(b-a) on a to preserve its mean. Clip q* to [0,p], then change all
// lower probabilities in the single direction needed to restore the original
// aggregate lower mass. Decreases are proportional to current lower probability;
// increases are proportional to remaining upper probability.
//
// This minimizes the node-mass-weighted L1 source first-moment error among all
// positive couplings having these same two positions and aggregate masses.
// It is not an equivalent optimization: the node law is unchanged to rounding,
// but its common node/edge transition, hence the edge joint law, can change.
// Neither conditional second moments nor the full edge law are preserved.
func CompressBinSourceMean(left, right float64, sourceMass []float64, incoming []IncomingAtom) (BinCompression, error) {
	var workspace compressionWorkspace
	return compressBinSourceMean(left, right, sourceMass, incoming, &workspace)
}

func compressBinSourceMean(left, right float64, sourceMass []float64, incoming []IncomingAtom, workspace *compressionWorkspace) (BinCompression, error) {
	out, err := compressBin(left, right, sourceMass, incoming, false, workspace)
	if err != nil || out.Positions[0] == out.Positions[1] {
		return out, err
	}
	// Preserve the exact existing representation and source labels whenever
	// the complete positive incoming law already has at most two positions.
	var seen [2]float64
	distinct := 0
	maxExponent, hasPositive := 0, false
	for _, r := range incoming {
		m, e := positiveProductParts(sourceMass[r.Source], r.Prob)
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
		m, e := positiveProductParts(mass, probability)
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
