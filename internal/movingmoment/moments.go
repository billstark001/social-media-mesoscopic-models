package movingmoment

import (
	"fmt"
	"math"
)

type IncomingAtom struct {
	Source  int
	X, Prob float64
}

type CompressionEntry struct {
	Source, Slot int
	Prob         float64
}

// Residuals are conditional on one old source, output minus input; weighting
// them by source node mass gives the aggregate node projection error.
type SourceProjectionResidual struct {
	Source              int
	Mass, First, Second float64
}

type BinCompression struct {
	Positions, Weights, Masses [2]float64
	Mass, Mean, Variance       float64
	Entries                    []CompressionEntry
	Residuals                  []SourceProjectionResidual
	// Node moment residuals use 1, X-cellCenter, (X-cellCenter)^2.
	NodeMomentResidual [3]float64
	// Diagnostics only: positive conditional probabilities are never pruned.
	WeightedProductUnderflows, ScaledWeightUnderflows int
}

type compensatedMomentSum struct{ sum, correction float64 }

func (s *compensatedMomentSum) Add(x float64) {
	t := s.sum + x
	if math.Abs(s.sum) >= math.Abs(x) {
		s.correction += (s.sum - t) + x
	} else {
		s.correction += (x - t) + s.sum
	}
	s.sum = t
}

// AddNonnegative uses the same Neumaier correction as Add. When all leaves
// are nonnegative, the running sum is nonnegative too, so the absolute-value
// comparisons can use their original operands without changing the branch.
func (s *compensatedMomentSum) AddNonnegative(x float64) {
	t := s.sum + x
	if s.sum >= x {
		s.correction += (s.sum - t) + x
	} else {
		s.correction += (x - t) + s.sum
	}
	s.sum = t
}
func (s compensatedMomentSum) Value() float64 { return s.sum + s.correction }

// BoundedTwoNodeRule returns normalized weights (or both zero for zero mass).
// It matches the specified mean and variance on [left,right]. At zero variance
// only slot0 is active, so coincident positions do not become hidden classes.
func BoundedTwoNodeRule(left, right, mass, mean, variance float64) ([2]float64, [2]float64, error) {
	var positions, weights [2]float64
	if math.IsNaN(left) || math.IsNaN(right) || math.IsInf(left, 0) || math.IsInf(right, 0) || right <= left || mass < 0 || math.IsNaN(mass) || math.IsInf(mass, 0) {
		return positions, weights, fmt.Errorf("invalid bounded rule interval/mass")
	}
	h := right - left
	if mass == 0 {
		positions = [2]float64{left + h/2, left + h/2}
		return positions, weights, nil
	}
	if math.IsNaN(mean) || math.IsInf(mean, 0) || math.IsNaN(variance) || math.IsInf(variance, 0) {
		return positions, weights, fmt.Errorf("invalid bounded rule moments")
	}
	eps := math.Nextafter(1, 2) - 1
	tolX := 64 * eps * math.Max(h, math.Max(math.Abs(left), math.Abs(right)))
	if mean < left-tolX || mean > right+tolX {
		return positions, weights, fmt.Errorf("cell mean %g outside [%g,%g]", mean, left, right)
	}
	mean = math.Max(left, math.Min(right, mean))
	dL, dR := mean-left, right-mean
	maximum := dL * dR
	tolV := 64 * eps * h * h
	if variance < -tolV || variance > maximum+tolV {
		return positions, weights, fmt.Errorf("cell variance %g outside [0,%g]", variance, maximum)
	}
	variance = math.Max(0, math.Min(maximum, variance))
	if variance == 0 || maximum == 0 {
		positions = [2]float64{mean, mean}
		weights = [2]float64{1, 0}
		return positions, weights, nil
	}
	r := math.Sqrt(variance / maximum)
	positions = [2]float64{math.Max(left, mean-r*dL), math.Min(right, mean+r*dR)}
	weights = [2]float64{dR / h, dL / h}
	if positions[0] == positions[1] {
		weights = [2]float64{1, 0}
	}
	return positions, weights, nil
}

// positiveProductParts forms a*b without ever forming a subnormal product.
// The represented product is mantissa*2^exponent, with 0.5 <= mantissa < 1.
func positiveProductParts(a, b float64) (mantissa float64, exponent int) {
	if a == 0 || b == 0 {
		return 0, 0
	}
	aBits, bBits := math.Float64bits(a), math.Float64bits(b)
	aExponent, bExponent := int((aBits>>52)&0x7ff), int((bBits>>52)&0x7ff)
	if aExponent > 0 && aExponent < 0x7ff && bExponent > 0 && bExponent < 0x7ff {
		// For normal binary64 inputs, Frexp only changes the exponent bits.
		// Keep the same two fractions and product while avoiding its repeated
		// zero, non-finite and subnormal normalization checks per packet.
		const exponentMask = uint64(0x7ff) << 52
		const halfExponent = uint64(0x3fe) << 52
		ma := math.Float64frombits(aBits&^exponentMask | halfExponent)
		mb := math.Float64frombits(bBits&^exponentMask | halfExponent)
		mantissa, exponent = ma*mb, (aExponent-1022)+(bExponent-1022)
	} else {
		ma, ea := math.Frexp(a)
		mb, eb := math.Frexp(b)
		mantissa, exponent = ma*mb, ea+eb
	}
	if mantissa < .5 {
		mantissa *= 2
		exponent--
	}
	return
}

type scaledIncomingAtom struct {
	IncomingAtom
	mantissa, scaledMass float64
	exponent             int
}

// CompressBin creates a common positive old-source -> two-slot transition.
// Incoming records are sorted only by position. A cutoff inside an exact-X tie
// group splits every source in that group by the same fraction. If at most two
// positive-node-weight positions occur, those actual positions are retained.
// Otherwise node-weighted M0/M1/M2 determine a bounded two-node rule.
//
// Moments and quantile cuts use per-bin scaled products, including products
// below the binary64 subnormal range. Absolute output masses are still the
// sums of sourceMass*conditionalProb used by the common transport. Scaling
// changes neither those probabilities nor the source/edge transport rule.
func CompressBin(left, right float64, sourceMass []float64, incoming []IncomingAtom) (BinCompression, error) {
	var workspace compressionWorkspace
	return compressBin(left, right, sourceMass, incoming, false, &workspace)
}

// CompressBinHull uses the same positive moment/quantile map as CompressBin,
// but bounds its new supports by the positive incoming measure's actual hull.
// It is a distinct numerical representation, not an equivalent optimization.
func CompressBinHull(left, right float64, sourceMass []float64, incoming []IncomingAtom) (BinCompression, error) {
	var workspace compressionWorkspace
	return compressBin(left, right, sourceMass, incoming, true, &workspace)
}

func compressBin(left, right float64, sourceMass []float64, incoming []IncomingAtom, incomingHull bool, workspace *compressionWorkspace) (BinCompression, error) {
	var out BinCompression
	if !(right > left) || math.IsNaN(left) || math.IsNaN(right) || math.IsInf(left, 0) || math.IsInf(right, 0) {
		return out, fmt.Errorf("invalid compression interval")
	}
	h, center := right-left, left+(right-left)/2
	eps := math.Nextafter(1, 2) - 1
	tolX := 64 * eps * math.Max(h, math.Max(math.Abs(left), math.Abs(right)))
	records := workspace.incomingRecords(len(incoming))
	var absoluteMass compensatedMomentSum
	hasPositiveMass, hasZeroWeight, maxExponent := false, false, 0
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
		r.scaledMass = 0
		absolute := mass * record.Prob
		absoluteMass.AddNonnegative(absolute)
		if r.mantissa == 0 {
			hasZeroWeight = true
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
	var scaledMass, centeredFirst, rawCenteredSecond compensatedMomentSum
	if distinct == 1 {
		// Its mean/variance are already known exactly. Preserve the raw
		// second-moment leaves here, including zero-weight records, so a
		// separate variance pass is unnecessary for this case.
		for i := range records {
			r := &records[i]
			if r.mantissa != 0 {
				r.scaledMass = math.Ldexp(r.mantissa, r.exponent-maxExponent)
				if r.scaledMass == 0 {
					out.ScaledWeightUnderflows++
				}
				scaledMass.AddNonnegative(r.scaledMass)
				centeredFirst.Add(r.scaledMass * (r.X - center))
			}
			rawCenteredSecond.AddNonnegative(r.scaledMass * (r.X - center) * (r.X - center))
		}
	} else {
		for i := range records {
			r := &records[i]
			if r.mantissa == 0 {
				continue
			}
			r.scaledMass = math.Ldexp(r.mantissa, r.exponent-maxExponent)
			if r.scaledMass == 0 {
				out.ScaledWeightUnderflows++
			}
			scaledMass.AddNonnegative(r.scaledMass)
			centeredFirst.Add(r.scaledMass * (r.X - center))
		}
	}
	totalScaled := scaledMass.Value()
	out.Mean = center + centeredFirst.Value()/totalScaled
	if distinct == 1 {
		out.Mean = support[0]
	}
	var centeredVariance compensatedMomentSum
	if distinct != 1 {
		for _, r := range records {
			centeredVariance.AddNonnegative(r.scaledMass * (r.X - out.Mean) * (r.X - out.Mean))
			rawCenteredSecond.AddNonnegative(r.scaledMass * (r.X - center) * (r.X - center))
		}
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
				sideMass[0].AddNonnegative(r.scaledMass)
			} else if r.X == support[1] {
				sideMass[1].AddNonnegative(r.scaledMass)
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
	// The representable case needs only the original order within each X
	// group. Replay one group directly, or two stable filters, instead of
	// sorting all packets. Zero-node-weight records can lie elsewhere, so
	// distinct alone does not establish that this reproduces the full sort.
	onSupport := distinct <= 2
	// At extreme public-API positions, a zero projection leaf can multiply
	// an overflowing position sum/difference. Retain the general arithmetic
	// there, including its non-finite result, rather than suppressing that leaf.
	if math.Max(math.Abs(positions[0]), math.Abs(positions[1])) > math.MaxFloat64/2 {
		onSupport = false
	}
	if onSupport && hasZeroWeight {
		for _, record := range records {
			if record.X != support[0] && (distinct != 2 || record.X != support[1]) {
				onSupport = false
				break
			}
		}
	}
	if onSupport {
		for side := 0; side < distinct; side++ {
			for _, record := range records {
				if distinct == 2 && record.X != support[side] {
					continue
				}
				// A representable packet maps to its actual X. Its opposite
				// probability and both projection residuals are exactly zero.
				// Positive accumulators start at +0, so these zero leaves do
				// not alter their represented sums or signed-zero results.
				if side == 0 {
					lower[record.Source].AddNonnegative(record.Prob)
				} else {
					upper[record.Source].AddNonnegative(record.Prob)
				}
				if distinct == 2 {
					inputProb[record.Source].AddNonnegative(record.Prob)
				}
			}
		}
		if distinct == 1 {
			// The complete input and lower output have identical probability
			// leaves in identical order. Reuse that accumulator verbatim.
			inputProb = lower
		}
	} else {
		workspace.sortIncomingRecords(records)
		target := totalScaled * weights[0]
		var consumed compensatedMomentSum
		for start := 0; start < len(records); {
			end := start + 1
			for end < len(records) && records[end].X == records[start].X {
				end++
			}
			groupMass := records[start].scaledMass
			if end-start > 1 {
				var groupSum compensatedMomentSum
				for _, record := range records[start:end] {
					groupSum.AddNonnegative(record.scaledMass)
				}
				groupMass = groupSum.Value()
			}
			fraction := 1.
			if distinct <= 2 {
				// For an already representable measure, do not mix old labels.
				if distinct == 2 && records[start].X > support[0] {
					fraction = 0
				}
			} else if weights[1] == 0 {
				fraction = 1
			} else if groupMass > 0 {
				fraction = math.Max(0, math.Min(1, (target-consumed.Value())/groupMass))
			} else if consumed.Value() >= target {
				fraction = 0
			}
			for _, record := range records[start:end] {
				lo := record.Prob * fraction
				hi := record.Prob - lo
				lower[record.Source].AddNonnegative(lo)
				upper[record.Source].AddNonnegative(hi)
				inputProb[record.Source].AddNonnegative(record.Prob)
				firstResidual[record.Source].Add(lo*(positions[0]-record.X) + hi*(positions[1]-record.X))
				secondResidual[record.Source].Add(lo*(positions[0]-record.X)*(positions[0]+record.X) + hi*(positions[1]-record.X)*(positions[1]+record.X))
			}
			consumed.AddNonnegative(groupMass)
			start = end
		}
	}
	var outputMass, outputScaled [2]compensatedMomentSum
	for source := range sourceMass {
		lo, hi := lower[source].Value(), upper[source].Value()
		for slot, probability := range [2]float64{lo, hi} {
			if probability > 0 {
				out.Entries = append(out.Entries, CompressionEntry{source, slot, probability})
				outputMass[slot].AddNonnegative(sourceMass[source] * probability)
				m, e := positiveProductParts(sourceMass[source], probability)
				if m > 0 {
					outputScaled[slot].AddNonnegative(math.Ldexp(m, e-maxExponent))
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
