package movingmoment

import (
	"fmt"
	"math"
)

// RewiringRoundoffLedger describes only rows whose legacy update would be
// negative because a subnormal intermediate lost relative precision. The
// ordinary path, including positive subnormal entries, is unchanged.
type RewiringRoundoffLedger struct {
	Rows                       int     `json:"rows"`
	NegativeEntries            int     `json:"negative_entries"`
	RequestedMass              float64 `json:"requested_mass"`
	AppliedMass                float64 `json:"applied_mass"`
	FluxDifference             float64 `json:"flux_difference"`
	AbsoluteFluxDifference     float64 `json:"absolute_flux_difference"`
	RepresentedRemovedMass     float64 `json:"represented_removed_mass"`
	RepresentedGainedMass      float64 `json:"represented_gained_mass"`
	RemovedMassResidual        float64 `json:"removed_mass_residual"`
	GainedMassResidual         float64 `json:"gained_mass_residual"`
	PairMassResidual           float64 `json:"pair_mass_residual"`
	LegacyL1Difference         float64 `json:"legacy_l1_difference"`
	MaxRowL1Difference         float64 `json:"max_row_l1_difference"`
	MaxSourceMarginalResidual  float64 `json:"max_source_marginal_residual"`
	SurvivalUnderflows         int     `json:"survival_underflows"`
	SurvivalUnderflowMassBound float64 `json:"survival_underflow_mass_bound"`
}

func (l *RewiringRoundoffLedger) add(r RewiringRoundoffLedger) {
	l.Rows += r.Rows
	l.NegativeEntries += r.NegativeEntries
	l.RequestedMass += r.RequestedMass
	l.AppliedMass += r.AppliedMass
	l.FluxDifference += r.FluxDifference
	l.AbsoluteFluxDifference += r.AbsoluteFluxDifference
	l.RepresentedRemovedMass += r.RepresentedRemovedMass
	l.RepresentedGainedMass += r.RepresentedGainedMass
	l.RemovedMassResidual += r.RemovedMassResidual
	l.GainedMassResidual += r.GainedMassResidual
	l.PairMassResidual += r.PairMassResidual
	l.LegacyL1Difference += r.LegacyL1Difference
	l.MaxRowL1Difference = max(l.MaxRowL1Difference, r.MaxRowL1Difference)
	l.MaxSourceMarginalResidual = max(l.MaxSourceMarginalResidual, r.MaxSourceMarginalResidual)
	l.SurvivalUnderflows += r.SurvivalUnderflows
	l.SurvivalUnderflowMassBound += r.SurvivalUnderflowMassBound
}

func isSubnormal(x float64) bool {
	return x != 0 && math.Abs(x) < 0x1p-1022
}

// rewireSource first performs the original operations in their original order.
// A successfully nonnegative legacy row is never recomputed. Negative inputs,
// non-subnormal negative outputs, or negatives without a subnormal operand
// remain errors; this is not a negative-value tolerance or a mass cutoff.
func (s *Solver) rewireSource(i int, f SourceFields, rewired []float64, ledger *Ledger) error {
	n := len(s.Mass)
	// Validate the old row before any gain, inactive-target skip, or zero-rate
	// return can conceal an invalid caller-supplied input.
	for j, old := range s.Edge[i*n : (i+1)*n] {
		if old < 0 || math.IsNaN(old) || math.IsInf(old, 0) {
			return fmt.Errorf("invalid input edge in rewiring row %d,%d: %g", i, j, old)
		}
	}
	eligibility := probabilityAtLeastOne(f.DN, s.Config.Degree) * probabilityAtLeastOne(f.PR, s.Config.Recommendations)
	q := s.Config.RewiringProbability
	rate := q * s.Mass[i] * eligibility
	if rate == 0 {
		return nil
	}
	negative := 0
	for j, m := range s.Mass {
		if m == 0 {
			continue
		}
		gain, loss := 0., 0.
		if math.Abs(s.X[j]-s.X[i]) <= s.Config.Epsilon {
			if f.PR > 0 {
				gain = s.rec[j] / f.PR
			}
		} else if f.DN > 0 {
			loss = s.neighbor[j] / f.DN
		}
		index := i*n + j
		rewired[index] += rate * (gain - loss)
		if rewired[index] < 0 {
			old := s.Edge[index]
			if old < 0 || !isSubnormal(rewired[index]) ||
				!(isSubnormal(old) || isSubnormal(s.neighbor[j]) || isSubnormal(rate)) {
				return fmt.Errorf("negative rewired mass %d,%d: %g", i, j, rewired[index])
			}
			negative++
		}
	}
	if negative == 0 {
		return nil
	}
	r, err := s.stableRewireSource(i, f, rewired, rate, negative)
	if err != nil {
		return err
	}
	ledger.RewiringRoundoff.add(r)
	return nil
}

// stableRewireSource represents the same replacement using available edge mass.
// With S=sum E=k*m, D=S_discordant/S and h_R=Pr(accepted recommendation),
// beta=q*h_R/k * sum_{l=0}^{k-1}(1-D)^l lies in [0,q]. Discordant edges retain
// E*(1-beta), and the same T=beta*S_discordant is supplied to the gained law.
// Computing E/(k*m) first can round a subnormal probability upward before it is
// amplified by 1/D. This exceptional path never forms that intermediate.
func (s *Solver) stableRewireSource(i int, f SourceFields, rewired []float64, requested float64, negative int) (RewiringRoundoffLedger, error) {
	r := RewiringRoundoffLedger{Rows: 1, NegativeEntries: negative, RequestedMass: requested}
	n, k := len(s.Mass), s.Config.Degree
	var accepted, discordant, recAccepted compensatedMomentSum
	for j, old := range s.Edge[i*n : (i+1)*n] {
		if old < 0 || math.IsNaN(old) || math.IsInf(old, 0) {
			return r, fmt.Errorf("invalid edge in subnormal rewiring row %d,%d", i, j)
		}
		if math.Abs(s.X[j]-s.X[i]) <= s.Config.Epsilon {
			accepted.Add(old)
			if s.Mass[j] > 0 {
				recAccepted.Add(s.rec[j])
			}
		} else {
			discordant.Add(old)
		}
	}
	sa, sd := accepted.Value(), discordant.Value()
	total := sa + sd
	nominal := float64(k) * s.Mass[i]
	// Scale-aware acceptance of the existing source-row invariant. The first
	// term covers positive floating-point reductions; the second is a bound
	// for subnormal product rounding, in exact machine ulps, not pruned mass.
	eps := math.Nextafter(1, 2) - 1
	bound := 32*float64(n)*eps*max(total, nominal) +
		4*float64(n)*float64(n)*math.SmallestNonzeroFloat64
	if math.Abs(total-nominal) > bound {
		return r, fmt.Errorf("subnormal rewiring source row %d is incompatible: edge mass %g, degree*mass %g, roundoff bound %g", i, total, nominal, bound)
	}
	r.MaxSourceMarginalResidual = math.Abs(total - nominal)
	beta := 0.
	if total > 0 && sd > 0 {
		d := sd / total
		term, sum := 1., 0.
		for l := 0; l < k; l++ {
			sum += term
			term *= 1 - d
		}
		beta = s.Config.RewiringProbability * probabilityAtLeastOne(f.PR, s.Config.Recommendations) * (sum / float64(k))
	}
	if math.IsNaN(beta) || beta < 0 || beta > s.Config.RewiringProbability || s.Config.RewiringProbability > 1 {
		return r, fmt.Errorf("invalid stable rewiring survival coefficient %g", beta)
	}
	r.AppliedMass = beta * sd
	if r.AppliedMass > 0 && recAccepted.Value() <= 0 {
		return r, fmt.Errorf("stable rewiring has no accepted recommendation law")
	}
	var removed, gained, difference compensatedMomentSum
	for j, old := range s.Edge[i*n : (i+1)*n] {
		index := i*n + j
		legacy := rewired[index]
		next := old
		if math.Abs(s.X[j]-s.X[i]) > s.Config.Epsilon {
			next = math.FMA(-beta, old, old)
			removed.Add(old - next)
			if old > 0 && beta < 1 && next == 0 {
				r.SurvivalUnderflows++
				// A half-ulp is not representable at zero. One ulp per event
				// is an outward representable upper bound for lost survival.
				r.SurvivalUnderflowMassBound += math.SmallestNonzeroFloat64
			}
		} else if r.AppliedMass > 0 && s.Mass[j] > 0 {
			next += r.AppliedMass * (s.rec[j] / recAccepted.Value())
			gained.Add(next - old)
		}
		if next < 0 || math.IsNaN(next) || math.IsInf(next, 0) {
			return r, fmt.Errorf("invalid stable rewired mass %d,%d: %g", i, j, next)
		}
		rewired[index] = next
		difference.Add(math.Abs(next - legacy))
	}
	r.FluxDifference = r.AppliedMass - requested
	r.AbsoluteFluxDifference = math.Abs(r.FluxDifference)
	r.RepresentedRemovedMass, r.RepresentedGainedMass = removed.Value(), gained.Value()
	r.RemovedMassResidual = r.RepresentedRemovedMass - r.AppliedMass
	r.GainedMassResidual = r.RepresentedGainedMass - r.AppliedMass
	r.PairMassResidual = r.RepresentedGainedMass - r.RepresentedRemovedMass
	r.LegacyL1Difference = difference.Value()
	r.MaxRowL1Difference = r.LegacyL1Difference
	return r, nil
}
