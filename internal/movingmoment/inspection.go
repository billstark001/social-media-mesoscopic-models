package movingmoment

import "math"

type Frozen struct{ Neighbor, Recommendation, Mean, HKSecond, DDSecond, Eligibility, Rewired []float64 }

// Inspect exposes the same finite-count laws used by Step without compressing
// or advancing the physical state. It may fill deterministic geometry caches.
func (s *Solver) Inspect() (Frozen, error) {
	// Inspection may populate caches but must not change scientific counters.
	underflows := s.ProbabilityUnderflows
	defer func() { s.ProbabilityUnderflows = underflows }()
	// Rebuild geometry from the currently retained state even when an external
	// diagnostic caller has changed exported X/Mass/Edge since its last query.
	s.structureReady = false
	n := len(s.Mass)
	out := Frozen{Neighbor: make([]float64, n*n), Recommendation: make([]float64, n*n), Mean: make([]float64, n), HKSecond: make([]float64, n), DDSecond: make([]float64, n), Eligibility: make([]float64, n), Rewired: append([]float64(nil), s.Edge...)}
	for i, w := range s.Mass {
		if w == 0 {
			continue
		}
		f, err := s.FieldsForSource(i)
		if err != nil {
			return out, err
		}
		copy(out.Neighbor[i*n:(i+1)*n], s.neighbor)
		copy(out.Recommendation[i*n:(i+1)*n], s.rec)
		pn, pr := make([]float64, s.Config.Degree+1), make([]float64, s.Config.Recommendations+1)
		fillBinomialPair(pn, f.PN, f.DN)
		fillBinomialPair(pr, f.PR, f.DR)
		_, cn, cr := deffuantCoefficients(pn, pr)
		out.DDSecond[i] = cn*(f.VN+f.MN*f.MN) + cr*(f.VR+f.MR*f.MR)
		hm := 0.0
		for a, p := range pn {
			for b, q := range pr {
				if a+b == 0 {
					continue
				}
				c := float64(a + b)
				d := (float64(a)*f.MN + float64(b)*f.MR) / c
				hm += p * q * d
				out.HKSecond[i] += p * q * ((float64(a)*f.VN+float64(b)*f.VR)/(c*c) + d*d)
			}
		}
		out.Mean[i] = hm
		if s.Config.Dynamics == "deffuant" {
			out.Mean[i] = cn*f.MN + cr*f.MR
		}
		eligibility := probabilityAtLeastOne(f.DN, s.Config.Degree) * probabilityAtLeastOne(f.PR, s.Config.Recommendations)
		out.Eligibility[i] = eligibility
		q := s.Config.RewiringProbability
		rate := q * w * eligibility
		if rate == 0 {
			continue
		}
		for j, m := range s.Mass {
			if m == 0 {
				continue
			}
			gain, loss := 0.0, 0.0
			if math.Abs(s.X[j]-s.X[i]) <= s.Config.Epsilon {
				if f.PR > 0 {
					gain = s.rec[j] / f.PR
				}
			} else if f.DN > 0 {
				loss = s.neighbor[j] / f.DN
			}
			out.Rewired[i*n+j] += rate * (gain - loss)
		}
	}
	return out, nil
}

// StepObserved uses the production split and permits exact energy-budget
// accounting at the rewired state before the common endpoint transport.
// The callback borrows read-only workspace valid only for that call; copy the
// values before retaining them beyond the callback.
func (s *Solver) StepObserved(onRewire func([]float64)) error {
	ledger, rewired, err := s.preparePhysicalPackets()
	if err != nil {
		return err
	}
	if onRewire != nil {
		onRewire(rewired)
	}
	return s.compressAndTransport(ledger, rewired)
}
