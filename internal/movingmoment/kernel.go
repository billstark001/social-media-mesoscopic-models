package movingmoment

import (
	"fmt"
	"math"
)

type SourceFields struct{ PN, PR, DN, DR, MN, MR, VN, VR float64 }

// Accepted and rejected probabilities are summed separately. In particular a
// tiny positive rejection probability is not replaced by 1-rounded(PN).
func (s *Solver) FieldsForSource(i int) (SourceFields, error) {
	n := len(s.Mass)
	if i < 0 || i >= n || s.Mass[i] <= 0 {
		return SourceFields{}, fmt.Errorf("occupied source required")
	}
	if s.Config.Recommender == "structure_random_l0" && !s.structureReady {
		if err := s.PrepareStructureScores(); err != nil {
			return SourceFields{}, err
		}
	}
	totalNeighbor, totalRec := 0., 0.
	x := s.X[i]
	for j, m := range s.Mass {
		s.neighbor[j], s.rec[j] = 0, 0
		if m == 0 {
			continue
		}
		p := s.Edge[i*n+j] / (float64(s.Config.Degree) * s.Mass[i])
		s.neighbor[j] = p
		totalNeighbor += p
		score := 1.
		if s.Config.Recommender == "opinion_random" {
			score = math.Pow(max(1-math.Abs(s.X[j]-x)/s.Config.Support, 0), s.Config.Steepness)
		}
		if s.Config.Recommender == "structure_random_l0" {
			score = math.Pow(s.structureScores[i*n+j], s.Config.Steepness)
		}
		s.rec[j] = m * score
		totalRec += s.rec[j]
	}
	if totalNeighbor == 0 {
		totalNeighbor = 0.
		for j, m := range s.Mass {
			s.neighbor[j] = m
			totalNeighbor += m
		}
		s.ProbabilityUnderflows++
	}
	if totalRec == 0 {
		totalRec = 0.
		for j, m := range s.Mass {
			s.rec[j] = m
			totalRec += m
		}
	}
	var pN, pR, dN, dR, n1, r1 compensatedMomentSum
	for j, m := range s.Mass {
		if m == 0 {
			continue
		}
		s.neighbor[j] /= totalNeighbor
		s.rec[j] /= totalRec
		if s.Config.RandomRatio > 0 {
			s.rec[j] = (1-s.Config.RandomRatio)*s.rec[j] + s.Config.RandomRatio*m
		}
		d := s.X[j] - x
		if math.Abs(d) <= s.Config.Epsilon {
			pN.Add(s.neighbor[j])
			pR.Add(s.rec[j])
			n1.Add(s.neighbor[j] * d)
			r1.Add(s.rec[j] * d)
		} else {
			dN.Add(s.neighbor[j])
			dR.Add(s.rec[j])
		}
	}
	f := SourceFields{PN: max(0, min(1, pN.Value())), PR: max(0, min(1, pR.Value())), DN: max(0, min(1, dN.Value())), DR: max(0, min(1, dR.Value()))}
	if f.PN > 0 {
		f.MN = n1.Value() / f.PN
	}
	if f.PR > 0 {
		f.MR = r1.Value() / f.PR
	}
	// A narrow target cluster can be far from this source. Computing
	// E[d^2]-E[d]^2 would erase its width through cancellation, precisely the
	// subcell variance the moving-support representation is meant to retain.
	var nVariance, rVariance compensatedMomentSum
	for j, mass := range s.Mass {
		if mass == 0 || math.Abs(s.X[j]-x) > s.Config.Epsilon {
			continue
		}
		d := s.X[j] - x
		nDelta, rDelta := d-f.MN, d-f.MR
		nVariance.Add(s.neighbor[j] * nDelta * nDelta)
		rVariance.Add(s.rec[j] * rDelta * rDelta)
	}
	if f.PN > 0 {
		f.VN = max(0, nVariance.Value()/f.PN)
	}
	if f.PR > 0 {
		f.VR = max(0, rVariance.Value()/f.PR)
	}
	return f, nil
}

func fillBinomialPair(probabilities []float64, accepted, rejected float64) {
	k := len(probabilities) - 1
	coefficient := 1.
	for n := 0; n <= k; n++ {
		probabilities[n] = coefficient * math.Pow(accepted, float64(n)) * math.Pow(rejected, float64(k-n))
		if n < k {
			coefficient *= float64(k-n) / float64(n+1)
		}
	}
	var sum compensatedMomentSum
	for _, p := range probabilities {
		sum.Add(p)
	}
	if sum.Value() > 0 {
		for i := range probabilities {
			probabilities[i] /= sum.Value()
		}
	}
}

func probabilityAtLeastOne(p float64, k int) float64 {
	if p <= 0 {
		return 0
	}
	if p >= 1 {
		return 1
	}
	return -math.Expm1(float64(k) * math.Log1p(-p))
}

func (s *Solver) normalPackets(mean, variance, probability float64) {
	if probability == 0 {
		return
	}
	if variance <= 0 || len(s.Quadrature.Nodes) == 1 {
		s.rowPackets = append(s.rowPackets, rawAtom{X: max(s.Config.DomainMin, min(s.Config.DomainMax, mean)), UnclippedX: mean, Prob: probability})
		return
	}
	sigma := math.Sqrt(variance)
	for q, node := range s.Quadrature.Nodes {
		p := probability * s.Quadrature.Weights[q]
		if p == 0 {
			s.ProbabilityUnderflows++
			continue
		}
		y := mean + sigma*node
		s.rowPackets = append(s.rowPackets, rawAtom{X: max(s.Config.DomainMin, min(s.Config.DomainMax, y)), UnclippedX: y, Prob: p})
	}
}

func (s *Solver) preparePhysicalPackets() (Ledger, []float64, error) {
	s.structureReady = false
	ledger := Ledger{Before: nodeTotals(s.X, s.Mass)}
	n := len(s.Mass)
	if len(s.rewired) != len(s.Edge) {
		s.rewired = make([]float64, len(s.Edge))
	}
	rewired := s.rewired
	copy(rewired, s.Edge)
	if len(s.neighborCounts) != s.Config.Degree+1 {
		s.neighborCounts = make([]float64, s.Config.Degree+1)
	}
	if len(s.recommendationCounts) != s.Config.Recommendations+1 {
		s.recommendationCounts = make([]float64, s.Config.Recommendations+1)
	}
	for j := range s.packets {
		s.packets[j] = s.packets[j][:0]
	}
	ledger.SourceExpectedFirst = make([]float64, n)
	ledger.SourceExpectedSecond = make([]float64, n)
	for i, mass := range s.Mass {
		if mass == 0 {
			continue
		}
		fields, err := s.FieldsForSource(i)
		if err != nil {
			return ledger, nil, err
		}
		s.rowPackets = s.rowPackets[:0]
		pn, pr := s.neighborCounts, s.recommendationCounts
		fillBinomialPair(pn, fields.PN, fields.DN)
		fillBinomialPair(pr, fields.PR, fields.DR)
		if s.Config.Dynamics == "deffuant" {
			stay, neighbor, recommendation := deffuantCoefficients(pn, pr)
			s.normalPackets(s.X[i], 0, stay)
			for j, m := range s.Mass {
				if m == 0 || math.Abs(s.X[j]-s.X[i]) > s.Config.Epsilon {
					continue
				}
				p := 0.
				if fields.PN > 0 {
					p += neighbor * s.neighbor[j] / fields.PN
				}
				if fields.PR > 0 {
					p += recommendation * s.rec[j] / fields.PR
				}
				if p > 0 {
					s.normalPackets(s.X[i]+s.Config.Alpha*(s.X[j]-s.X[i]), 0, p)
				}
			}
		} else {
			for a, pn := range pn {
				if pn == 0 {
					continue
				}
				for b, pr := range pr {
					if pr == 0 {
						continue
					}
					probability := pn * pr
					if probability == 0 {
						s.ProbabilityUnderflows++
						continue
					}
					count := float64(a + b)
					if count == 0 {
						s.normalPackets(s.X[i], 0, probability)
						continue
					}
					displacement := (float64(a)*fields.MN + float64(b)*fields.MR) / count
					variance := s.Config.Alpha * s.Config.Alpha * (float64(a)*fields.VN + float64(b)*fields.VR) / (count * count)
					s.normalPackets(s.X[i]+s.Config.Alpha*displacement, variance, probability)
				}
			}
		}
		if err := s.collectSourcePackets(i, &ledger); err != nil {
			return ledger, nil, err
		}
		eligibility := probabilityAtLeastOne(fields.DN, s.Config.Degree) * probabilityAtLeastOne(fields.PR, s.Config.Recommendations)
		q := s.Config.RewiringProbability
		rate := q * mass * eligibility
		if rate > 0 {
			for j, targetMass := range s.Mass {
				if targetMass == 0 {
					continue
				}
				gain, loss := 0., 0.
				if math.Abs(s.X[j]-s.X[i]) <= s.Config.Epsilon {
					if fields.PR > 0 {
						gain = s.rec[j] / fields.PR
					}
				} else {
					if fields.DN > 0 {
						loss = s.neighbor[j] / fields.DN
					}
				}
				rewired[i*n+j] += rate * (gain - loss)
				if rewired[i*n+j] < 0 {
					return ledger, nil, fmt.Errorf("negative rewired mass %d,%d: %g", i, j, rewired[i*n+j])
				}
			}
		}
	}
	finishLedgerTotals(&ledger)
	ledger.ClippingFirstChange = ledger.Postclip.First - ledger.Preclip.First
	ledger.ClippingSecondChange = ledger.Postclip.Second - ledger.Preclip.Second
	ledger.ProbabilityUnderflows = s.ProbabilityUnderflows
	return ledger, rewired, nil
}

func (s *Solver) collectSourcePackets(source int, ledger *Ledger) error {
	var total compensatedMomentSum
	for _, packet := range s.rowPackets {
		total.Add(packet.Prob)
	}
	if total.Value() <= 0 {
		return fmt.Errorf("empty kernel row %d", source)
	}
	ledger.MaxProbabilityNormalization = max(ledger.MaxProbabilityNormalization, math.Abs(total.Value()-1))
	var first, second compensatedMomentSum
	for _, packet := range s.rowPackets {
		p := packet.Prob / total.Value()
		if p == 0 {
			continue
		}
		bin := s.targetBin(packet.X)
		s.packets[bin] = append(s.packets[bin], IncomingAtom{Source: source, X: packet.X, Prob: p})
		w := s.Mass[source] * p
		ledger.preSums[0].Add(w)
		ledger.preSums[1].Add(w * packet.UnclippedX)
		ledger.preSums[2].Add(w * packet.UnclippedX * packet.UnclippedX)
		ledger.postSums[0].Add(w)
		ledger.postSums[1].Add(w * packet.X)
		ledger.postSums[2].Add(w * packet.X * packet.X)
		ledger.ClippingAbsFirstChange += w * (math.Abs(packet.X) - math.Abs(packet.UnclippedX))
		ledger.ClippingAbsoluteDisplacement += w * math.Abs(packet.X-packet.UnclippedX)
		first.Add(p * packet.X)
		second.Add(p * packet.X * packet.X)
	}
	ledger.SourceExpectedFirst[source] = first.Value()
	ledger.SourceExpectedSecond[source] = second.Value()
	return nil
}

func finishTotals(t *MomentTotals) {
	if t.Mass > 0 {
		t.Mean = t.First / t.Mass
		t.Variance = max(0, t.Second/t.Mass-t.Mean*t.Mean)
	}
}

func finishLedgerTotals(l *Ledger) {
	l.Preclip = MomentTotals{Mass: l.preSums[0].Value(), First: l.preSums[1].Value(), Second: l.preSums[2].Value()}
	l.Postclip = MomentTotals{Mass: l.postSums[0].Value(), First: l.postSums[1].Value(), Second: l.postSums[2].Value()}
	finishTotals(&l.Preclip)
	finishTotals(&l.Postclip)
}

func (s *Solver) Step() error {
	ledger, rewired, err := s.preparePhysicalPackets()
	if err != nil {
		return err
	}
	return s.compressAndTransport(ledger, rewired)
}
