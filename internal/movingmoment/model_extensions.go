package movingmoment

import (
	"fmt"
	"math"
	"smp-meso/numerics"
)

// Counts determine only which accepted-list channel supplies the uniformly
// selected Deffuant partner. Within a channel the atomic partner law is exact.
func deffuantCoefficients(pn, pr []float64) (stay, neighbor, recommendation float64) {
	var ss, nn, rr compensatedMomentSum
	for a, pn := range pn {
		if pn == 0 {
			continue
		}
		for b, pr := range pr {
			probability := pn * pr
			if probability == 0 {
				continue
			}
			if a+b == 0 {
				ss.Add(probability)
				continue
			}
			nn.Add(probability * float64(a) / float64(a+b))
			rr.Add(probability * float64(b) / float64(a+b))
		}
	}
	return ss.Value(), nn.Value(), rr.Value()
}

func (s *Solver) targetBin(x float64) int {
	return targetPhysicalBin(x, s.Config.DomainMin, s.H, s.Config.Bins, s.Config.CompressionBounds == "linear_hull")
}

func targetPhysicalBin(x, lower, h float64, bins int, correctFaces bool) int {
	b := max(0, min(bins-1, int(math.Floor((x-lower)/h))))
	if correctFaces {
		// Quotient rounding can place an exact endpoint in a cell whose
		// computed left face is above it. The endpoint-based control uses
		// the actual half-open physical faces, without changing confidence.
		for b > 0 && x < lower+float64(b)*h {
			b--
		}
		for b < bins-1 && x >= lower+float64(b+1)*h {
			b++
		}
	}
	return b
}

// PrepareStructureScores is the bin-regularized density L0 extension. Atomic
// neighbor probabilities are first pooled into the same B opinion cells. The
// Gram stores sum_c p_ac*p_bc; the common 1/h factor cancels in recommendation
// row normalization. Splitting a target atom within its cell leaves p_ac fixed.
// This deliberately does not take a Gram of arbitrary moving-atom labels.
func (s *Solver) PrepareStructureScores() error {
	n, bins := len(s.Mass), s.Config.Bins
	if len(s.structureHistogram) != n*bins {
		s.structureHistogram = make([]float64, n*bins)
	} else {
		clear(s.structureHistogram)
	}
	if len(s.structureScores) != n*n {
		s.structureScores = make([]float64, n*n)
	} else {
		clear(s.structureScores)
	}
	for i, mass := range s.Mass {
		if mass == 0 {
			continue
		}
		total := 0.
		for j, targetMass := range s.Mass {
			if targetMass > 0 {
				total += s.Edge[i*n+j] / (float64(s.Config.Degree) * mass)
			}
		}
		if total > 0 {
			for j, targetMass := range s.Mass {
				if targetMass > 0 {
					p := s.Edge[i*n+j] / (float64(s.Config.Degree) * mass) / total
					s.structureHistogram[i*bins+s.targetBin(s.X[j])] += p
				}
			}
		} else {
			total = 0
			for _, m := range s.Mass {
				total += m
			}
			for j, m := range s.Mass {
				if m > 0 {
					s.structureHistogram[i*bins+s.targetBin(s.X[j])] += m / total
				}
			}
		}
	}
	// Numerical execution is shared; histogram construction and its physical
	// normalization remain part of this representation.
	numerics.SparseRowGram(s.structureScores, s.structureHistogram, n, bins)
	for _, score := range s.structureScores {
		if score < 0 || math.IsNaN(score) || math.IsInf(score, 0) {
			return fmt.Errorf("invalid structural overlap")
		}
	}
	s.structureReady = true
	return nil
}

// BinForPosition is the public integration's physical-cell observation map.
func (s *Solver) BinForPosition(x float64) int { return s.targetBin(x) }
