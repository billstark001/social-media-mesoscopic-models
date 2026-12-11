package statistics

import (
	"math"
	"testing"
)

func sameHeadBits(t *testing.T, label string, want, got float64) {
	t.Helper()
	if math.IsNaN(want) && math.IsNaN(got) {
		return
	}
	if math.Float64bits(want) != math.Float64bits(got) {
		t.Fatalf("%s got %016x want %016x", label, math.Float64bits(got), math.Float64bits(want))
	}
}

func TestMixtureWorkspaceRetainsHeadZeroArithmetic(t *testing.T) {
	var active []int
	for _, axis := range [][]float64{nil, {-.4, 0, .2}, {math.Inf(1), math.NaN()}} {
		for _, locations := range [][]float64{{-.2, 0, .4}, {math.Inf(1), 0, .4}} {
			for _, weights := range [][]float64{{0, 0, 0}, {math.Copysign(0, -1), .4, .6}, {math.SmallestNonzeroFloat64, 1e-300, .7}, {math.NaN(), 0, 1}, {-.2, .3, .9}} {
				for _, bandwidth := range []float64{.02, 1, 0, 1e-320, math.Inf(1), -1} {
					want := headMixturePDF(axis, locations, weights, bandwidth)
					got := make([]float64, len(axis))
					for i := range got {
						got[i] = 123
					}
					active = mixturePDFInto(got, axis, locations, weights, bandwidth, active)
					for i, x := range want {
						sameHeadBits(t, "mixture", x, got[i])
					}
				}
			}
		}
	}
	mixturePDFInto(nil, nil, []float64{1}, nil, 0, active)
}

func TestObservationWorkspaceMatchesHeadAndOwnsOutcome(t *testing.T) {
	for _, size := range []int{2, 7, 81} {
		axis, concordance := make([]float64, size), make([]float64, size*size)
		for i := range axis {
			axis[i] = -1 + 2*float64(i)/float64(size-1)
		}
		for i, x := range axis {
			for j, y := range axis {
				if math.Abs(x-y) <= .4 {
					concordance[i*size+j] = 1
				}
			}
		}
		plan := NewPlan(axis, concordance, Config{Polarization: true, Subjective: true, Homophily: true, Pathway: true, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 64, Population: 100, OutDegree: 3, Tolerance: .4, DomainWidth: 2})
		for step := 0; step < 5; step++ {
			rho, edge := make([]float64, size), make([]float64, size*size)
			total := 0.
			for i := range rho {
				rho[i] = float64((i+step*3)%7) / 7
				total += rho[i]
			}
			if total == 0 {
				rho[0], total = 1, 1
			}
			for i := range rho {
				rho[i] /= total
			}
			for i := range rho {
				for j := range rho {
					edge[i*size+j] = 3 * rho[i] * rho[j]
				}
			}
			wantP, wantS := plan.headCalculatePolarization(rho), plan.headCalculateSubjective(edge)
			sameHeadBits(t, "polarization", wantP, plan.calculatePolarization(rho))
			sameHeadBits(t, "subjective", wantS, plan.calculateSubjective(edge))
			plan.ObservePathway(rho, edge)
			plan.Record(float64(step), rho, edge)
			outcome := plan.Outcome()
			sameHeadBits(t, "record P", wantP, outcome.Polarization[step])
			sameHeadBits(t, "record S", wantS, outcome.Subjective[step])
			plan.calculatePolarization(rho)
			outcome.Polarization[step] = -123
			sameHeadBits(t, "owned outcome", wantP, plan.Outcome().Polarization[step])
		}
	}
}

func BenchmarkObservationWorkspace(b *testing.B) {
	const size = 81
	axis, rho, edge := make([]float64, size), make([]float64, size), make([]float64, size*size)
	for i := range axis {
		axis[i] = -1 + 2*float64(i)/float64(size-1)
		rho[i] = 1 / float64(size)
	}
	for i := range edge {
		edge[i] = 3 / float64(size*size)
	}
	plan := NewPlan(axis, make([]float64, size*size), Config{Polarization: true, Subjective: true, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 128, Population: 100, OutDegree: 3, Tolerance: .4, DomainWidth: 2})
	// Warm scratch before measuring repeated observations of an existing state.
	plan.calculatePolarization(rho)
	plan.calculateSubjective(edge)
	b.Run("head", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			plan.headCalculatePolarization(rho)
			plan.headCalculateSubjective(edge)
		}
	})
	b.Run("workspace", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			plan.calculatePolarization(rho)
			plan.calculateSubjective(edge)
		}
	})
}
