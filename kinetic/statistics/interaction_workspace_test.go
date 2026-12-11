package statistics

import (
	"math"
	"testing"
)

func TestInteractionGeometryRefreshAndPositiveRowPolicies(t *testing.T) {
	axis := []float64{-.5, .5}
	rho := []float64{.25, .75}
	edge := []float64{.5, 0, 0, 1.5}
	p := NewInteractionPlan(axis, .8, 2)
	node, _ := p.Energies(rho, edge)
	if math.Abs(node-.06) > 1e-16 {
		t.Fatal("bounded interaction energy")
	}
	axis[0], axis[1] = -.1, .1
	unchanged, _ := p.Energies(rho, edge)
	if unchanged != node {
		t.Fatal("interaction retained caller geometry")
	}
	p.UpdateGeometry(axis)
	node, _ = p.Energies(rho, edge)
	if math.Abs(node-.00375) > 1e-16 {
		t.Fatal("same-sized geometry was not refreshed")
	}
	p.UpdateGeometry([]float64{-1, 0, 1})
	p.UpdateGeometry([]float64{0, 0})
	node, energy := p.Energies(rho, edge)
	if node != 0 || energy != 0 {
		t.Fatal("shrinking geometry retained weights")
	}
	p.UpdateGeometry([]float64{-.5, .5})
	tiny := []float64{0, 1e-20, 0, 0}
	np, ep := make([]float64, 2), make([]float64, 2)
	p.Potentials(rho, tiny, np, ep)
	if !math.IsNaN(ep[0]) || !math.IsNaN(ep[1]) {
		t.Fatal("thresholded row policy changed")
	}
	p.PotentialsExactPositive(rho, tiny, np, ep)
	if math.Abs(ep[0]-.32) > 1e-16 || !math.IsNaN(ep[1]) {
		t.Fatal("positive row policy lost a tiny occupied row")
	}
}

func BenchmarkInteractionGeometryWorkspace(b *testing.B) {
	axis := make([]float64, 322)
	for i := range axis {
		axis[i] = -1 + 2*float64(i)/float64(len(axis)-1)
	}
	b.Run("allocate", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			NewInteractionPlan(axis, .4, 15)
		}
	})
	b.Run("reuse", func(b *testing.B) {
		p := NewInteractionPlan(axis, .4, 15)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			p.UpdateGeometry(axis)
		}
	})
}

func BenchmarkDynamicGeometryWorkspace(b *testing.B) {
	const count = 162
	axis := make([]float64, count)
	for i := range axis {
		axis[i] = -.9 + 1.8*float64(i*i)/float64(count*count)
	}
	for _, distances := range []bool{false, true} {
		name := "energy"
		if distances {
			name = "energy_and_distances"
		}
		b.Run(name, func(b *testing.B) {
			p := NewPlan([]float64{-.5, .5}, make([]float64, 4), Config{NodeEnergy: true, EdgeEnergy: true, Polarization: distances, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 64, OutDegree: 15, Tolerance: .4, DomainWidth: 2})
			p.UpdateGeometry(axis)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				p.UpdateGeometry(axis)
			}
		})
	}
}
