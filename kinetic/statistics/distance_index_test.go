package statistics

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"
)

type floatDistanceOracle struct{ index map[float64]int }

func distanceSameBits(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i, x := range a {
		if math.Float64bits(x) != math.Float64bits(b[i]) {
			return false
		}
	}
	return true
}

func TestDistanceIndexPreservesFloatMapBits(t *testing.T) {
	control := []float64{-.75, -.25, .25, .75}
	cfg := Config{Polarization: true, Subjective: true, Homophily: true, HomophilyRaw: true, NodeEnergy: true, EdgeEnergy: true, Pathway: true, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 41, Population: 100, OutDegree: 2, Tolerance: .4, DomainWidth: 2}
	got, want := NewPlan(control, make([]float64, 16), cfg), NewPlan(control, make([]float64, 16), cfg)
	var old floatDistanceOracle
	axes := [][]float64{
		{-.1, .07, .6}, {0, math.Copysign(0, -1), .4, -.4}, {math.Inf(1), math.Inf(-1), 1},
		{math.Float64frombits(0x7ff8000000000051), 0, 1}, {math.Float64frombits(0xfff8000000000042), math.NaN(), 0, math.Inf(-1)},
		{math.MaxFloat64, -math.MaxFloat64, 0}, {math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 0}, nil, {.3},
	}
	random := rand.New(rand.NewPCG(123, 456))
	for pass := 0; pass < 40; pass++ {
		axis := make([]float64, 2+pass%13)
		for i := range axis {
			axis[i] = 2*random.Float64() - 1
			if i%5 == 0 {
				axis[i] = 0
			}
		}
		axes = append(axes, axis)
	}
	for index, axis := range axes {
		got.UpdateGeometry(axis)
		old.update(want, axis)
		if !distanceSameBits(got.axis, want.axis) || !distanceSameBits(got.distances, want.distances) || !distanceSameBits(got.concordance, want.concordance) || !slices.Equal(got.distanceBins, want.distanceBins) || !distanceSameBits(got.interaction.interaction, want.interaction.interaction) || !distanceSameBits(got.randomPDF, want.randomPDF) {
			t.Fatalf("geometry bits differ at fixture %d", index)
		}
		n := len(axis)
		if n == 0 {
			continue
		}
		rho, edge := make([]float64, n), make([]float64, n*n)
		for i := range rho {
			rho[i] = 1 / float64(n)
		}
		for i := range rho {
			for j := range rho {
				edge[i*n+j] = 2 * rho[i] * rho[j]
			}
		}
		got.ObservePathway(rho, edge)
		want.ObservePathway(rho, edge)
		got.Record(float64(index), rho, edge)
		want.Record(float64(index), rho, edge)
		a, b := got.Outcome(), want.Outcome()
		for _, values := range [][2][]float64{{a.Time, b.Time}, {a.Polarization, b.Polarization}, {a.Subjective, b.Subjective}, {a.Homophily, b.Homophily}, {a.HomophilyRaw, b.HomophilyRaw}, {a.NodeEnergy, b.NodeEnergy}, {a.EdgeEnergy, b.EdgeEnergy}} {
			if !distanceSameBits(values[0], values[1]) {
				t.Fatalf("observation bits differ at fixture %d", index)
			}
		}
		if math.Float64bits(a.Pathway) != math.Float64bits(b.Pathway) || a.HasPathway != b.HasPathway || a.PolarizationPass != b.PolarizationPass || a.HomophilyPass != b.HomophilyPass {
			t.Fatalf("pathway/passage bits differ fixture %d", index)
		}
	}
}

func BenchmarkDynamicDistanceIndex(b *testing.B) {
	for _, count := range []int{162, 482} {
		for _, shape := range []string{"nonuniform", "uniform", "late"} {
			axis := make([]float64, count)
			for i := range axis {
				switch shape {
				case "nonuniform":
					axis[i] = -.9 + 1.8*float64(i*i)/float64(count*count)
				case "uniform":
					axis[i] = -1 + 2*float64(i)/float64(count-1)
				case "late":
					axis[i] = -1 + (float64(i/2)+.5)*4/float64(count)
				}
			}
			if shape == "late" {
				axis[count/2] = .000002
				axis[count/2+1] = -.000002
			}
			for _, method := range []string{"float64_map", "uint64_map"} {
				b.Run(fmt.Sprintf("S%d/%s/%s", count, shape, method), func(b *testing.B) {
					p := NewPlan([]float64{-.5, .5}, make([]float64, 4), Config{Polarization: true, Homophily: true, NodeEnergy: true, EdgeEnergy: true, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 64, OutDegree: 15, Tolerance: .4, DomainWidth: 2})
					var old floatDistanceOracle
					if method == "float64_map" {
						old.update(p, axis)
					} else {
						p.UpdateGeometry(axis)
					}
					b.ReportAllocs()
					b.ResetTimer()
					for it := 0; it < b.N; it++ {
						if method == "float64_map" {
							old.update(p, axis)
						} else {
							p.UpdateGeometry(axis)
						}
					}
				})
			}
		}
	}
}

func (old *floatDistanceOracle) update(plan *Plan, axis []float64) {
	plan.dynamicGeometry = true
	plan.axis = append(plan.axis[:0], axis...)
	n := len(axis)
	needConcordance := plan.needHomophily || plan.config.Pathway
	if needConcordance {
		plan.concordance = resizeWorkspace(plan.concordance, n*n)
		clear(plan.concordance)
	}
	needDistance := plan.needPolarization || plan.needSubjective || plan.config.Pathway
	if needDistance {
		all := resizeWorkspace(plan.distances, n*(n+1)/2)[:0]
		for i, x := range axis {
			for j := 0; j <= i; j++ {
				all = append(all, math.Abs(x-axis[j]))
			}
		}
		sort.Float64s(all)
		unique := all[:0]
		for _, d := range all {
			if len(unique) == 0 || d != unique[len(unique)-1] {
				unique = append(unique, d)
			}
		}
		plan.distances = unique
		if old.index == nil {
			old.index = make(map[float64]int, len(unique))
		} else {
			clear(old.index)
		}
		for i, d := range unique {
			old.index[d] = i
		}
		plan.distanceBins = resizeWorkspace(plan.distanceBins, n*n)
		for i, x := range axis {
			for j, y := range axis {
				plan.distanceBins[i*n+j] = old.index[math.Abs(x-y)]
			}
		}
	}
	if needConcordance {
		for i, x := range axis {
			for j, y := range axis {
				if math.Abs(x-y) <= plan.config.Tolerance {
					plan.concordance[i*n+j] = 1
				}
			}
		}
	}
	if plan.config.NodeEnergy || plan.config.EdgeEnergy {
		plan.interaction.UpdateGeometry(axis)
	}
}
