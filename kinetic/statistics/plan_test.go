package statistics

import (
	"math"
	"testing"
)

func TestUniformHomophilyBaselineIsZero(t *testing.T) {
	axis := []float64{-0.75, -0.25, 0.25, 0.75}
	concordance := make([]float64, 16)
	for left := range axis {
		for right := range axis {
			if math.Abs(axis[left]-axis[right]) <= 0.5 {
				concordance[left*4+right] = 1
			}
		}
	}
	plan := NewPlan(axis, concordance, Config{
		Homophily: true, MinimumBandwidth: 0.01, ObjectiveEffectiveSamples: 100,
		DistanceGridSize: 32, Population: 100, OutDegree: 2, Tolerance: 0.5, DomainWidth: 2,
	})
	rho := []float64{0.25, 0.25, 0.25, 0.25}
	edge := make([]float64, 16)
	for index := range edge {
		edge[index] = 2.0 / 16
	}
	plan.Record(0, rho, edge)
	outcome := plan.Outcome()
	if len(outcome.Homophily) != 1 || outcome.Homophily[0] < 0 || outcome.Homophily[0] > 1 {
		t.Fatalf("invalid normalized homophily: %v", outcome.Homophily)
	}
}

func TestFirstPassageRetainsTimeWithoutOutputSeries(t *testing.T) {
	axis := []float64{-0.5, 0.5}
	concordance := []float64{1, 0, 0, 1}
	plan := NewPlan(axis, concordance, Config{
		HomophilyFirstPassage: true, HomophilyThreshold: 0.5,
		MinimumBandwidth: 0.01, ObjectiveEffectiveSamples: 10, DistanceGridSize: 16,
		Population: 10, OutDegree: 1, Tolerance: 0.5, DomainWidth: 2,
	})
	plan.Record(0, []float64{0.5, 0.5}, []float64{0.25, 0.25, 0.25, 0.25})
	plan.Record(2.5, []float64{0.5, 0.5}, []float64{0.5, 0, 0, 0.5})
	outcome := plan.Outcome()
	if outcome.Time != nil {
		t.Fatal("first-passage-only plan exposed a time series")
	}
	if !outcome.HomophilyPass.Reached || outcome.HomophilyPass.Time != 2.5 {
		t.Fatalf("wrong first passage: %+v", outcome.HomophilyPass)
	}
}

func TestPathwayAccumulatesOnlineWithoutRetainingTrajectory(t *testing.T) {
	axis := []float64{-0.5, 0.5}
	concordance := []float64{1, 0, 0, 1}
	plan := NewPlan(axis, concordance, Config{
		Pathway:          true,
		MinimumBandwidth: 0.01, ObjectiveEffectiveSamples: 10, DistanceGridSize: 16,
		Population: 10, OutDegree: 1, Tolerance: 0.5, DomainWidth: 2,
	})
	states := []struct {
		rho  []float64
		edge []float64
	}{
		{[]float64{0.5, 0.5}, []float64{0.25, 0.25, 0.25, 0.25}},
		{[]float64{0.6, 0.4}, []float64{0.45, 0.15, 0.05, 0.35}},
		{[]float64{0.8, 0.2}, []float64{0.75, 0.05, 0.05, 0.15}},
	}
	polarization := make([]float64, len(states))
	homophily := make([]float64, len(states))
	for index, state := range states {
		polarization[index] = plan.calculatePolarization(state.rho)
		homophily[index], _ = plan.calculateHomophily(state.edge)
		plan.ObservePathway(state.rho, state.edge)
	}
	expected := 0.0
	for index := 1; index < len(states); index++ {
		expected += 0.5 * (polarization[index] - polarization[index-1]) *
			(homophily[index] + homophily[index-1])
	}
	last := len(states) - 1
	expected += (1 - polarization[last]) * homophily[last]
	outcome := plan.Outcome()
	if !outcome.HasPathway || math.Abs(outcome.Pathway-expected) > 1e-15 {
		t.Fatalf("wrong online pathway: got %.17g want %.17g", outcome.Pathway, expected)
	}
	if len(plan.polarization) != 0 || len(plan.homophily) != 0 || outcome.Time != nil {
		t.Fatalf("pathway-only plan retained a trajectory: P=%d H=%d time=%v",
			len(plan.polarization), len(plan.homophily), outcome.Time)
	}
}

func TestPathwayEndpointComplementChoice(t *testing.T) {
	include, exclude := true, false
	for _, state := range []struct {
		name           string
		started        bool
		integral, p, h float64
	}{
		{"empty", false, 0, 0, 0},
		{"single_point", true, 0, 0.2, 0.5},
		{"rollback_consensus", true, -0.25, 0, 1},
		{"unbounded_polarization", true, 0.6, 1.2, 1},
	} {
		for _, choice := range []struct {
			name  string
			value *bool
		}{
			{"default", nil}, {"included", &include}, {"excluded", &exclude},
		} {
			t.Run(state.name+"/"+choice.name, func(t *testing.T) {
				plan := &Plan{
					config:         Config{Pathway: true, EndpointComplement: choice.value},
					pathwayStarted: state.started, pathwayValue: state.integral,
					pathwayPreviousP: state.p, pathwayPreviousH: state.h,
				}
				want := state.integral
				if state.started && (choice.value == nil || *choice.value) {
					want += (1 - state.p) * state.h
				}
				for repeat := 0; repeat < 2; repeat++ {
					outcome := plan.Outcome()
					if !outcome.HasPathway || math.Abs(outcome.Pathway-want) > 1e-15 {
						t.Fatalf("got %.17g, want %.17g", outcome.Pathway, want)
					}
				}
				if plan.pathwayValue != state.integral {
					t.Fatal("Outcome modified the accumulated integral")
				}
			})
		}
	}
}

func TestDynamicGeometryUsesActualDistancesAndFixedReference(t *testing.T) {
	control := []float64{-.75, -.25, .25, .75}
	cfg := Config{Polarization: true, Subjective: true, Homophily: true, HomophilyRaw: true, NodeEnergy: true, EdgeEnergy: true, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 41, Population: 100, OutDegree: 2, Tolerance: .4, DomainWidth: 2}
	p := NewPlan(control, make([]float64, 16), cfg)
	reference := append([]float64(nil), p.randomPDF...)
	x := []float64{-.1, .07, .6}
	rho := []float64{.2, .3, .5}
	edge := []float64{.2, .2, 0, .1, .2, .3, .1, .3, .6}
	p.UpdateGeometry(x)
	if len(p.distances) != 4 || p.distances[1] != math.Abs(x[0]-x[1]) {
		t.Fatalf("actual pair distances: %v", p.distances)
	}
	for i, v := range reference {
		if p.randomPDF[i] != v {
			t.Fatal("uniform reference followed atom labels")
		}
	}
	pair := make([]float64, 9)
	for i, a := range rho {
		for j, b := range rho {
			pair[i*3+j] = a * b
		}
	}
	weights := make([]float64, len(p.distances))
	p.distanceMassInto(weights, pair)
	mean := 0.0
	for i, d := range p.distances {
		mean += d * weights[i]
	}
	oracle := 0.0
	for i, a := range rho {
		for j, b := range rho {
			oracle += a * b * math.Abs(x[i]-x[j])
		}
	}
	if math.Abs(mean-oracle) > 1e-16 {
		t.Fatal("distance histogram used atom index")
	}
	p.Record(0, rho, edge)
	o := p.Outcome()
	u, e := NewInteractionPlan(x, .4, 2).Energies(rho, edge)
	if o.NodeEnergy[0] != u || o.EdgeEnergy[0] != e {
		t.Fatal("stale interaction geometry")
	}
	raw := 0.0
	for i, a := range x {
		for j, b := range x {
			if math.Abs(a-b) <= .4 {
				raw += edge[i*3+j] / 2
			}
		}
	}
	if math.Abs(o.HomophilyRaw[0]-raw) > 1e-16 {
		t.Fatal("stale confidence geometry")
	}
}
