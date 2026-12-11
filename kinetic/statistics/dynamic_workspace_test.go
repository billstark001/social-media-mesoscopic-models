package statistics

import (
	"math"
	"testing"
)

// Frozen moving formulas; allocation changes must not change native observations.
func (plan *Plan) frozenMovingDistanceMass(pair []float64) []float64 {
	result := make([]float64, len(plan.distances))
	total := 0.0
	for index, value := range pair {
		result[plan.distanceBins[index]] += value
		total += value
	}
	if total > 0 {
		for index := range result {
			result[index] /= total
		}
	}
	return result
}

func (plan *Plan) frozenMovingPolarization(rho []float64) float64 {
	size := len(rho)
	mass := make([]float64, len(plan.distances))
	total := 0.0
	for left := 0; left < size; left++ {
		for right := 0; right < size; right++ {
			value := rho[left] * rho[right]
			bin := absInt(left - right)
			if plan.dynamicGeometry {
				bin = plan.distanceBins[left*size+right]
			}
			mass[bin] += value
			total += value
		}
	}
	if total > 0 {
		for index := range mass {
			mass[index] /= total
		}
	}
	density := headMixturePDF(plan.distanceAxis, plan.distances, mass,
		bandwidth(plan.distances, mass, plan.config.ObjectiveEffectiveSamples, plan.config.MinimumBandwidth))
	polarizedMass, weightedDistance := 0.0, 0.0
	for index, distance := range plan.distances {
		if distance >= plan.config.Tolerance {
			polarizedMass += mass[index]
			weightedDistance += distance * mass[index]
		}
	}
	clusterDistance := plan.config.Tolerance
	if polarizedMass > 1e-15 {
		clusterDistance = weightedDistance / polarizedMass
	}
	worstBandwidth := math.Max(plan.config.MinimumBandwidth,
		0.5*clusterDistance*math.Pow(float64(plan.config.ObjectiveEffectiveSamples), -0.2))
	zero := headNormalPDF(plan.distanceAxis, 0, worstBandwidth)
	far := headNormalPDF(plan.distanceAxis, clusterDistance, worstBandwidth)
	worst := make([]float64, len(zero))
	for index := range worst {
		worst[index] = 0.5 * (zero[index] + far[index])
	}
	scale := headJSDistance(worst, plan.randomPDF, plan.distanceAxis)
	return math.Min(math.Max(1-headJSDistance(density, worst, plan.distanceAxis)/math.Max(scale, 1e-15), 0), 1)
}

func (plan *Plan) frozenMovingSubjective(edge []float64) float64 {
	mass := plan.frozenMovingDistanceMass(edge)
	effectiveSamples := max(plan.config.Population*plan.config.OutDegree, 1)
	density := headMixturePDF(plan.distanceAxis, plan.distances, mass,
		bandwidth(plan.distances, mass, effectiveSamples, plan.config.MinimumBandwidth))
	return math.Min(math.Max(1-headJSDistance(density, plan.subjectiveWorst, plan.distanceAxis)/math.Max(plan.subjectiveScale, 1e-15), 0), 1)
}

func TestDynamicWorkspaceResizesWithoutChangingFrozenValues(t *testing.T) {
	control := []float64{-.75, -.25, .25, .75}
	cfg := Config{Polarization: true, Subjective: true, MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100, DistanceGridSize: 41, Population: 100, OutDegree: 2, Tolerance: .4, DomainWidth: 2}
	p := NewPlan(control, make([]float64, 16), cfg)
	for _, count := range []int{3, 8, 2, 11, 3} {
		x, rho, edge := make([]float64, count), make([]float64, count), make([]float64, count*count)
		total := 0.
		for i := range x {
			x[i] = -.8 + 1.6*float64(i*i)/float64(count*count)
			rho[i] = float64(i % 3)
			total += rho[i]
		}
		for i := range rho {
			rho[i] /= total
		}
		for i := range rho {
			for j := range rho {
				edge[i*count+j] = 2 * rho[i] * rho[j]
			}
		}
		p.UpdateGeometry(x)
		wantP, wantS := p.frozenMovingPolarization(rho), p.frozenMovingSubjective(edge)
		for repeat := 0; repeat < 3; repeat++ {
			sameHeadBits(t, "dynamic P", wantP, p.calculatePolarization(rho))
			sameHeadBits(t, "dynamic S", wantS, p.calculateSubjective(edge))
		}
		if len(p.work.mass) != len(p.distances) {
			t.Fatal("workspace follows slot count instead of actual pair distances")
		}
	}
}
