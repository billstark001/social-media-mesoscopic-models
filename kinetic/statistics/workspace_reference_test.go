package statistics

import "math"

// Frozen formulas from baseline 1e0ee25c12e06150da2a4bbd1f14ecfa673786fe, including zero-weight arithmetic.
func headJSDistance(left, right, axis []float64) float64 {
	integrand := make([]float64, len(axis))
	for index := range integrand {
		p := math.Max(left[index], 1e-13)
		q := math.Max(right[index], 1e-13)
		middle := 0.5 * (p + q)
		integrand[index] = 0.5 * (p*(math.Log(p)-math.Log(middle)) + q*(math.Log(q)-math.Log(middle)))
	}
	return math.Sqrt(math.Max(trapezoid(integrand, axis), 0))
}

func headNormalPDF(axis []float64, location, standardDeviation float64) []float64 {
	result := make([]float64, len(axis))
	coefficient := 1 / (standardDeviation * math.Sqrt(2*math.Pi))
	for index, value := range axis {
		z := (value - location) / standardDeviation
		result[index] = coefficient * math.Exp(-0.5*z*z)
	}
	return result
}

func headMixturePDF(axis, locations, weights []float64, bandwidth float64) []float64 {
	result := make([]float64, len(axis))
	coefficient := 1 / (bandwidth * math.Sqrt(2*math.Pi))
	for index, value := range axis {
		for component, location := range locations {
			z := (value - location) / bandwidth
			result[index] += weights[component] * coefficient * math.Exp(-0.5*z*z)
		}
	}
	return result
}

func (plan *Plan) headDistanceMass(pair []float64) []float64 {
	result := make([]float64, len(plan.axis))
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

func (plan *Plan) headCalculatePolarization(rho []float64) float64 {
	size := len(rho)
	mass := make([]float64, len(plan.axis))
	total := 0.0
	for left := 0; left < size; left++ {
		for right := 0; right < size; right++ {
			value := rho[left] * rho[right]
			mass[absInt(left-right)] += value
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

func (plan *Plan) headCalculateSubjective(edge []float64) float64 {
	mass := plan.headDistanceMass(edge)
	effectiveSamples := max(plan.config.Population*plan.config.OutDegree, 1)
	density := headMixturePDF(plan.distanceAxis, plan.distances, mass,
		bandwidth(plan.distances, mass, effectiveSamples, plan.config.MinimumBandwidth))
	return math.Min(math.Max(1-headJSDistance(density, plan.subjectiveWorst, plan.distanceAxis)/math.Max(plan.subjectiveScale, 1e-15), 0), 1)
}
