package kinetic

import (
	"math"
	"smp-meso/numerics"
)

type recommenderPlan func(*state, []float64, []float64) []float64

func planRecommender(request RunRequest) recommenderPlan {
	switch normalize(request.Recommender.Type) {
	case "random":
		return randomRecommendations
	case "opinion_random":
		return cachedOpinionRecommendations()
	case "structure_random_l0":
		return structureL0Recommendations
	case "structure_random_l1":
		return structureL1Recommendations
	default:
		panic("validated recommender was not dispatched")
	}
}

func randomKernel(rho []float64, size int) []float64 {
	result := make([]float64, size*size)
	for source := 0; source < size; source++ {
		copy(result[source*size:(source+1)*size], rho)
	}
	return result
}

func randomRecommendations(current *state, _ []float64, _ []float64) []float64 {
	return randomKernel(current.Rho, current.request.OpinionBins)
}

func blendRecommendationRows(weighted, random []float64, ratio float64, size int) {
	for source := 0; source < size; source++ {
		row := weighted[source*size : (source+1)*size]
		numerics.NormalizeInPlace(row, random[source*size:(source+1)*size])
		for target := range row {
			row[target] = (1-ratio)*row[target] + ratio*random[source*size+target]
		}
	}
}

func structureL0Recommendations(current *state, neighbors, _ []float64) []float64 {
	size := current.request.OpinionBins
	random := randomKernel(current.Rho, size)
	result := make([]float64, size*size)
	steepness := current.request.Recommender.Steepness
	overlap := make([]float64, size*size)
	numerics.ActiveBackend.MultiplyABT(overlap, neighbors, neighbors, size)
	for source := 0; source < size; source++ {
		for target := 0; target < size; target++ {
			score := overlap[source*size+target]
			result[source*size+target] = math.Pow(math.Max(score, 0), steepness) * current.Rho[target]
		}
	}
	blendRecommendationRows(result, random, current.request.Recommender.RandomRatio, size)
	return result
}

// cappedPoissonPower returns E[min(C, len(pmf)-1)^steepness] for a Poisson
// common-neighbor count, reusing pmf across pairs. It is exact at
// steepness=1 as the cap grows and retains score-count variance.
func cappedPoissonPower(pmf []float64, mean, steepness float64) float64 {
	numerics.PoissonPMFInto(pmf, mean)
	moment := 0.0
	for score := 1; score < len(pmf); score++ {
		moment += pmf[score] * math.Pow(float64(score), steepness)
	}
	return moment
}

func structureL1Recommendations(current *state, _ []float64, structuralScore []float64) []float64 {
	size := current.request.OpinionBins
	random := randomKernel(current.Rho, size)
	result := make([]float64, size*size)
	pmf := make([]float64, current.request.Resolution.ScoreMax+1)
	for source := 0; source < size; source++ {
		for target := 0; target < size; target++ {
			candidateMass := current.Rho[source] * current.Rho[target]
			if candidateMass > 1e-15 {
				// Wedge masses are ordered-wedge counts per agent, whereas a
				// source/target opinion block contains N*rho_i*rho_j candidate
				// pairs per agent. Dividing by that finite-population candidate
				// mass gives the mean integer common-neighbor score of one pair.
				mean := math.Max(
					structuralScore[source*size+target]/
						(float64(current.request.Population)*candidateMass),
					0,
				)
				result[source*size+target] = candidateMass * cappedPoissonPower(
					pmf, mean, current.request.Recommender.Steepness,
				)
			}
		}
	}
	blendRecommendationRows(result, random, current.request.Recommender.RandomRatio, size)
	return result
}

// cachedOpinionRecommendations caches only immutable geometry. Exact key
// checks also preserve the old behavior if a test reuses the plan with a
// different fixed grid or recommendation parameters. Per-state multiplication
// and all normalization operations retain the original target order.
func cachedOpinionRecommendations() recommenderPlan {
	var geometry, cachedAxis []float64
	var cachedTolerance, cachedSteepness float64
	return func(current *state, _ []float64, _ []float64) []float64 {
		size := current.request.OpinionBins
		random := randomKernel(current.Rho, size)
		result := make([]float64, size*size)
		tolerance := current.request.Recommender.OpinionTolerance
		steepness := current.request.Recommender.Steepness
		same := len(geometry) == size*size && len(cachedAxis) == len(current.grid.Axis) && math.Float64bits(tolerance) == math.Float64bits(cachedTolerance) && math.Float64bits(steepness) == math.Float64bits(cachedSteepness)
		if same {
			for i, x := range current.grid.Axis {
				if math.Float64bits(x) != math.Float64bits(cachedAxis[i]) {
					same = false
					break
				}
			}
		}
		if !same {
			geometry = make([]float64, size*size)
			for source, x := range current.grid.Axis {
				for target, y := range current.grid.Axis {
					score := math.Max(1-math.Abs(y-x)/tolerance, 0)
					geometry[source*size+target] = math.Pow(score, steepness)
				}
			}
			cachedAxis = append(cachedAxis[:0], current.grid.Axis...)
			cachedTolerance, cachedSteepness = tolerance, steepness
		}
		for source := 0; source < size; source++ {
			for target := 0; target < size; target++ {
				result[source*size+target] = geometry[source*size+target] * current.Rho[target]
			}
		}
		blendRecommendationRows(result, random, current.request.Recommender.RandomRatio, size)
		return result
	}
}
