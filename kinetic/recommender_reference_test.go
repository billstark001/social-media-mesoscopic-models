package kinetic

import "math"

// Frozen uncached implementation from baseline 1e0ee25c12e06150da2a4bbd1f14ecfa673786fe.
func headOpinionRecommendations(current *state, _ []float64, _ []float64) []float64 {
	size := current.request.OpinionBins
	random := randomKernel(current.Rho, size)
	result := make([]float64, size*size)
	tolerance := current.request.Recommender.OpinionTolerance
	steepness := current.request.Recommender.Steepness
	for source, x := range current.grid.Axis {
		for target, y := range current.grid.Axis {
			score := math.Max(1-math.Abs(y-x)/tolerance, 0)
			result[source*size+target] = math.Pow(score, steepness) * current.Rho[target]
		}
	}
	blendRecommendationRows(result, random, current.request.Recommender.RandomRatio, size)
	return result
}
