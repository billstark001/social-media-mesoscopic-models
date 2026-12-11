package kinetic

import (
	"math"
	"testing"
)

func TestOpinionCacheMatchesHeadAndInvalidatesGeometry(t *testing.T) {
	request := RunRequest{OpinionBins: 7, Recommender: RecommenderConfig{Type: "opinion_random", OpinionTolerance: .4, Steepness: 4, RandomRatio: .2}}
	current := &state{request: request, grid: &gridGeometry{Axis: []float64{-1, -.6, -.2, 0, .2, .6, 1}}, Rho: []float64{0, .1, .2, .4, .2, .1, math.SmallestNonzeroFloat64}}
	plan := planRecommender(request)
	for step := 0; step < 8; step++ {
		if step == 2 {
			current.grid.Axis[3] = math.Copysign(0, -1)
		}
		if step == 3 {
			current.grid.Axis[1] = -.55
		}
		if step == 4 {
			current.request.Recommender.OpinionTolerance = .7
		}
		if step == 5 {
			current.request.Recommender.Steepness = 2.5
		}
		if step == 6 {
			current.request.OpinionBins = 3
			current.grid.Axis = []float64{-.4, 0, .4}
			current.Rho = []float64{.5, 0, .5}
		}
		want := headOpinionRecommendations(current, nil, nil)
		got := plan(current, nil, nil)
		independentParallelBits(t, "opinion cache", want, got)
		retained := append([]float64(nil), got...)
		current.Rho[0], current.Rho[len(current.Rho)-1] = current.Rho[len(current.Rho)-1], current.Rho[0]
		plan(current, nil, nil)
		independentParallelBits(t, "owned recommendation", retained, got)
	}
}
