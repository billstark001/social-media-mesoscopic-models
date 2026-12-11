package movingmoment

import "testing"

// Every iteration starts from the same physical state. Copying the input back
// is included in the measurement so evolving workloads do not make different
// implementations appear faster merely by converging on different iterations.
func BenchmarkMovingStep(b *testing.B) {
	for _, dynamics := range []string{"hk", "deffuant"} {
		for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
			name := bounds
			if name == "" {
				name = "cell_moments"
			}
			for _, state := range []string{"uniform", "clustered"} {
				b.Run(dynamics+"/"+name+"/"+state, func(b *testing.B) {
					cfg := Config{DomainMin: -1, DomainMax: 1, Bins: 81, NormalQ: 33, NormalRule: "gauss_hermite", Alpha: .02, Epsilon: .4, Degree: 15, Recommendations: 10, Recommender: "random", Steepness: 1, Support: .4, Dynamics: dynamics, Packets: 2, StructureMode: "histogram_l0", CompressionBounds: bounds, RewiringProbability: .04}
					if state == "clustered" {
						cfg.InitialPositions = []float64{-.65, -.2, .2, .65}
						cfg.InitialMasses = []float64{.25, .25, .25, .25}
					}
					s, err := NewSolver(cfg)
					if err != nil {
						b.Fatal(err)
					}
					x, mass, edge := append([]float64(nil), s.X...), append([]float64(nil), s.Mass...), append([]float64(nil), s.Edge...)
					// Populate reusable packet and numerical workspaces before timing
					// repeated steps; constructor/cold-start cost is a separate workload.
					if err := s.Step(); err != nil {
						b.Fatal(err)
					}
					b.ReportAllocs()
					b.ResetTimer()
					for iteration := 0; iteration < b.N; iteration++ {
						copy(s.X, x)
						copy(s.Mass, mass)
						copy(s.Edge, edge)
						if err := s.Step(); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
