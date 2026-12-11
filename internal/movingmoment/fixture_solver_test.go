package movingmoment

import "smp-meso/numerics"

// These defaults identify the imported scientific fixtures. They are confined
// to tests; production callers must supply a complete Config to NewSolver.
func fixtureConfig(cfg Config) Config {
	if cfg.DomainMin == 0 && cfg.DomainMax == 0 {
		cfg.DomainMin, cfg.DomainMax = -1, 1
	}
	if cfg.Bins == 0 {
		cfg.Bins = 81
	}
	if cfg.NormalQ == 0 {
		cfg.NormalQ = 33
	}
	if cfg.NormalRule == "" {
		cfg.NormalRule = numerics.GaussHermiteRule
	}
	if cfg.Alpha == 0 {
		cfg.Alpha = .02
	}
	if cfg.Epsilon == 0 {
		cfg.Epsilon = .4
	}
	if cfg.Degree == 0 {
		cfg.Degree = 15
	}
	if cfg.Recommendations == 0 {
		cfg.Recommendations = 10
	}
	if cfg.Recommender == "" {
		cfg.Recommender = "opinion_random"
	}
	if cfg.StructureMode == "" {
		cfg.StructureMode = "histogram_l0"
	}
	if cfg.Steepness == 0 {
		cfg.Steepness = 4
	}
	if cfg.Support == 0 {
		cfg.Support = .4
	}
	if cfg.Dynamics == "" {
		cfg.Dynamics = "hk"
	}
	if cfg.Packets == 0 {
		cfg.Packets = 2
	}
	return cfg
}

func newFixtureSolver(cfg Config) (*Solver, error) {
	return NewSolver(fixtureConfig(cfg))
}
