package movingmoment

import (
	"math"
	"testing"
)

func TestNewSolverRequiresExplicitConfiguration(t *testing.T) {
	if _, err := NewSolver(Config{}); err == nil {
		t.Fatal("empty production configuration acquired fixture defaults")
	}
	for name, clear := range map[string]func(*Config){
		"domain":           func(c *Config) { c.DomainMin, c.DomainMax = 0, 0 },
		"bins":             func(c *Config) { c.Bins = 0 },
		"quadrature count": func(c *Config) { c.NormalQ = 0 },
		"quadrature rule":  func(c *Config) { c.NormalRule = "" },
		"degree":           func(c *Config) { c.Degree = 0 },
		"recommendations":  func(c *Config) { c.Recommendations = 0 },
		"recommender":      func(c *Config) { c.Recommender = "" },
		"dynamics":         func(c *Config) { c.Dynamics = "" },
		"structure mode":   func(c *Config) { c.StructureMode = "" },
		"packets":          func(c *Config) { c.Packets = 0 },
		"epsilon":          func(c *Config) { c.Epsilon = 0 },
		"support":          func(c *Config) { c.Support = 0 },
		"steepness":        func(c *Config) { c.Steepness = 0 },
	} {
		t.Run(name, func(t *testing.T) {
			cfg := fixtureConfig(Config{})
			clear(&cfg)
			if _, err := NewSolver(cfg); err == nil {
				t.Fatal("missing numerical parameter accepted")
			}
		})
	}
}

func TestNewSolverUsesCanonicalNamesAndRetainsZeroClocks(t *testing.T) {
	for _, name := range []string{"opinion", "structure", "structure_l0", " Opinion_Random "} {
		cfg := fixtureConfig(Config{})
		cfg.Recommender = name
		if _, err := NewSolver(cfg); err == nil {
			t.Fatalf("internal recommender alias %q accepted", name)
		}
	}
	for _, name := range []string{"dd", "HK", " deffuant "} {
		cfg := fixtureConfig(Config{})
		cfg.Dynamics = name
		if _, err := NewSolver(cfg); err == nil {
			t.Fatalf("internal dynamics alias %q accepted", name)
		}
	}
	for _, name := range []string{"random", "opinion_random", "structure_random_l0"} {
		cfg := fixtureConfig(Config{})
		cfg.Recommender, cfg.Alpha, cfg.RewiringProbability = name, 0, 0
		s, err := NewSolver(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if s.Config.Alpha != 0 || s.Config.RewiringProbability != 0 || s.Config.Recommender != name {
			t.Fatal("explicit zero clocks or canonical identity changed")
		}
	}
}

func TestNewSolverRejectsNonfinitePhysicalParameters(t *testing.T) {
	for _, value := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		for name, set := range map[string]func(*Config, float64){
			"alpha":          func(c *Config, x float64) { c.Alpha = x },
			"rewiring":       func(c *Config, x float64) { c.RewiringProbability = x },
			"random mixture": func(c *Config, x float64) { c.RandomRatio = x },
			"epsilon":        func(c *Config, x float64) { c.Epsilon = x },
			"support":        func(c *Config, x float64) { c.Support = x },
			"steepness":      func(c *Config, x float64) { c.Steepness = x },
		} {
			cfg := fixtureConfig(Config{})
			set(&cfg, value)
			if _, err := NewSolver(cfg); err == nil {
				t.Fatalf("nonfinite %s accepted", name)
			}
		}
	}
}
