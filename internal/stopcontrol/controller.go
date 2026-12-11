// Package stopcontrol applies stopping decisions to representation-specific rates.
// State distances, energies and checkpoint histories belong to the caller.
package stopcontrol

import "math"

type Config struct {
	Mode                                             string
	CheckEvery, MinimumSteps, PatienceSteps          int
	StateTolerance                                   float64
	EnergyAbsoluteTolerance, EnergyRelativeTolerance float64
}

type Sample struct {
	StateRate, NodeEnergyRate, EdgeEnergyRate float64
	PreviousNodeEnergy, NodeEnergy            float64
	PreviousEdgeEnergy, EdgeEnergy            float64
}

type Decision struct {
	Stop                                      bool
	Reason                                    string
	StateRate, NodeEnergyRate, EdgeEnergyRate float64
	StableSteps                               int
}

type Controller struct {
	config      Config
	stableSteps int
}

// New accepts a validated configuration with a normalized mode.
func New(config Config) *Controller { return &Controller{config: config} }

func (c *Controller) Due(step int) bool {
	return c.config.Mode != "fixed_steps" && step > 0 && step%c.config.CheckEvery == 0
}

func energyStable(rate, previous, current, absolute, relative float64) bool {
	scale := math.Max(math.Abs(previous), math.Abs(current))
	return rate <= absolute+relative*scale
}

// Evaluate consumes one checkpoint. elapsed is the distance from the caller's
// previous measurement, including checkpoints before MinimumSteps.
func (c *Controller) Evaluate(step, elapsed int, sample Sample) Decision {
	stateStable := sample.StateRate <= c.config.StateTolerance
	energiesStable := energyStable(sample.NodeEnergyRate, sample.PreviousNodeEnergy, sample.NodeEnergy,
		c.config.EnergyAbsoluteTolerance, c.config.EnergyRelativeTolerance) &&
		energyStable(sample.EdgeEnergyRate, sample.PreviousEdgeEnergy, sample.EdgeEnergy,
			c.config.EnergyAbsoluteTolerance, c.config.EnergyRelativeTolerance)
	stable := false
	switch c.config.Mode {
	case "state":
		stable = stateStable
	case "energy":
		stable = energiesStable
	case "state_and_energy":
		stable = stateStable && energiesStable
	case "state_or_energy":
		stable = stateStable || energiesStable
	}
	if step < c.config.MinimumSteps {
		stable = false
	}
	if stable {
		c.stableSteps += elapsed
	} else {
		c.stableSteps = 0
	}
	return Decision{
		Stop:   stable && step >= c.config.MinimumSteps && c.stableSteps >= c.config.PatienceSteps,
		Reason: "converged_" + c.config.Mode, StateRate: sample.StateRate,
		NodeEnergyRate: sample.NodeEnergyRate, EdgeEnergyRate: sample.EdgeEnergyRate,
		StableSteps: c.stableSteps,
	}
}
