package movingmoment

import (
	"fmt"
	"math"
	"smp-meso/internal/stopcontrol"
	"strings"
)

type StoppingConfig struct {
	Mode                    string  `json:"mode"`
	MinimumSteps            int     `json:"minimum_steps"`
	CheckEvery              int     `json:"check_every"`
	PatienceSteps           int     `json:"patience_steps"`
	StateL1Tolerance        float64 `json:"state_l1_tolerance"`
	EnergyAbsoluteTolerance float64 `json:"energy_absolute_tolerance"`
	EnergyRelativeTolerance float64 `json:"energy_relative_tolerance"`
}

type StoppingStatus struct {
	Stop            bool    `json:"converged"`
	Reason          string  `json:"reason"`
	StateL1Rate     float64 `json:"state_l1_rate_upper_bound"`
	NodeStateL1Rate float64 `json:"node_state_l1_rate_upper_bound"`
	EdgeStateL1Rate float64 `json:"edge_state_l1_rate_upper_bound"`
	NodeEnergyRate  float64 `json:"node_energy_rate"`
	EdgeEnergyRate  float64 `json:"edge_energy_rate"`
	StableSteps     int     `json:"stable_steps"`
}

type StoppingPlan struct {
	previousStep                                     int
	previousPositions, previousMasses, previousEdges []float64
	previousNodeEnergy, previousEdgeEnergy           float64
	control                                          *stopcontrol.Controller
	status                                           StoppingStatus
}

// CommonHatStateBounds bounds the common fixed-hat representation TV changes
// without treating same-cell moving supports as stationary. It is a stopping
// diagnostic only: no hat remapping modifies the numerical state.
func CommonHatStateBounds(previousPositions, previousMasses, previousEdges, currentPositions, currentMasses, currentEdges []float64, degree, h float64) (node, edge float64, err error) {
	n := len(previousMasses)
	if degree <= 0 || h <= 0 || len(previousPositions) != n || len(currentPositions) != n || len(currentMasses) != n || len(previousEdges) != n*n || len(currentEdges) != n*n {
		return 0, 0, fmt.Errorf("invalid common-hat state dimensions/scales")
	}
	row, col := make([]float64, n), make([]float64, n)
	nodeMassChange, edgeMassChange := 0., 0.
	for i, m := range currentMasses {
		nodeMassChange += math.Abs(m - previousMasses[i])
	}
	for i := 0; i < n; i++ {
		for j, old := range previousEdges[i*n : (i+1)*n] {
			edgeMassChange += math.Abs(currentEdges[i*n+j] - old)
			row[i] += old
			col[j] += old
		}
	}
	nodeMotion, edgeMotion := 0., 0.
	for i, old := range previousPositions {
		movement := min(2, 2*math.Abs(currentPositions[i]-old)/h)
		nodeMotion += previousMasses[i] * movement
		edgeMotion += (row[i] + col[i]) * movement / degree
	}
	return nodeMassChange + nodeMotion, edgeMassChange/degree + edgeMotion, nil
}

func NewStoppingPlan(s *Solver, cfg StoppingConfig) (*StoppingPlan, error) {
	cfg.Mode = strings.ToLower(strings.TrimSpace(cfg.Mode))
	if cfg.Mode == "" {
		cfg.Mode = "fixed_steps"
	}
	if cfg.CheckEvery == 0 {
		cfg.CheckEvery = 10
	}
	switch cfg.Mode {
	case "fixed_steps", "state", "energy", "state_and_energy", "state_or_energy":
	default:
		return nil, fmt.Errorf("unsupported stopping mode %q", cfg.Mode)
	}
	if cfg.MinimumSteps < 0 || cfg.CheckEvery < 1 || cfg.PatienceSteps < 0 || cfg.StateL1Tolerance < 0 || cfg.EnergyAbsoluteTolerance < 0 || cfg.EnergyRelativeTolerance < 0 {
		return nil, fmt.Errorf("invalid stopping parameters")
	}
	control := stopcontrol.New(stopcontrol.Config{Mode: cfg.Mode, CheckEvery: cfg.CheckEvery,
		MinimumSteps: cfg.MinimumSteps, PatienceSteps: cfg.PatienceSteps,
		StateTolerance: cfg.StateL1Tolerance, EnergyAbsoluteTolerance: cfg.EnergyAbsoluteTolerance,
		EnergyRelativeTolerance: cfg.EnergyRelativeTolerance})
	p := &StoppingPlan{control: control, status: StoppingStatus{Reason: "maximum_steps"}}
	if cfg.Mode == "fixed_steps" {
		return p, nil
	}
	p.previousPositions = append([]float64(nil), s.X...)
	p.previousMasses = append([]float64(nil), s.Mass...)
	p.previousEdges = append([]float64(nil), s.Edge...)
	p.previousNodeEnergy, p.previousEdgeEnergy = s.Energies()
	return p, nil
}

func (p *StoppingPlan) Check(step int, s *Solver) StoppingStatus {
	if !p.control.Due(step) {
		return p.status
	}
	elapsed := step - p.previousStep
	if elapsed <= 0 {
		panic("stopping checks must have increasing steps")
	}
	node, edge, err := CommonHatStateBounds(p.previousPositions, p.previousMasses, p.previousEdges, s.X, s.Mass, s.Edge, float64(s.Config.Degree), s.H)
	if err != nil {
		panic(err)
	}
	nodeRate, edgeRate := node/float64(elapsed), edge/float64(elapsed)
	nodeEnergy, edgeEnergy := s.Energies()
	nodeEnergyRate := math.Abs(nodeEnergy-p.previousNodeEnergy) / float64(elapsed)
	edgeEnergyRate := math.Abs(edgeEnergy-p.previousEdgeEnergy) / float64(elapsed)
	decision := p.control.Evaluate(step, elapsed, stopcontrol.Sample{
		StateRate: max(nodeRate, edgeRate), NodeEnergyRate: nodeEnergyRate, EdgeEnergyRate: edgeEnergyRate,
		PreviousNodeEnergy: p.previousNodeEnergy, NodeEnergy: nodeEnergy,
		PreviousEdgeEnergy: p.previousEdgeEnergy, EdgeEnergy: edgeEnergy,
	})
	p.previousStep = step
	copy(p.previousPositions, s.X)
	copy(p.previousMasses, s.Mass)
	copy(p.previousEdges, s.Edge)
	p.previousNodeEnergy, p.previousEdgeEnergy = nodeEnergy, edgeEnergy
	p.status = StoppingStatus{Stop: decision.Stop, Reason: decision.Reason, StateL1Rate: decision.StateRate,
		NodeStateL1Rate: nodeRate, EdgeStateL1Rate: edgeRate, NodeEnergyRate: decision.NodeEnergyRate,
		EdgeEnergyRate: decision.EdgeEnergyRate, StableSteps: decision.StableSteps}
	return p.status
}
