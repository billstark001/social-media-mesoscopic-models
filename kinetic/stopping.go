package kinetic

import (
	"math"
	"smp-meso/internal/stopcontrol"
	"smp-meso/kinetic/statistics"
)

type stoppingStatus struct {
	stop           bool
	reason         string
	stateL1Rate    float64
	nodeEnergyRate float64
	edgeEnergyRate float64
	stableSteps    int
}

type stoppingPlan struct {
	control            *stopcontrol.Controller
	outDegree          float64
	interaction        *statistics.InteractionPlan
	previousStep       int
	previousRho        []float64
	previousEdge       []float64
	previousNode       float64
	previousEdgeEnergy float64
	status             stoppingStatus
}

func newStoppingPlan(request RunRequest, axis []float64, current *state) *stoppingPlan {
	cfg := request.Stopping
	control := stopcontrol.New(stopcontrol.Config{
		Mode: normalize(cfg.Mode), CheckEvery: cfg.CheckEvery,
		MinimumSteps: cfg.MinimumSteps, PatienceSteps: cfg.PatienceSteps,
		StateTolerance: cfg.StateL1Tolerance, EnergyAbsoluteTolerance: cfg.EnergyAbsoluteTolerance,
		EnergyRelativeTolerance: cfg.EnergyRelativeTolerance,
	})
	if normalize(request.Stopping.Mode) == "fixed_steps" {
		return &stoppingPlan{control: control, outDegree: float64(request.OutDegree)}
	}
	interaction := statistics.NewInteractionPlan(axis, request.Dynamics.Tolerance, request.OutDegree)
	node, edgeEnergy := interaction.Energies(current.Rho, current.Edge)
	return &stoppingPlan{
		control: control, outDegree: float64(request.OutDegree), interaction: interaction,
		previousRho:  append([]float64(nil), current.Rho...),
		previousEdge: append([]float64(nil), current.Edge...),
		previousNode: node, previousEdgeEnergy: edgeEnergy,
	}
}

func l1Rate(current, previous []float64, elapsed int, scale float64) float64 {
	total := 0.0
	for index, value := range current {
		total += math.Abs(value - previous[index])
	}
	return total / (float64(elapsed) * scale)
}

func (plan *stoppingPlan) check(step int, current *state) stoppingStatus {
	if !plan.control.Due(step) {
		return plan.status
	}
	elapsed := step - plan.previousStep
	stateRate := math.Max(
		l1Rate(current.Rho, plan.previousRho, elapsed, 1),
		l1Rate(current.Edge, plan.previousEdge, elapsed, plan.outDegree),
	)
	node, edgeEnergy := plan.interaction.Energies(current.Rho, current.Edge)
	nodeRate := math.Abs(node-plan.previousNode) / float64(elapsed)
	edgeRate := math.Abs(edgeEnergy-plan.previousEdgeEnergy) / float64(elapsed)
	decision := plan.control.Evaluate(step, elapsed, stopcontrol.Sample{
		StateRate: stateRate, NodeEnergyRate: nodeRate, EdgeEnergyRate: edgeRate,
		PreviousNodeEnergy: plan.previousNode, NodeEnergy: node,
		PreviousEdgeEnergy: plan.previousEdgeEnergy, EdgeEnergy: edgeEnergy,
	})
	copy(plan.previousRho, current.Rho)
	copy(plan.previousEdge, current.Edge)
	plan.previousNode = node
	plan.previousEdgeEnergy = edgeEnergy
	plan.previousStep = step
	plan.status = stoppingStatus{
		stop: decision.Stop, reason: decision.Reason, stateL1Rate: decision.StateRate,
		nodeEnergyRate: decision.NodeEnergyRate, edgeEnergyRate: decision.EdgeEnergyRate,
		stableSteps: decision.StableSteps,
	}
	return plan.status
}
