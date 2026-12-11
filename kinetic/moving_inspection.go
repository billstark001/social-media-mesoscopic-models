package kinetic

import (
	"fmt"
	"math"
	"smp-meso/numerics"
	"smp-meso/protocol"
)

func newMovingTraceSession(r RunRequest, o TraceOptions) (*TraceSession, error) {
	if !isFiniteNonnegative(o.PhysicalStep) || o.PhysicalStep == 0 || math.Abs(o.PhysicalStep-r.Dt) > 1e-12 {
		return nil, fmt.Errorf("measure_moving physical_dt must equal positive dt")
	}
	if err := validateSnapshotSteps(o.SnapshotSteps, r.Steps); err != nil {
		return nil, err
	}
	initialCount := r.OpinionBins
	if o.InitialState != nil && o.InitialState.Positions != nil {
		x, _, err := o.InitialState.Positions.DecodeFloat64()
		if err != nil {
			return nil, err
		}
		initialCount = len(x)
	}
	if err := r.validateMovingWorkingSet(len(o.SnapshotSteps)+1, initialCount, true); err != nil {
		return nil, err
	}
	m, err := newMovingRuntime(r, o.InitialState)
	if err != nil {
		return nil, err
	}
	// Trace state exports require native arrays even when ordinary snapshot flags
	// are disabled. Keep their workspace in the public request budget.
	checked := r
	checked.Snapshots.Rho = true
	checked.Snapshots.Edge = true
	checked.Snapshots.Velocity = true
	checked.Snapshots.NodePotential = true
	checked.Snapshots.EdgePotential = true
	steps := make([]float64, len(o.SnapshotSteps))
	for i, k := range o.SnapshotSteps {
		steps[i] = float64(k)
	}
	checked.Snapshots.RecordSteps, err = protocol.EncodeFloat64(steps, len(steps))
	if err != nil {
		return nil, err
	}
	if err = checked.validateWorkingSet(len(steps) + 1); err != nil {
		return nil, err
	}
	out := &TraceResult{Axis: append([]float64(nil), m.observationAxis...)}
	schedule := newRecordSchedule(r.RecordEvery, r.Steps, o.SnapshotSteps)
	inspector := newStateInspector(m.axis, r.Dynamics.Tolerance, r.OutDegree)
	cumulativeRw, cumulativeMotion := 0.0, 0.0
	record := func(k int) error {
		s := m.solver
		m.record(k)
		inspector.updateGeometry(m.axis)
		frame := inspector.describe(s.Mass, s.Edge)
		frame.Step = k
		frame.Time = float64(k) * r.Dt
		frame.BudgetRewire = cumulativeRw
		frame.BudgetMotion = cumulativeMotion
		if schedule.StateSnapshot(k, m.status.Stop) {
			frame.Positions = append([]float64(nil), m.axis...)
			frame.Rho = append([]float64(nil), s.Mass...)
			frame.Edge = append([]float64(nil), s.Edge...)
			frame.ProjectedRho = make([]float64, r.OpinionBins)
			frame.ProjectedEdge = make([]float64, r.OpinionBins*r.OpinionBins)
			m.projectInto(frame.ProjectedRho, frame.ProjectedEdge, s.Edge)
			fields, err := s.Inspect()
			if err != nil {
				return err
			}
			frame.Velocity = make([]float64, len(s.Mass))
			for i, d := range fields.Mean {
				frame.Velocity[i] = r.Dynamics.Influence * m.scale * d
			}
			np, ep := make([]float64, len(s.Mass)), make([]float64, len(s.Mass))
			inspector.interaction.PotentialsExactPositive(s.Mass, s.Edge, np, ep)
			frame.NodePotential = np
			frame.EdgePotential = make([]*float64, len(ep))
			for i, v := range ep {
				if !math.IsNaN(v) {
					v := v
					frame.EdgePotential[i] = &v
				}
			}
		}
		out.Frames = append(out.Frames, frame)
		return nil
	}
	advance := func(next int) error {
		before, afterRw := 0.0, 0.0
		if o.EnergyBudgets {
			inspector.updateGeometry(m.axis)
			_, before = inspector.interaction.Energies(m.solver.Mass, m.solver.Edge)
		}
		onRewire := func(edge []float64) {
			if o.EnergyBudgets {
				_, afterRw = inspector.interaction.Energies(m.solver.Mass, edge)
				cumulativeRw += afterRw - before
			}
		}
		if err := m.advance(next, onRewire); err != nil {
			return err
		}
		if o.EnergyBudgets {
			inspector.updateGeometry(m.axis)
			_, after := inspector.interaction.Energies(m.solver.Mass, m.solver.Edge)
			cumulativeMotion += after - afterRw
		}
		return nil
	}
	observe := func(step int) (bool, error) {
		if step == 0 || schedule.TraceRecord(step, m.status.Stop) {
			if err := record(step); err != nil {
				return false, err
			}
		}
		return m.status.Stop, nil
	}
	execution, err := newExecution(r.Steps, advance, observe)
	if err != nil {
		return nil, err
	}
	result := func() TraceResult {
		outcome := m.measure.Outcome()
		if r.Observables.Pathway {
			v := outcome.Pathway
			out.Pathway = &v
		}
		out.Polarization = outcome.Polarization
		out.Homophily = outcome.Homophily
		status := m.stopStatus()
		reason := status.reason
		if !status.stop && execution.Step() < r.Steps {
			reason = "partial_horizon"
		}
		n := len(m.solver.Mass)
		out.Diagnostics = Diagnostics{Backend: numerics.ActiveBackend.Name(), StateDimension: 2*n + n*n,
			RecordedPoints: len(out.Frames), ElapsedSeconds: execution.elapsed.Seconds(),
			OpinionMethod: "measure_moving", Recommender: normalize(r.Recommender.Type),
			MaxNodeMassResidual: m.solver.MaxMassResidual, MaxFixedDegreeResidual: m.solver.MaxDegreeResidual,
			ExecutedSteps: execution.Step(), StopReason: reason, Converged: status.stop,
			FinalStateL1Rate: status.stateL1Rate, FinalNodeEnergyRate: status.nodeEnergyRate,
			FinalEdgeEnergyRate: status.edgeEnergyRate, StableSteps: status.stableSteps, Moving: m.diagnostics()}
		return *out
	}
	return &TraceSession{execution: execution, result: result}, nil
}

func inspectMovingState(r RunRequest, p *protocol.NodeEdgeProjection) (FrozenFields, error) {
	m, err := newMovingRuntime(r, p)
	if err != nil {
		return FrozenFields{}, err
	}
	s := m.solver
	n := len(s.Mass)
	f, err := s.Inspect()
	if err != nil {
		return FrozenFields{}, err
	}
	out := FrozenFields{Axis: append([]float64(nil), m.axis...), NeighborKernel: f.Neighbor, RecommendationKernel: f.Recommendation, Concordance: make([]float64, n*n), Mean: f.Mean, HKSecond: f.HKSecond, DeffuantSecond: f.DDSecond, RewiringFlux: make([]float64, n*n), Eligibility: f.Eligibility}
	for i, x := range m.axis {
		out.Mean[i] *= m.scale
		out.HKSecond[i] *= m.scale * m.scale
		out.DeffuantSecond[i] *= m.scale * m.scale
		for j, y := range m.axis {
			if math.Abs(y-x) <= r.Dynamics.Tolerance {
				out.Concordance[i*n+j] = 1
			}
		}
	}
	for i, v := range f.Rewired {
		out.RewiringFlux[i] = (v - s.Edge[i]) / r.Dt
	}
	// This private runtime is discarded: one production step supplies the exact
	// compressed common transition and its actual destination support.
	if err = s.Step(); err != nil {
		return FrozenFields{}, err
	}
	out.Transition = append([]float64(nil), s.LastTransition.Dense...)
	out.NextPositions = make([]float64, n)
	for i, x := range s.X {
		out.NextPositions[i] = m.center + m.scale*x
	}
	return out, nil
}
