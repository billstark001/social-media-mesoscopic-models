package kinetic

import (
	"smp-meso/kinetic/statistics"
	"smp-meso/protocol"
)

type movingSnapshots struct {
	request                                    RunRequest
	schedule                                   snapshotSchedule
	data                                       map[string][]float64
	ledgers                                    []MovingLedger
	projectedRho, projectedEdge, projectedFlux []float64
	nativeInteraction, projectedInteraction    *statistics.InteractionPlan
}

func newMovingSnapshots(r RunRequest) (*movingSnapshots, error) {
	steps, err := r.snapshotSteps()
	if err != nil {
		return nil, err
	}
	if len(steps) == 0 && !r.Snapshots.FinalRho && !r.Snapshots.FinalEdge && !r.Snapshots.FinalNodePotential && !r.Snapshots.FinalEdgePotential {
		return nil, nil
	}
	c := &movingSnapshots{request: r, schedule: snapshotSchedule{steps: steps}, data: map[string][]float64{}}
	for _, k := range []string{"time", "native_positions", "native_masses", "node_energy", "edge_energy", "moving_ledger_steps"} {
		c.data[k] = []float64{}
	}
	flags := map[string]bool{"rho": r.Snapshots.Rho, "edge": r.Snapshots.Edge, "native_edge": r.Snapshots.Edge, "velocity": r.Snapshots.Velocity, "native_velocity": r.Snapshots.Velocity, "rewiring_flux": r.Snapshots.RewiringFlux, "native_rewiring_flux": r.Snapshots.RewiringFlux, "node_potential": r.Snapshots.NodePotential, "edge_potential": r.Snapshots.EdgePotential, "native_node_potential": r.Snapshots.NodePotential, "native_edge_potential": r.Snapshots.EdgePotential}
	for k, on := range flags {
		if on {
			c.data[k] = []float64{}
		}
	}
	return c, nil
}
func (c *movingSnapshots) append(k string, v []float64) {
	if _, ok := c.data[k]; ok {
		c.data[k] = append(c.data[k], v...)
	}
}

// The collector consumes these buffers immediately by append or encoding.
// Projected observations never share memory with retained native snapshots.
func (c *movingSnapshots) projectState(m *movingRuntime, needRho, needEdge bool) (rho, edge []float64) {
	b := m.request.OpinionBins
	if needRho {
		if c.projectedRho == nil {
			c.projectedRho = make([]float64, b)
		}
		rho = c.projectedRho
	}
	if needEdge {
		if c.projectedEdge == nil {
			c.projectedEdge = make([]float64, b*b)
		}
		edge = c.projectedEdge
	}
	m.projectInto(rho, edge, m.solver.Edge)
	return rho, edge
}

func (c *movingSnapshots) interactions(m *movingRuntime) (*statistics.InteractionPlan, *statistics.InteractionPlan) {
	r := m.request
	if c.nativeInteraction == nil {
		c.nativeInteraction = statistics.NewInteractionPlan(m.axis, r.Dynamics.Tolerance, r.OutDegree)
	} else {
		c.nativeInteraction.UpdateGeometry(m.axis)
	}
	if c.projectedInteraction == nil && (r.Snapshots.NodePotential || r.Snapshots.EdgePotential || r.Snapshots.FinalNodePotential || r.Snapshots.FinalEdgePotential) {
		c.projectedInteraction = statistics.NewInteractionPlan(m.observationAxis, r.Dynamics.Tolerance, r.OutDegree)
	}
	return c.nativeInteraction, c.projectedInteraction
}

func (c *movingSnapshots) record(step int, m *movingRuntime) error {
	if c == nil || !c.schedule.Wants(step) {
		return nil
	}
	s, r := m.solver, m.request
	potentials := r.Snapshots.NodePotential || r.Snapshots.EdgePotential
	rho, edge := c.projectState(m, r.Snapshots.Rho || r.Snapshots.Velocity || potentials, r.Snapshots.Edge || potentials)
	c.append("time", []float64{float64(step) * r.Dt})
	c.append("moving_ledger_steps", []float64{float64(step)})
	c.ledgers = append(c.ledgers, exportMovingLedger(s.LastLedger))
	c.append("rho", rho)
	c.append("edge", edge)
	c.append("native_positions", m.axis)
	c.append("native_masses", s.Mass)
	c.append("native_edge", s.Edge)
	interaction, projectedInteraction := c.interactions(m)
	u, e := interaction.Energies(s.Mass, s.Edge)
	c.append("node_energy", []float64{u})
	c.append("edge_energy", []float64{e})
	if r.Snapshots.Velocity || r.Snapshots.RewiringFlux {
		f, err := s.Inspect()
		if err != nil {
			return err
		}
		if r.Snapshots.Velocity {
			v, pv := make([]float64, len(s.Mass)), make([]float64, r.OpinionBins)
			for i, d := range f.Mean {
				v[i] = r.Dynamics.Influence * m.scale * d
				b := s.BinForPosition(s.X[i])
				pv[b] += s.Mass[i] * v[i]
			}
			for b, w := range rho {
				if w > 0 {
					pv[b] /= w
				}
			}
			c.append("velocity", pv)
			c.append("native_velocity", v)
		}
		if r.Snapshots.RewiringFlux {
			flux := make([]float64, len(s.Edge))
			for i, v := range f.Rewired {
				flux[i] = (v - s.Edge[i]) / r.Dt
			}
			if c.projectedFlux == nil {
				c.projectedFlux = make([]float64, r.OpinionBins*r.OpinionBins)
			}
			m.projectInto(nil, c.projectedFlux, flux)
			c.append("rewiring_flux", c.projectedFlux)
			c.append("native_rewiring_flux", flux)
		}
	}
	if r.Snapshots.NodePotential || r.Snapshots.EdgePotential {
		np, ep := make([]float64, len(s.Mass)), make([]float64, len(s.Mass))
		interaction.PotentialsExactPositive(s.Mass, s.Edge, np, ep)
		c.append("native_node_potential", np)
		c.append("native_edge_potential", ep)
		np, ep = make([]float64, r.OpinionBins), make([]float64, r.OpinionBins)
		projectedInteraction.PotentialsExactPositive(rho, edge, np, ep)
		c.append("node_potential", np)
		c.append("edge_potential", ep)
	}
	c.schedule.next++
	return nil
}
func (c *movingSnapshots) outcome(m *movingRuntime) (*SnapshotSeries, error) {
	if c == nil {
		return nil, nil
	}
	out := &SnapshotSeries{MovingLedgers: c.ledgers}
	count, b, n := c.schedule.next, m.request.OpinionBins, len(m.solver.Mass)
	entries := []struct {
		key    string
		target **protocol.EncodedArray
		shape  []int
	}{
		{"time", &out.Time, []int{count}}, {"moving_ledger_steps", &out.MovingLedgerSteps, []int{count}}, {"rho", &out.Rho, []int{count, b}}, {"edge", &out.Edge, []int{count, b, b}},
		{"native_positions", &out.NativePositions, []int{count, n}}, {"native_masses", &out.NativeMasses, []int{count, n}}, {"native_edge", &out.NativeEdge, []int{count, n, n}},
		{"velocity", &out.Velocity, []int{count, b}}, {"native_velocity", &out.NativeVelocity, []int{count, n}}, {"rewiring_flux", &out.RewiringFlux, []int{count, b, b}}, {"native_rewiring_flux", &out.NativeRewiringFlux, []int{count, n, n}},
		{"node_potential", &out.NodePotential, []int{count, b}}, {"edge_potential", &out.EdgePotential, []int{count, b}},
		{"native_node_potential", &out.NativeNodePotential, []int{count, n}}, {"native_edge_potential", &out.NativeEdgePotential, []int{count, n}},
		{"node_energy", &out.NodeEnergy, []int{count}}, {"edge_energy", &out.EdgeEnergy, []int{count}},
	}
	for _, e := range entries {
		var err error
		*e.target, err = encodeSnapshot(c.data[e.key], e.shape...)
		if err != nil {
			return nil, err
		}
	}
	r, s := m.request, m.solver
	potentials := r.Snapshots.FinalNodePotential || r.Snapshots.FinalEdgePotential
	rho, edge := c.projectState(m, r.Snapshots.FinalRho || potentials, r.Snapshots.FinalEdge || potentials)
	finals := []struct {
		on     bool
		target **protocol.EncodedArray
		v      []float64
		shape  []int
	}{
		{r.Snapshots.FinalRho, &out.FinalRho, rho, []int{b}}, {r.Snapshots.FinalEdge, &out.FinalEdge, edge, []int{b, b}},
		{r.Snapshots.FinalRho || r.Snapshots.FinalEdge, &out.FinalNativePositions, m.axis, []int{n}},
		{r.Snapshots.FinalRho || r.Snapshots.FinalEdge, &out.FinalNativeMasses, s.Mass, []int{n}}, {r.Snapshots.FinalEdge, &out.FinalNativeEdge, s.Edge, []int{n, n}},
	}
	for _, f := range finals {
		if f.on {
			var err error
			*f.target, err = encodeSnapshot(f.v, f.shape...)
			if err != nil {
				return nil, err
			}
		}
	}
	if r.Snapshots.FinalNodePotential || r.Snapshots.FinalEdgePotential {
		interaction, projectedInteraction := c.interactions(m)
		np, ep := make([]float64, n), make([]float64, n)
		interaction.PotentialsExactPositive(s.Mass, s.Edge, np, ep)
		pnp, pep := make([]float64, b), make([]float64, b)
		projectedInteraction.PotentialsExactPositive(rho, edge, pnp, pep)
		fs := []struct {
			on     bool
			target **protocol.EncodedArray
			v      []float64
			size   int
		}{
			{r.Snapshots.FinalNodePotential, &out.FinalNodePotential, pnp, b}, {r.Snapshots.FinalEdgePotential, &out.FinalEdgePotential, pep, b},
			{r.Snapshots.FinalNodePotential, &out.FinalNativeNodePotential, np, n}, {r.Snapshots.FinalEdgePotential, &out.FinalNativeEdgePotential, ep, n},
		}
		for _, f := range fs {
			if f.on {
				var err error
				*f.target, err = encodeSnapshot(f.v, f.size)
				if err != nil {
					return nil, err
				}
			}
		}
		// Potentials also require the corresponding actual positions to be interpretable.
		if out.FinalNativePositions == nil {
			var err error
			out.FinalNativePositions, err = encodeSnapshot(m.axis, n)
			if err != nil {
				return nil, err
			}
			out.FinalNativeMasses, err = encodeSnapshot(s.Mass, n)
			if err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}
