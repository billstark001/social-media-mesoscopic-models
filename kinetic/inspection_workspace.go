package kinetic

import (
	"math"
	"smp-meso/kinetic/statistics"
)

// stateInspector owns the geometric kernel and scalar scratch shared by trace
// frames, potentials, and energy-budget measurements. No workspace escapes in
// an InspectionFrame.
type stateInspector struct {
	axis        []float64
	incoming    []float64
	interaction *statistics.InteractionPlan
	epsilon     float64
	degree      int
}

func newStateInspector(axis []float64, epsilon float64, degree int) *stateInspector {
	return &stateInspector{
		axis: append([]float64(nil), axis...), incoming: make([]float64, len(axis)),
		interaction: statistics.NewInteractionPlan(axis, epsilon, degree),
		epsilon:     epsilon, degree: degree,
	}
}

func (inspector *stateInspector) updateGeometry(axis []float64) {
	changed := len(axis) != len(inspector.axis)
	if !changed {
		for i, x := range axis {
			if math.Float64bits(x) != math.Float64bits(inspector.axis[i]) {
				changed = true
				break
			}
		}
	}
	if !changed {
		return
	}
	inspector.axis = append(inspector.axis[:0], axis...)
	if cap(inspector.incoming) < len(axis) {
		inspector.incoming = make([]float64, len(axis))
	} else {
		inspector.incoming = inspector.incoming[:len(axis)]
	}
	inspector.interaction.UpdateGeometry(axis)
}

func (inspector *stateInspector) describe(rho, edge []float64) InspectionFrame {
	axis, epsilon, degree := inspector.axis, inspector.epsilon, inspector.degree
	u, e := inspector.interaction.Energies(rho, edge)
	f := InspectionFrame{NodeEnergy: u, EdgeEnergy: e}
	mean := 0.0
	for i, x := range axis {
		mean += x * rho[i]
	}
	incoming := inspector.incoming
	clear(incoming)
	for i, x := range axis {
		f.Variance += rho[i] * (x - mean) * (x - mean)
		for j, y := range axis {
			incoming[j] += edge[i*len(axis)+j] / float64(degree)
			if math.Abs(x-y) > epsilon {
				f.Discordant += edge[i*len(axis)+j] / float64(degree)
			}
		}
	}
	for i, x := range axis {
		for j, y := range axis {
			f.ReferenceEnergy += .5 * math.Min((x-y)*(x-y), epsilon*epsilon) * rho[i] * incoming[j]
		}
	}
	return f
}
