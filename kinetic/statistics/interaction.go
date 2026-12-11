package statistics

import "math"

// InteractionPlan evaluates the bounded-confidence kernel on supplied opinion
// supports, including fixed cell centres and actual moving positions. Density
// arrays are point or cell masses, so sums carry no grid-spacing factors.
type InteractionPlan struct {
	size        int
	outDegree   float64
	cutoff      float64
	interaction []float64
}

// NewInteractionPlan constructs W_ij = 0.5*min((x_i-x_j)^2, epsilon^2).
func NewInteractionPlan(axis []float64, epsilon float64, outDegree int) *InteractionPlan {
	plan := &InteractionPlan{outDegree: float64(outDegree), cutoff: epsilon * epsilon}
	plan.UpdateGeometry(axis)
	return plan
}

// UpdateGeometry retains workspace while replacing all pair weights with those
// of the supplied actual positions. The input axis is not retained.
func (plan *InteractionPlan) UpdateGeometry(axis []float64) {
	size := len(axis)
	plan.size = size
	plan.interaction = resizeWorkspace(plan.interaction, size*size)
	for source, x := range axis {
		for target, y := range axis {
			difference := x - y
			plan.interaction[source*size+target] = 0.5 * math.Min(difference*difference, plan.cutoff)
		}
	}
}

// Energies returns U_rho and U_E for one kinetic state.
func (plan *InteractionPlan) Energies(rho, edge []float64) (float64, float64) {
	node, edgeEnergy := 0.0, 0.0
	for source := 0; source < plan.size; source++ {
		for target := 0; target < plan.size; target++ {
			index := source*plan.size + target
			weight := plan.interaction[index]
			node += weight * rho[source] * rho[target]
			edgeEnergy += weight * edge[index]
		}
	}
	return 0.5 * node, edgeEnergy / plan.outDegree
}

// Potentials returns Phi_rho on every cell and conditional Phi_E on every
// occupied source cell. Phi_E is NaN where the source row has zero mass.
func (plan *InteractionPlan) Potentials(rho, edge, node, edgePotential []float64) {
	plan.potentials(rho, edge, node, edgePotential, 1e-15)
}

// PotentialsExactPositive retains the conditional law of every positive row.
// It is used by actual-support exports; the legacy thresholded API is unchanged.
func (plan *InteractionPlan) PotentialsExactPositive(rho, edge, node, edgePotential []float64) {
	plan.potentials(rho, edge, node, edgePotential, 0)
}

func (plan *InteractionPlan) potentials(rho, edge, node, edgePotential []float64, minimumRowMass float64) {
	for source := 0; source < plan.size; source++ {
		nodeValue, edgeValue, rowMass := 0.0, 0.0, 0.0
		for target := 0; target < plan.size; target++ {
			index := source*plan.size + target
			weight := plan.interaction[index]
			nodeValue += weight * rho[target]
			edgeValue += weight * edge[index]
			rowMass += edge[index]
		}
		node[source] = nodeValue
		if rowMass > minimumRowMass {
			edgePotential[source] = edgeValue / rowMass
		} else {
			edgePotential[source] = math.NaN()
		}
	}
}
