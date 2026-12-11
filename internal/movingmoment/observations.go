package movingmoment

// Energies evaluates the actual-support state used by stopping diagnostics.
func (s *Solver) Energies() (float64, float64) {
	node, edge := 0., 0.
	n := len(s.Mass)
	for i, mi := range s.Mass {
		if mi == 0 {
			continue
		}
		for j, mj := range s.Mass {
			if mj == 0 {
				continue
			}
			w := .5 * min((s.X[i]-s.X[j])*(s.X[i]-s.X[j]), s.Config.Epsilon*s.Config.Epsilon)
			node += .5 * w * mi * mj
			edge += w * s.Edge[i*n+j] / float64(s.Config.Degree)
		}
	}
	return node, edge
}
