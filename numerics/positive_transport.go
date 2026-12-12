package numerics

// TransportPositiveNodeEdges applies the supplied common positive map to node
// mass and both edge endpoints. It does not prune, normalize, repair, or select
// a dense backend. Callers own transition construction and state validation.
// All destination and scratch arrays must be distinct from the inputs.
//
// Node arithmetic retains source/entry order. Edge reductions retain the same
// order for every worker count. Only exact-zero source masses and matrix
// values are skipped. A zero-mass target column is not filtered: invalid
// incoming edges must remain available to the caller's validation.
func TransportPositiveNodeEdges(nextMass, nextEdge, scratch, mass, edge []float64, transition *SparseTransition, workers int) {
	n := transition.Size
	clear(nextMass)
	clear(nextEdge)
	clear(scratch)
	touchedRows := make([]bool, n)
	for source, value := range mass {
		if value == 0 {
			continue
		}
		for _, entry := range transition.Rows[source] {
			nextMass[entry.Index] += value * entry.Weight
			// Reachability uses the transition entry itself, not nextMass:
			// a positive node product may underflow while its edge does not.
			touchedRows[entry.Index] = true
		}
	}
	ForRanges(n, workers, func(first, last int) {
		for source, sourceMass := range mass {
			if sourceMass == 0 {
				continue
			}
			row := edge[source*n : (source+1)*n]
			for column := first; column < last; column++ {
				value := row[column]
				if value == 0 {
					continue
				}
				for _, entry := range transition.Rows[source] {
					scratch[entry.Index*n+column] += value * entry.Weight
				}
			}
		}
	})
	ForRanges(n, workers, func(first, last int) {
		for row := first; row < last; row++ {
			if !touchedRows[row] {
				continue
			}
			for column, value := range scratch[row*n : (row+1)*n] {
				if value == 0 {
					continue
				}
				for _, entry := range transition.Rows[column] {
					nextEdge[row*n+entry.Index] += value * entry.Weight
				}
			}
		}
	})
}
