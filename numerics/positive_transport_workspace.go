package numerics

// PositiveTransportWorkspace owns the intermediate matrix for repeated common
// positive node/edge transports. Its zero value is ready for use. Unlike the
// caller-owned scratch argument of TransportPositiveNodeEdges, this matrix is
// never exposed: only rows written by a prior call need clearing on reuse.
// A workspace must not be copied after first use or used concurrently.
// Destinations must be distinct
// from each other and from every input, as in TransportPositiveNodeEdges.
type PositiveTransportWorkspace struct {
	size    int
	scratch []float64
	seen    []bool
	rows    []int
}

// Transport applies the same source/column/entry reductions as the general
// transport. It retains complete destination clears, including when callers
// have modified an old output buffer, and keeps zero-node-mass target columns.
func (w *PositiveTransportWorkspace) Transport(nextMass, nextEdge, mass, edge []float64, transition *SparseTransition, workers int) {
	n := transition.Size
	if w.size != n || len(w.scratch) != n*n {
		w.size = n
		w.scratch = make([]float64, n*n)
		w.seen = make([]bool, n)
		w.rows = make([]int, 0, n)
	}
	clear(nextMass)
	clear(nextEdge)
	if len(w.rows) == n {
		// A single contiguous clear is preferable when every row was used.
		clear(w.scratch)
		clear(w.seen)
	} else {
		for _, row := range w.rows {
			clear(w.scratch[row*n : (row+1)*n])
			w.seen[row] = false
		}
	}
	w.rows = w.rows[:0]
	for source, value := range mass {
		if value == 0 {
			continue
		}
		for _, entry := range transition.Rows[source] {
			nextMass[entry.Index] += value * entry.Weight
			// Do not derive reachability from nextMass: its positive weighted
			// product can underflow even when an edge product remains positive.
			if !w.seen[entry.Index] {
				w.seen[entry.Index] = true
				w.rows = append(w.rows, entry.Index)
			}
		}
	}
	if workers <= 1 {
		positiveTransportSources(w.scratch, mass, edge, transition, 0, n)
		positiveTransportRows(nextEdge, w.scratch, transition, w.rows, 0, len(w.rows))
		return
	}
	ForRanges(n, workers, func(first, last int) {
		positiveTransportSources(w.scratch, mass, edge, transition, first, last)
	})
	// Row order does not participate in a reduction. Each selected row still
	// visits source columns and transition entries in their original order.
	ForRanges(len(w.rows), workers, func(first, last int) {
		positiveTransportRows(nextEdge, w.scratch, transition, w.rows, first, last)
	})
}

func positiveTransportSources(scratch, mass, edge []float64, transition *SparseTransition, first, last int) {
	n := transition.Size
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
}

func positiveTransportRows(nextEdge, scratch []float64, transition *SparseTransition, rows []int, first, last int) {
	n := transition.Size
	for _, row := range rows[first:last] {
		for column, value := range scratch[row*n : (row+1)*n] {
			if value == 0 {
				continue
			}
			for _, entry := range transition.Rows[column] {
				nextEdge[row*n+entry.Index] += value * entry.Weight
			}
		}
	}
}
