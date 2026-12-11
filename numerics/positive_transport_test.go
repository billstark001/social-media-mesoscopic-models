package numerics

import (
	"math"
	"testing"
)

// Frozen serial executor from the scientific moving baseline.
func frozenPositiveTransport(nextMass, nextEdge, scratch, mass, rewired []float64, t *SparseTransition) {
	n := t.Size
	clear(nextMass)
	clear(nextEdge)
	clear(scratch)
	for i, mass := range mass {
		if mass == 0 {
			continue
		}
		for _, p := range t.Rows[i] {
			nextMass[p.Index] += mass * p.Weight
		}
		for j, value := range rewired[i*n : (i+1)*n] {
			if value == 0 {
				continue
			}
			for _, p := range t.Rows[i] {
				scratch[p.Index*n+j] += value * p.Weight
			}
		}
	}
	for i := 0; i < n; i++ {
		for j, value := range scratch[i*n : (i+1)*n] {
			if value == 0 {
				continue
			}
			for _, p := range t.Rows[j] {
				nextEdge[i*n+p.Index] += value * p.Weight
			}
		}
	}
}

func TestPositiveTransportMatchesFrozenAndKeepsIncoming(t *testing.T) {
	for _, n := range []int{2, 7, 32} {
		mass, edge, dense := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
		rows := make([][]TransitionEntry, n)
		for i := 0; i < n; i++ {
			mass[i] = float64(i%4) / float64(n)
			for j := 0; j < n; j++ {
				edge[i*n+j] = float64((i*7+j*3)%11) / 17
				if i%4 == 0 {
					edge[i*n+j] = math.Copysign(0, -1)
				}
				p := []float64{0, math.SmallestNonzeroFloat64, 1e-300, .123, .7}[(i+j)%5]
				if p > 0 {
					rows[i] = append(rows[i], TransitionEntry{j, p})
					dense[i*n+j] = p
				}
			}
		}
		transition := &SparseTransition{Size: n, Rows: rows, Dense: dense}
		wantM, wantE, wantScratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
		frozenPositiveTransport(wantM, wantE, wantScratch, mass, edge, transition)
		for _, workers := range []int{1, 2, 4, 100} {
			gotM, gotE, scratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
			for i := range scratch {
				gotE[i] = 123
				scratch[i] = 456
			}
			TransportPositiveNodeEdges(gotM, gotE, scratch, mass, edge, transition, workers)
			for label, pair := range map[string][2][]float64{"mass": {wantM, gotM}, "edge": {wantE, gotE}, "scratch": {wantScratch, scratch}} {
				for i, x := range pair[0] {
					if math.Float64bits(x) != math.Float64bits(pair[1][i]) {
						t.Fatalf("n%d workers%d %s[%d] changed", n, workers, label, i)
					}
				}
			}
		}
	}
	// An invalid incoming edge to an inactive target must reach validation,
	// rather than disappear because a fast path masks inactive columns.
	transition := &SparseTransition{Size: 2, Rows: [][]TransitionEntry{{{Index: 0, Weight: 1}}, {{Index: 1, Weight: 1}}}, Dense: []float64{1, 0, 0, 1}}
	nextMass, nextEdge := make([]float64, 2), make([]float64, 4)
	TransportPositiveNodeEdges(nextMass, nextEdge, make([]float64, 4), []float64{1, 0}, []float64{12, 3, 0, 0}, transition, 2)
	if nextEdge[1] != 3 || nextMass[1] != 0 {
		t.Fatal("positive incoming edge was silently filtered")
	}
}
