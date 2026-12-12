package numerics

import (
	"fmt"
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

func TestPositiveTransportSparseReachabilityAndUnderflow(t *testing.T) {
	for _, n := range []int{1, 2, 7, 8, 9, 31, 64} {
		mass, edge := make([]float64, n), make([]float64, n*n)
		rows := make([][]TransitionEntry, n)
		for i := range mass {
			if i%5 == 0 {
				mass[i] = .75
			}
			if i%7 == 0 {
				mass[i] = math.SmallestNonzeroFloat64
			}
			rows[i] = []TransitionEntry{{Index: (3 * i) % n, Weight: .5}, {Index: (i + n - 1) % n, Weight: .5}}
			for j := 0; j < n; j++ {
				if (i*7+j*3)%9 == 0 {
					edge[i*n+j] = float64((i+j)%7-3) * .125
				}
			}
		}
		transition := &SparseTransition{Size: n, Rows: rows}
		wantM, wantE, wantScratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
		frozenPositiveTransport(wantM, wantE, wantScratch, mass, edge, transition)
		for _, workers := range []int{1, 2, 4, 100} {
			gotM, gotE, scratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
			for i := range gotM {
				gotM[i] = math.NaN()
			}
			for i := range scratch {
				gotE[i], scratch[i] = math.NaN(), math.Copysign(0, -1)
			}
			TransportPositiveNodeEdges(gotM, gotE, scratch, mass, edge, transition, workers)
			for field, pair := range map[string][2][]float64{"mass": {wantM, gotM}, "edge": {wantE, gotE}, "scratch": {wantScratch, scratch}} {
				for i, before := range pair[0] {
					if math.Float64bits(before) != math.Float64bits(pair[1][i]) {
						t.Fatalf("n%d workers%d %s[%d] changed", n, workers, field, i)
					}
				}
			}
		}
	}
	// This destination has zero represented node mass, but an incoming edge
	// survives. Reachability must not use a nonzero-node-mass destination mask.
	transition := &SparseTransition{Size: 2, Rows: [][]TransitionEntry{{{Index: 1, Weight: .5}}, {{Index: 1, Weight: 1}}}}
	mass, edge, scratch := make([]float64, 2), make([]float64, 4), make([]float64, 4)
	TransportPositiveNodeEdges(mass, edge, scratch, []float64{math.SmallestNonzeroFloat64, 0}, []float64{0, 1, 0, 0}, transition, 2)
	if mass[1] != 0 || edge[3] != .5 || scratch[3] != .5 {
		t.Fatalf("underflow destination was filtered: mass=%v edge=%v scratch=%v", mass, edge, scratch)
	}
}

// Accepted round-one implementation, including its disjoint-range workers.
// Benchmarks use this rather than the serial oracle above, so closure and
// worker costs are shared by both sides of a performance comparison.
func roundOnePositiveTransport(nextMass, nextEdge, scratch, mass, edge []float64, transition *SparseTransition, workers int) {
	n := transition.Size
	clear(nextMass)
	clear(nextEdge)
	clear(scratch)
	for source, value := range mass {
		if value == 0 {
			continue
		}
		for _, entry := range transition.Rows[source] {
			nextMass[entry.Index] += value * entry.Weight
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

func BenchmarkPositiveTransportSparse(b *testing.B) {
	const n = 482
	for _, active := range []int{2, 16, 120, 482} {
		mass, edge, rows := make([]float64, n), make([]float64, n*n), make([][]TransitionEntry, n)
		for i := 0; i < active; i++ {
			mass[i*n/active] = 1 / float64(active)
		}
		for i, m := range mass {
			rows[i] = []TransitionEntry{{Index: i, Weight: .5}, {Index: (i + 1) % n, Weight: .3}, {Index: (i + 2) % n, Weight: .2}}
			for j, target := range mass {
				edge[i*n+j] = 15 * m * target
			}
		}
		transition := &SparseTransition{Size: n, Rows: rows}
		for _, frozen := range []bool{true, false} {
			b.Run(fmt.Sprintf("active%d/frozen%v", active, frozen), func(b *testing.B) {
				nextM, nextE, scratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
				b.ReportAllocs()
				b.ResetTimer()
				for iteration := 0; iteration < b.N; iteration++ {
					if frozen {
						roundOnePositiveTransport(nextM, nextE, scratch, mass, edge, transition, 1)
					} else {
						TransportPositiveNodeEdges(nextM, nextE, scratch, mass, edge, transition, 1)
					}
				}
			})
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
