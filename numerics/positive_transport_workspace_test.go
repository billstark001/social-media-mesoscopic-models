package numerics

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func TestPositiveTransportWorkspaceRepeatedDirtyBuffersAndSizeChanges(t *testing.T) {
	random := rand.New(rand.NewPCG(666, 999))
	for _, workers := range []int{1, 2, 4, 100} {
		var workspace PositiveTransportWorkspace
		sizes := []int{0, 1, 2, 7, 8, 9, 31, 64, 7, 0, 64, 1, 9, 2, 31, 0}
		for iteration := 0; iteration < 13*len(sizes); iteration++ {
			n := sizes[iteration/13]
			mass, edge, rows := make([]float64, n), make([]float64, n*n), make([][]TransitionEntry, n)
			for i := range mass {
				if random.IntN(4) == 0 {
					mass[i] = random.Float64()
				}
				for j := range mass {
					if random.IntN(7) == 0 {
						edge[i*n+j] = math.Ldexp(random.Float64()-.25, -random.IntN(1074))
					}
				}
				for k := 0; k < 3; k++ {
					rows[i] = append(rows[i], TransitionEntry{Index: random.IntN(n), Weight: random.Float64()})
				}
			}
			if n > 0 && iteration%3 == 0 {
				mass[0] = math.SmallestNonzeroFloat64
			}
			if n > 1 && iteration%11 == 0 {
				mass[0], edge[0], edge[1] = 1, math.NaN(), math.Inf(1)
				rows[0][0].Weight = 0
			}
			if iteration%13 == 12 {
				clear(mass) // Every previously written scratch row must disappear.
			}
			transition := &SparseTransition{Size: n, Rows: rows}
			wantM, wantE, wantScratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
			frozenPositiveTransport(wantM, wantE, wantScratch, mass, edge, transition)
			gotM, gotE := make([]float64, n), make([]float64, n*n)
			for i := range gotM {
				gotM[i] = math.NaN()
			}
			for i := range gotE {
				gotE[i] = math.NaN()
			}
			workspace.Transport(gotM, gotE, mass, edge, transition, workers)
			for field, pair := range map[string][2][]float64{"mass": {wantM, gotM}, "edge": {wantE, gotE}, "scratch": {wantScratch, workspace.scratch}} {
				for i, value := range pair[0] {
					if math.Float64bits(value) != math.Float64bits(pair[1][i]) {
						t.Fatalf("workers%d iteration%d n%d %s%d changed", workers, iteration, n, field, i)
					}
				}
			}
		}
	}
}

func TestPositiveTransportWorkspaceRetainsUnderflowAndInvalidIncoming(t *testing.T) {
	transition := &SparseTransition{Size: 2, Rows: [][]TransitionEntry{{{Index: 1, Weight: .5}}, {{Index: 1, Weight: 1}}}}
	var workspace PositiveTransportWorkspace
	mass, edge := make([]float64, 2), make([]float64, 4)
	workspace.Transport(mass, edge, []float64{math.SmallestNonzeroFloat64, 0}, []float64{0, 1, 0, 0}, transition, 2)
	if mass[1] != 0 || edge[3] != .5 || workspace.scratch[3] != .5 {
		t.Fatalf("underflow destination was filtered: mass=%v edge=%v scratch=%v", mass, edge, workspace.scratch)
	}
	transition.Rows = [][]TransitionEntry{{{Index: 0, Weight: 1}}, {{Index: 1, Weight: 1}}}
	workspace.Transport(mass, edge, []float64{1, 0}, []float64{12, 3, 0, 0}, transition, 4)
	if mass[1] != 0 || edge[1] != 3 || workspace.scratch[3] != 0 {
		t.Fatalf("incoming control or stale row changed: mass=%v edge=%v scratch=%v", mass, edge, workspace.scratch)
	}
}

func BenchmarkPositiveTransportWorkspace(b *testing.B) {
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
		for _, variant := range []string{"round1", "mask", "owned"} {
			b.Run(fmt.Sprintf("active%d/%s", active, variant), func(b *testing.B) {
				nextM, nextE, scratch := make([]float64, n), make([]float64, n*n), make([]float64, n*n)
				var workspace PositiveTransportWorkspace
				workspace.Transport(nextM, nextE, mass, edge, transition, 1)
				b.ReportAllocs()
				b.ResetTimer()
				for iteration := 0; iteration < b.N; iteration++ {
					switch variant {
					case "round1":
						roundOnePositiveTransport(nextM, nextE, scratch, mass, edge, transition, 1)
					case "mask":
						TransportPositiveNodeEdges(nextM, nextE, scratch, mass, edge, transition, 1)
					case "owned":
						workspace.Transport(nextM, nextE, mass, edge, transition, 1)
					}
				}
			})
		}
	}
}
