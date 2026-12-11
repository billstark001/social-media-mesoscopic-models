package kinetic

import (
	"fmt"
	"math"
	"runtime"
	"smp-meso/numerics"
	"testing"
)

func independentParallelBits(t *testing.T, name string, want, got []float64) int {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s length mismatch", name)
	}
	for i, x := range want {
		if math.Float64bits(x) != math.Float64bits(got[i]) {
			t.Fatalf("%s[%d] serial99=%016x parallel=%016x", name, i, math.Float64bits(x), math.Float64bits(got[i]))
		}
	}
	return len(want)
}

func independentParallelState(n, variant int) (*state, fields) {
	axis := make([]float64, n)
	for i := range axis {
		axis[i] = -1 + 2*float64(i)/float64(n-1)
	}
	axis[n/2] = math.Copysign(0, -1)
	grid := &gridGeometry{Axis: axis, Concordance: make([]float64, n*n), Displacement: make([]float64, n*n), DisplacementSecond: make([]float64, n*n)}
	s := &state{request: RunRequest{OpinionBins: n, OutDegree: 15, RecommendationCount: 10, Dt: .02, Dynamics: DynamicsConfig{Influence: 1}}, grid: grid}
	probs := []float64{0, 1, .37, .8, 1e-15, math.Nextafter(1e-15, math.Inf(1)), math.SmallestNonzeroFloat64, 1e-310, .61, math.Nextafter(1, 0)}
	channel := func(offset int) exposureChannel {
		ch := exposureChannel{Kernel: make([]float64, n*n), ConcordantMass: make([]float64, n), MeanDisplacement: make([]float64, n), SecondDisplacement: make([]float64, n)}
		for i := 0; i < n; i++ {
			k := (i + offset) % len(probs)
			if variant == 0 {
				k = (i + offset) % 2
			}
			ch.ConcordantMass[i] = probs[k]
			mean := []float64{0, .003, -.071, .2, -.33}[(i+offset)%5]
			ch.MeanDisplacement[i] = mean
			ch.SecondDisplacement[i] = mean*mean + []float64{0, 1e-18, .013, .2}[(i+offset)%4]
			for j := 0; j < n; j++ {
				value := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, 1e-310, .01, .123456789, .7}[(i+2*j+offset)%7]
				if variant == 2 && j != 0 && j != n/2 && j != n-1 {
					value = 0
				}
				ch.Kernel[i*n+j] = value
			}
		}
		return ch
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			k := i*n + j
			c := []float64{0, .2, .7, 1}[(i+j)%4]
			mean := (axis[j] - axis[i]) * .4
			grid.Concordance[k] = c
			grid.Displacement[k] = c * mean
			grid.DisplacementSecond[k] = c * (mean*mean + .013)
		}
	}
	return s, fields{Neighbors: channel(0), Recommendations: channel(2)}
}

func TestParallelTransitionsMatchHead(t *testing.T) {
	old := runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(old)
	q33, err := numerics.NewNormalQuadrature("gauss_hermite", 33)
	if err != nil {
		t.Fatal(err)
	}
	rules := []numerics.NormalQuadrature{q33, {Nodes: []float64{91}, Weights: []float64{.123}}, {Nodes: []float64{-1, 0, 1}, Weights: []float64{math.SmallestNonzeroFloat64, 1e-310, .31}}}
	for _, threads := range []int{1, 2, 4} {
		runtime.GOMAXPROCS(threads)
		for _, n := range []int{7, 81, 161} {
			for variant := 0; variant < 3; variant++ {
				s, f := independentParallelState(n, variant)
				for qi, q := range rules {
					label := fmt.Sprintf("P%d_B%d_v%d_Q%d", threads, n, variant, qi)
					independentParallelBits(t, label+" HK", headHKTransition(s, f, q), hkReferenceTransition(s, f, q))
					independentParallelBits(t, label+" DD", headDDTransition(s, f, q), deffuantReferenceTransition(s, f, q))
				}
			}
		}
	}
}
