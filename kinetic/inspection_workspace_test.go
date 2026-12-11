package kinetic

import (
	"math"
	"testing"
)

func TestStateInspectorRefreshesGeometryAndClearsScratch(t *testing.T) {
	axis := []float64{-.5, .5}
	rho := []float64{.25, .75}
	edge := []float64{0, .5, 1.5, 0}
	p := newStateInspector(axis, .8, 2)
	check := func(want InspectionFrame) {
		t.Helper()
		for repeat := 0; repeat < 3; repeat++ {
			got := p.describe(rho, edge)
			for _, values := range [][2]float64{{got.NodeEnergy, want.NodeEnergy}, {got.EdgeEnergy, want.EdgeEnergy}, {got.Variance, want.Variance}, {got.Discordant, want.Discordant}, {got.ReferenceEnergy, want.ReferenceEnergy}} {
				if math.Abs(values[0]-values[1]) > 1e-15 {
					t.Fatalf("inspection got %+v, want %+v", got, want)
				}
			}
		}
	}
	check(InspectionFrame{NodeEnergy: .06, EdgeEnergy: .32, Variance: .1875, Discordant: 1, ReferenceEnergy: .2})
	axis[0], axis[1] = -.1, .1
	check(InspectionFrame{NodeEnergy: .06, EdgeEnergy: .32, Variance: .1875, Discordant: 1, ReferenceEnergy: .2})
	p.updateGeometry(axis)
	check(InspectionFrame{NodeEnergy: .00375, EdgeEnergy: .02, Variance: .0075, ReferenceEnergy: .0125})
	p.updateGeometry([]float64{-1, 0, 1})
	got := p.describe([]float64{0, 1, 0}, []float64{0, 0, 0, 0, 2, 0, 0, 0, 0})
	if got.NodeEnergy != 0 || got.EdgeEnergy != 0 || got.Variance != 0 || got.ReferenceEnergy != 0 {
		t.Fatal("resized inspection retained old state")
	}
	p.updateGeometry([]float64{0, 0})
	check(InspectionFrame{})
}

func BenchmarkStateInspectionWorkspace(b *testing.B) {
	const count = 162
	axis, rho, edge := make([]float64, count), make([]float64, count), make([]float64, count*count)
	for i := range axis {
		axis[i] = -1 + 2*float64(i)/float64(count-1)
		rho[i] = 1 / float64(count)
	}
	for i := range edge {
		edge[i] = 15 / float64(count*count)
	}
	b.Run("standalone", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			DescribeState(axis, rho, edge, .4, 15)
		}
	})
	b.Run("trace_workspace", func(b *testing.B) {
		p := newStateInspector(axis, .4, 15)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			p.describe(rho, edge)
		}
	})
}
