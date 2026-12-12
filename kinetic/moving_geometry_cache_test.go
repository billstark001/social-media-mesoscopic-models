package kinetic

import (
	"math"
	"smp-meso/internal/movingmoment"
	"testing"
)

func TestMovingGeometryCacheRetainsDirtyUpdatesAndOwnsAxis(t *testing.T) {
	solver := &movingmoment.Solver{X: []float64{-.5, 0, .5}}
	runtime := &movingRuntime{solver: solver}
	runtime.updateGeometry()
	if !runtime.measureGeometryDirty || len(runtime.axis) != len(solver.X) {
		t.Fatal("initial geometry was not marked for observation")
	}
	runtime.measureGeometryDirty = false
	runtime.updateGeometry()
	if runtime.measureGeometryDirty {
		t.Fatal("unchanged geometry invalidated observations")
	}
	solver.X[0] = -.25
	if runtime.axis[0] != -.5 {
		t.Fatal("retained axis aliases the externally mutable solver state")
	}
	runtime.updateGeometry()
	if !runtime.measureGeometryDirty || runtime.axis[0] != -.25 {
		t.Fatal("changed geometry was not retained and invalidated")
	}
	runtime.updateGeometry()
	if !runtime.measureGeometryDirty {
		t.Fatal("unchanged geometry cleared a pending observation update")
	}
	runtime.measureGeometryDirty = false
	solver.X = append(solver.X, .75)
	runtime.updateGeometry()
	if !runtime.measureGeometryDirty || len(runtime.axis) != 4 {
		t.Fatal("axis length change was not retained and invalidated")
	}
}

func TestMovingGeometryCacheDistinguishesSignedZero(t *testing.T) {
	solver := &movingmoment.Solver{X: []float64{0}}
	runtime := &movingRuntime{solver: solver}
	runtime.updateGeometry()
	runtime.measureGeometryDirty = false
	solver.X[0] = math.Copysign(0, -1)
	runtime.updateGeometry()
	if !runtime.measureGeometryDirty || !math.Signbit(runtime.axis[0]) {
		t.Fatal("negative zero axis change was hidden")
	}
	runtime.measureGeometryDirty = false
	solver.X[0] = 0
	runtime.updateGeometry()
	if !runtime.measureGeometryDirty || math.Signbit(runtime.axis[0]) {
		t.Fatal("positive zero axis change was hidden")
	}
}
