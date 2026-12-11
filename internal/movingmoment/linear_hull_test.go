package movingmoment

import (
	"math"
	"reflect"
	"testing"
)

func TestLinearHullConditionalMeanAndSecondBound(t *testing.T) {
	mass := []float64{.2, .3, .5}
	incoming := []IncomingAtom{{0, -.3, .2}, {0, .1, .8}, {1, -.2, .4}, {1, .25, .6}, {2, -.1, .25}, {2, .2, .75}}
	out, err := CompressBinLinearHull(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	if out.Positions != [2]float64{-.3, .25} {
		t.Fatalf("raw hull lost: %v", out.Positions)
	}
	for _, r := range out.Residuals {
		if math.Abs(r.Mass) > 2e-16 || math.Abs(r.First) > 2e-16 {
			t.Fatalf("conditional M0/M1 source %d: %+v", r.Source, r)
		}
	}
	expectedIncrease := 0.
	for _, r := range incoming {
		expectedIncrease += mass[r.Source] * r.Prob * (r.X - out.Positions[0]) * (out.Positions[1] - r.X)
	}
	if math.Abs(out.NodeMomentResidual[2]-expectedIncrease) > 3e-16 || out.NodeMomentResidual[2] < 0 {
		t.Fatalf("M2 increase: got %.17g want %.17g", out.NodeMomentResidual[2], expectedIncrease)
	}
	bound := out.Mass * math.Pow(out.Positions[1]-out.Positions[0], 2) / 4
	if out.NodeMomentResidual[2] > bound+3e-16 {
		t.Fatalf("M2 increase exceeds hull bound: %.17g > %.17g", out.NodeMomentResidual[2], bound)
	}
}

func TestLinearHullExactTwoPointIdentity(t *testing.T) {
	mass := []float64{.4, .6}
	incoming := []IncomingAtom{{0, -.2, .3}, {1, .3, .2}, {0, .3, .7}, {1, -.2, .8}}
	got, err := CompressBinLinearHull(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	want, err := CompressBinHull(-.5, .5, mass, incoming)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("already representable rule changed: got %+v want %+v err=%v", got, want, err)
	}
}

func TestLinearHullReflection(t *testing.T) {
	mass := []float64{.125, .375, .5}
	incoming := []IncomingAtom{{0, -.375, .25}, {0, .125, .75}, {1, -.25, .5}, {1, .25, .5}, {2, .375, 1}}
	reflected := make([]IncomingAtom, len(incoming))
	for i, r := range incoming {
		reflected[i] = IncomingAtom{r.Source, -r.X, r.Prob}
	}
	a, err := CompressBinLinearHull(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	b, err := CompressBinLinearHull(-.5, .5, mass, reflected)
	if err != nil {
		t.Fatal(err)
	}
	if a.Positions[0] != -b.Positions[1] || a.Positions[1] != -b.Positions[0] {
		t.Fatalf("reflected supports: %v vs %v", a.Positions, b.Positions)
	}
	var pa, pb [3][2]float64
	for _, r := range a.Entries {
		pa[r.Source][r.Slot] = r.Prob
	}
	for _, r := range b.Entries {
		pb[r.Source][1-r.Slot] = r.Prob
	}
	for i := range pa {
		for j := range pa[i] {
			if math.Abs(pa[i][j]-pb[i][j]) > 3e-16 {
				t.Fatalf("reflected source map[%d][%d]: %.17g vs %.17g", i, j, pa[i][j], pb[i][j])
			}
		}
	}
}

func TestLinearHullThreeDiracSourceObstruction(t *testing.T) {
	// Any positive common two-point map preserving all three source means
	// must give the middle Dirac a positive variance; the total M2 cannot also
	// be preserved. This explicitly tests the intended independent control.
	mass := []float64{.25, .5, .25}
	incoming := []IncomingAtom{{0, -.25, 1}, {1, 0, 1}, {2, .25, 1}}
	out, err := CompressBinLinearHull(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range out.Residuals {
		if r.Mass != 0 || r.First != 0 {
			t.Fatalf("source mean not retained: %+v", r)
		}
	}
	if out.NodeMomentResidual[2] != .03125 {
		t.Fatalf("Dirac obstruction hidden: M2 increase %.17g", out.NodeMomentResidual[2])
	}
}

func TestLinearHullRetainsRarePositiveSource(t *testing.T) {
	const rare = 1e-200
	mass := []float64{.5, .5, rare}
	incoming := []IncomingAtom{{0, -.25, 1}, {1, 0, 1}, {2, .25, 1}}
	out, err := CompressBinLinearHull(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	if out.Positions[1] != .25 {
		t.Fatalf("rare endpoint discarded: %v", out.Positions)
	}
	found := false
	for _, r := range out.Entries {
		if r.Source == 2 && r.Slot == 1 && r.Prob == 1 {
			found = true
		}
	}
	if !found || out.Masses[1] < rare {
		t.Fatalf("rare conditional probability discarded: %+v", out)
	}
}

func TestLinearHullRejectsInvalidIncoming(t *testing.T) {
	for _, in := range [][]IncomingAtom{{{-1, 0, 1}}, {{0, math.NaN(), 1}}, {{0, 0, -1}}, {{0, .75, 1}}} {
		if _, err := CompressBinLinearHull(-.5, .5, []float64{1}, in); err == nil {
			t.Fatalf("accepted invalid input: %+v", in)
		}
	}
}

func TestLinearHullDoesNotCancelRepresentableRareLeaf(t *testing.T) {
	const small = 1e-200
	mass := []float64{.25, .5, .25}
	incoming := []IncomingAtom{{0, 0, 1}, {1, small, 1}, {2, 1, 1}}
	out, err := CompressBinLinearHull(0, 1, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, r := range out.Entries {
		if r.Source == 1 && r.Slot == 1 && r.Prob == small {
			found = true
		}
	}
	if !found {
		t.Fatalf("rare barycentric leaf cancelled: %+v", out.Entries)
	}
}
