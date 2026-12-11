package movingmoment

import (
	"math"
	"reflect"
	"testing"
)

func sourceMeanError(mass []float64, out BinCompression) float64 {
	var total float64
	for _, r := range out.Residuals {
		total += mass[r.Source] * math.Abs(r.First)
	}
	return total
}

func TestSourceMeanRetainsNodeLawAndImprovesCoupling(t *testing.T) {
	mass := []float64{.4, .6}
	incoming := []IncomingAtom{{0, -.3, .2}, {0, 0, .6}, {0, .3, .2}, {1, -.2, .4}, {1, .1, .3}, {1, .3, .3}}
	base, err := CompressBin(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	out, err := CompressBinSourceMean(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	if out.Positions != base.Positions {
		t.Fatalf("destination positions changed: %v != %v", out.Positions, base.Positions)
	}
	for j := range out.Masses {
		if math.Abs(out.Masses[j]-base.Masses[j]) > 4e-16 {
			t.Fatalf("aggregate destination mass changed: %v != %v", out.Masses, base.Masses)
		}
	}
	if sourceMeanError(mass, out) > 5e-16 || sourceMeanError(mass, base) < 1e-4 {
		t.Fatalf("conditional mean control did not improve: new %.17g old %.17g", sourceMeanError(mass, out), sourceMeanError(mass, base))
	}
	for _, residual := range out.NodeMomentResidual {
		if math.Abs(residual) > 5e-16 {
			t.Fatalf("aggregate moment lost: %v", out.NodeMomentResidual)
		}
	}
}

func TestSourceMeanAttainsFixedLawL1Minimum(t *testing.T) {
	mass := []float64{.3, .2, .5}
	incoming := []IncomingAtom{{0, -.3, 1}, {1, 0, 1}, {2, .2, 1}}
	base, err := CompressBin(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	out, err := CompressBinSourceMean(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	a, b := base.Positions[0], base.Positions[1]
	clipCost, clippedLower := 0., 0.
	for _, r := range incoming {
		ideal := (b - r.X) / (b - a)
		clipped := math.Max(0, math.Min(1, ideal))
		clipCost += mass[r.Source] * math.Abs(clipped-ideal)
		clippedLower += mass[r.Source] * clipped
	}
	minimum := (b - a) * (clipCost + math.Abs(base.Masses[0]-clippedLower))
	if math.Abs(sourceMeanError(mass, out)-minimum) > 7e-16 {
		t.Fatalf("L1 minimum not attained: got %.17g want %.17g", sourceMeanError(mass, out), minimum)
	}
	if sourceMeanError(mass, out) > sourceMeanError(mass, base)+7e-16 {
		t.Fatal("optimal coupling worse than baseline")
	}
}

func TestSourceMeanExactTwoPositionIdentity(t *testing.T) {
	mass := []float64{.3, .7}
	incoming := []IncomingAtom{{0, -.25, .2}, {0, .25, .8}, {1, -.25, 1}}
	base, err := CompressBin(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	out, err := CompressBinSourceMean(-.5, .5, mass, incoming)
	if err != nil || !reflect.DeepEqual(out, base) {
		t.Fatalf("two-position identity changed: got %+v want %+v err=%v", out, base, err)
	}
}

func TestSourceMeanReflection(t *testing.T) {
	mass := []float64{.25, .25, .5}
	incoming := []IncomingAtom{{0, -.375, .25}, {0, .125, .75}, {1, -.25, .5}, {1, .25, .5}, {2, .375, 1}}
	reflected := make([]IncomingAtom, len(incoming))
	for i, r := range incoming {
		reflected[i] = IncomingAtom{r.Source, -r.X, r.Prob}
	}
	a, err := CompressBinSourceMean(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	b, err := CompressBinSourceMean(-.5, .5, mass, reflected)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(a.Positions[0]+b.Positions[1]) > 3e-16 || math.Abs(a.Positions[1]+b.Positions[0]) > 3e-16 {
		t.Fatalf("support reflection: %v vs %v", a.Positions, b.Positions)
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
			if math.Abs(pa[i][j]-pb[i][j]) > 8e-16 {
				t.Fatalf("coupling reflection[%d][%d]: %.17g vs %.17g", i, j, pa[i][j], pb[i][j])
			}
		}
	}
}

func TestSourceMeanRetainsPositiveRareSource(t *testing.T) {
	const rare = 1e-200
	mass := []float64{.5, .5, rare}
	incoming := []IncomingAtom{{0, -.25, .3}, {0, .2, .7}, {1, -.2, .6}, {1, .25, .4}, {2, .01, 1}}
	out, err := CompressBinSourceMean(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	row := 0.
	for _, r := range out.Entries {
		if r.Source == 2 {
			if r.Prob <= 0 {
				t.Fatalf("rare source probability not positive: %+v", r)
			}
			row += r.Prob
		}
	}
	if math.Abs(row-1) > 3e-16 {
		t.Fatalf("rare source discarded: row sum %.17g", row)
	}
}

func TestSourceMeanDoesNotMutateInput(t *testing.T) {
	mass := []float64{.3, .7}
	incoming := []IncomingAtom{{0, -.25, .2}, {0, 0, .3}, {0, .25, .5}, {1, .1, 1}}
	massCopy := append([]float64(nil), mass...)
	inputCopy := append([]IncomingAtom(nil), incoming...)
	if _, err := CompressBinSourceMean(-.5, .5, mass, incoming); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(mass, massCopy) || !reflect.DeepEqual(incoming, inputCopy) {
		t.Fatal("mutated input")
	}
}

func TestSourceMeanNarrowSupportsDoNotEraseRareSourceMean(t *testing.T) {
	mass := []float64{1, 1e-320}
	incoming := []IncomingAtom{{0, 0, 1}, {1, -.5, .5}, {1, .5, .5}}
	out, err := CompressBinSourceMean(-.5, .5, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	if out.Positions[0] >= 0 || out.Positions[1] <= 0 || out.Positions[1]-out.Positions[0] > 1e-150 {
		t.Fatalf("fixture did not have narrow common supports: %v", out.Positions)
	}
	var rare [2]float64
	for _, r := range out.Entries {
		if r.Source == 1 {
			rare[r.Slot] = r.Prob
		}
	}
	if math.Abs(rare[0]-.5) > 2e-16 || math.Abs(rare[1]-.5) > 2e-16 {
		t.Fatalf("narrow supports erased balanced rare mean: %v", rare)
	}
	for _, r := range out.Residuals {
		if r.Source == 1 && r.First != 0 {
			t.Fatalf("balanced rare mean residual inaccurate: %.17g", r.First)
		}
	}
}

func TestSourceMeanDoesNotCancelRepresentableRareLeaf(t *testing.T) {
	const small = 1e-200
	mass := []float64{.5, .5, small}
	incoming := []IncomingAtom{{0, 0, 1}, {1, 1, 1}, {2, small, 1}}
	out, err := CompressBinSourceMean(0, 1, mass, incoming)
	if err != nil {
		t.Fatal(err)
	}
	if out.Positions != [2]float64{0, 1} {
		t.Fatalf("fixture lost endpoint supports: %v", out.Positions)
	}
	found := false
	for _, r := range out.Entries {
		if r.Source == 2 && r.Slot == 1 && r.Prob == small {
			found = true
		}
	}
	if !found {
		t.Fatalf("rare ideal leaf cancelled: %+v", out.Entries)
	}
}
