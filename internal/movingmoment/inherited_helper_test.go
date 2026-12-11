package movingmoment

import (
	"math"
	"testing"
)

func TestBoundedTwoNodeMoments(t *testing.T) {
	for _, fixture := range [][2]float64{{0, 1. / 12}, {.23, .001}, {.49, .000001}, {-.5 + 1e-12, 4e-13}, {.5 - 1e-12, 4e-13}, {-.5, 0}, {.5, 0}, {.23, 0}} {
		mean, variance := fixture[0], fixture[1]
		x, w, err := BoundedTwoNodeRule(-.5, .5, .7, mean, variance)
		if err != nil {
			t.Fatal(fixture, err)
		}
		if x[0] < -.5 || x[1] > .5 || w[0] < 0 || w[1] < 0 || math.Abs(w[0]+w[1]-1) > 2e-15 {
			t.Fatal("invalid positive bounded rule", x, w)
		}
		gotMean := w[0]*x[0] + w[1]*x[1]
		gotVariance := w[0]*(x[0]-gotMean)*(x[0]-gotMean) + w[1]*(x[1]-gotMean)*(x[1]-gotMean)
		if math.Abs(gotMean-mean) > 3e-15 || math.Abs(gotVariance-variance) > 3e-15 {
			t.Fatalf("moment mismatch %v: mean%.16g variance%.16g", fixture, gotMean, gotVariance)
		}
		if variance == 0 && (w[0] != 1 || w[1] != 0) {
			t.Fatal("zero variance created duplicate hidden classes")
		}
	}
	x, w, err := BoundedTwoNodeRule(-.5, .5, 0, 0, 0)
	if err != nil || w != [2]float64{} || x != [2]float64{0, 0} {
		t.Fatal("zero mass rule")
	}
	for _, fixture := range [][2]float64{{.51, 0}, {0, .26}, {0, -.01}, {-.5, .01}} {
		if _, _, err := BoundedTwoNodeRule(-.5, .5, 1, fixture[0], fixture[1]); err == nil {
			t.Fatal("accepted unrealizable moments", fixture)
		}
	}
}

func TestCompressionStochasticMoments(t *testing.T) {
	mass := []float64{.2, .3, .5}
	in := []IncomingAtom{{0, -.45, .2}, {0, -.12, .3}, {0, .31, .5}, {1, -.3, .4}, {1, .11, .6}, {2, .02, .25}, {2, .42, .75}}
	out, err := CompressBin(-.5, .5, mass, in)
	if err != nil {
		t.Fatal(err)
	}
	wantMass, wantFirst := 0., 0.
	for _, r := range in {
		wantMass += mass[r.Source] * r.Prob
		wantFirst += mass[r.Source] * r.Prob * r.X
	}
	mean := wantFirst / wantMass
	variance := 0.
	for _, r := range in {
		variance += mass[r.Source] * r.Prob * (r.X - mean) * (r.X - mean) / wantMass
	}
	gotMass := out.Masses[0] + out.Masses[1]
	gotMean := (out.Masses[0]*out.Positions[0] + out.Masses[1]*out.Positions[1]) / gotMass
	gotVariance := (out.Masses[0]*(out.Positions[0]-gotMean)*(out.Positions[0]-gotMean) + out.Masses[1]*(out.Positions[1]-gotMean)*(out.Positions[1]-gotMean)) / gotMass
	if math.Abs(gotMass-wantMass) > 3e-15 || math.Abs(gotMean-mean) > 3e-15 || math.Abs(gotVariance-variance) > 3e-15 {
		t.Fatal("compressed node moments incorrect", out)
	}
	for _, v := range out.NodeMomentResidual {
		if math.Abs(v) > 3e-15 {
			t.Fatal("node residual", out.NodeMomentResidual)
		}
	}
	var globalFirst, globalSecond float64
	for _, r := range out.Residuals {
		if math.Abs(r.Mass) > 3e-15 {
			t.Fatal("conditional probability mass changed")
		}
		globalFirst += mass[r.Source] * r.First
		globalSecond += mass[r.Source] * r.Second
	}
	if math.Abs(globalFirst) > 3e-15 || math.Abs(globalSecond) > 3e-15 {
		t.Fatal("weighted source projection residuals do not cancel", globalFirst, globalSecond)
	}
	for _, r := range out.Entries {
		if r.Prob < 0 || r.Slot < 0 || r.Slot > 1 {
			t.Fatal("negative or invalid transition contribution")
		}
	}
}

func TestCompressionExactTiesAreSourceIndependent(t *testing.T) {
	mass := []float64{.2, .1, .3, .2, .2}
	in := []IncomingAtom{{3, -.4, 1}, {0, 0, 1}, {1, 0, 1}, {2, 0, 1}, {4, .4, 1}}
	for _, records := range [][]IncomingAtom{in, {in[4], in[2], in[0], in[3], in[1]}} {
		out, err := CompressBin(-.5, .5, mass, records)
		if err != nil {
			t.Fatal(err)
		}
		fractions := make([][2]float64, len(mass))
		for _, entry := range out.Entries {
			fractions[entry.Source][entry.Slot] += entry.Prob
		}
		for _, source := range []int{0, 1, 2} {
			if math.Abs(fractions[source][0]-.5) > 3e-15 || math.Abs(fractions[source][1]-.5) > 3e-15 {
				t.Fatal("tie group split by source-ID/input order", source, fractions)
			}
		}
	}
}

func TestCompressionZeroVarianceSingleSlot(t *testing.T) {
	out, err := CompressBin(-.5, .5, []float64{.3, .7}, []IncomingAtom{{0, .23, 1}, {1, .23, .4}, {1, .23, .6}})
	if err != nil {
		t.Fatal(err)
	}
	if out.Weights != [2]float64{1, 0} || out.Positions != [2]float64{.23, .23} {
		t.Fatal("degenerate rule", out)
	}
	for _, entry := range out.Entries {
		if entry.Slot != 0 {
			t.Fatal("created duplicate point class")
		}
	}
}

func TestCompressionReflection(t *testing.T) {
	mass := []float64{.2, .3, .5}
	in := []IncomingAtom{{0, -.45, .2}, {0, -.12, .3}, {0, .31, .5}, {1, -.3, .4}, {1, .11, .6}, {2, .02, .25}, {2, .42, .75}}
	a, err := CompressBin(-.5, .5, mass, in)
	if err != nil {
		t.Fatal(err)
	}
	rMass := []float64{mass[2], mass[1], mass[0]}
	rIn := make([]IncomingAtom, len(in))
	for i, r := range in {
		rIn[len(in)-1-i] = IncomingAtom{2 - r.Source, -r.X, r.Prob}
	}
	b, err := CompressBin(-.5, .5, rMass, rIn)
	if err != nil {
		t.Fatal(err)
	}
	for slot := 0; slot < 2; slot++ {
		if math.Abs(a.Positions[slot]+b.Positions[1-slot]) > 3e-15 || math.Abs(a.Masses[slot]-b.Masses[1-slot]) > 3e-15 {
			t.Fatal("reflection mismatch", a, b)
		}
	}
	var ta, tb [3][2]float64
	for _, r := range a.Entries {
		ta[r.Source][r.Slot] += r.Prob
	}
	for _, r := range b.Entries {
		tb[2-r.Source][1-r.Slot] += r.Prob
	}
	for source := 0; source < 3; source++ {
		for slot := 0; slot < 2; slot++ {
			if math.Abs(ta[source][slot]-tb[source][slot]) > 3e-15 {
				t.Fatal("coupling not reflection equivariant", ta, tb)
			}
		}
	}
}

func TestCompressionWeakForceCarriesSubcellMean(t *testing.T) {
	const alpha = .02
	const force = .002
	h := 2. / 241
	left, right := -h/2, h/2
	x, w, err := BoundedTwoNodeRule(left, right, 1, 0, h*h/12)
	if err != nil {
		t.Fatal(err)
	}
	for step := 1; step <= 50; step++ {
		mean := w[0]*x[0] + w[1]*x[1]
		in := []IncomingAtom{{0, (1-alpha)*(x[0]-mean) + mean + alpha*force, 1}, {1, (1-alpha)*(x[1]-mean) + mean + alpha*force, 1}}
		out, err := CompressBin(left, right, w[:], in)
		if err != nil {
			t.Fatal(step, err)
		}
		x, w = out.Positions, out.Masses
		got := w[0]*x[0] + w[1]*x[1]
		want := float64(step) * alpha * force
		if math.Abs(got-want) > 3e-15 {
			t.Fatalf("step%d subcell mean pinned/drifted: got%.16g want%.16g", step, got, want)
		}
		variance := w[0]*(x[0]-got)*(x[0]-got) + w[1]*(x[1]-got)*(x[1]-got)
		wantVariance := h * h / 12 * math.Pow(1-alpha, float64(2*step))
		if math.Abs(variance-wantVariance) > 3e-17 {
			t.Fatalf("step%d lost second moment: got%.16g want%.16g", step, variance, wantVariance)
		}
	}
	t.Logf("same-cell weak force after50 steps mean %.16g exact .002; variance retained", w[0]*x[0]+w[1]*x[1])
}

// This fixture lives at the actual B241 tail-cell coordinates that exposed
// m*(X-center) underflow. It compares geometry and conditional transitions to
// the same measure at ordinary scale, rather than computing tiny raw moments.
func TestCompressionSubnormalScaledStatistics(t *testing.T) {
	left, right := .15352697095435686, .16182572614107885
	h := right - left
	in := []IncomingAtom{{0, left + .03*h, .125}, {0, left + .21*h, .875}, {1, left + .44*h, .25}, {1, left + .73*h, .75}, {2, left + .93*h, 1}}
	normal, err := CompressBin(left, right, []float64{1, 2, 4}, in)
	if err != nil {
		t.Fatal(err)
	}
	// All three are subnormal; products with within-cell displacements lose
	// enough relative precision to push the previous computed mean out of bin.
	tiny := math.Ldexp(1, -1060)
	subnormal, err := CompressBin(left, right, []float64{tiny, 2 * tiny, 4 * tiny}, in)
	if err != nil {
		t.Fatal(err)
	}
	if subnormal.Mean < left || subnormal.Mean > right || subnormal.Variance <= 0 {
		t.Fatal("subnormal statistics are unrealizable", subnormal)
	}
	if math.Abs(subnormal.Mean-normal.Mean) > 2e-16 || math.Abs(subnormal.Variance-normal.Variance) > 2e-19 {
		t.Fatal("subnormal scaling changed geometry", normal, subnormal)
	}
	for slot := 0; slot < 2; slot++ {
		if math.Abs(subnormal.Positions[slot]-normal.Positions[slot]) > 2e-16 || math.Abs(subnormal.Weights[slot]-normal.Weights[slot]) > 2e-15 {
			t.Fatal("subnormal scaling changed bounded rule", normal, subnormal)
		}
	}
	if len(normal.Entries) != len(subnormal.Entries) {
		t.Fatal("positive bridge transitions were lost")
	}
	for i, entry := range subnormal.Entries {
		want := normal.Entries[i]
		if entry.Source != want.Source || entry.Slot != want.Slot || math.Abs(entry.Prob-want.Prob) > 3e-15 || entry.Prob <= 0 {
			t.Fatal("conditional bridge probability changed with node-mass scale", normal.Entries, subnormal.Entries)
		}
	}
	// Independently compute an ordinary-scale centered mean.
	m, centered := 0., 0.
	for _, r := range in {
		weight := []float64{1, 2, 4}[r.Source] * r.Prob
		m += weight
		centered += weight * (r.X - left)
	}
	if math.Abs(subnormal.Mean-(left+centered/m)) > 2e-16 {
		t.Fatal("wrong scaled mean", subnormal.Mean)
	}
}

func TestCompressionProductUnderflowDoesNotPruneTransitions(t *testing.T) {
	in := []IncomingAtom{{0, -.4, 1e-10}, {0, .1, 2e-10}, {1, .4, 3e-10}}
	tiny := math.SmallestNonzeroFloat64
	out, err := CompressBin(-.5, .5, []float64{tiny, 2 * tiny}, in)
	if err != nil {
		t.Fatal(err)
	}
	if out.WeightedProductUnderflows != len(in) || out.Mass != 0 {
		t.Fatal("absolute underflow was not diagnosed", out)
	}
	if !(out.Mean >= -.5 && out.Mean <= .5 && out.Variance > 0) || len(out.Entries) == 0 {
		t.Fatal("positive conditional input was erased", out)
	}
	var prob [2]float64
	for _, entry := range out.Entries {
		if entry.Prob <= 0 {
			t.Fatal("invalid transition", entry)
		}
		prob[entry.Source] += entry.Prob
	}
	if math.Abs(prob[0]-3e-10) > 1e-25 || math.Abs(prob[1]-3e-10) > 1e-25 {
		t.Fatal("conditional probabilities pruned", prob)
	}
}

func TestCompressionTwoActualPositionsUnchanged(t *testing.T) {
	mass := []float64{.8, .2}
	in := []IncomingAtom{{0, -.17, 1}, {1, .38, .3}, {1, .38, .7}}
	out, err := CompressBin(-.5, .5, mass, in)
	if err != nil {
		t.Fatal(err)
	}
	if out.Positions != [2]float64{-.17, .38} || out.Masses != [2]float64{.8, .2} {
		t.Fatal("two-point representable shape was changed", out)
	}
	if len(out.Entries) != 2 || out.Entries[0] != (CompressionEntry{0, 0, 1}) || out.Entries[1] != (CompressionEntry{1, 1, 1}) {
		t.Fatal("representable edge labels were mixed", out.Entries)
	}
	for _, residual := range out.Residuals {
		if residual.Mass != 0 || residual.First != 0 || residual.Second != 0 {
			t.Fatal("representable source moments were changed", residual)
		}
	}
}
