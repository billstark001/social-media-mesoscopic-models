package movingmoment

// Implementation-independent acceptance fixtures. Actual point positions and
// weights are observed directly, rather than trusting a reported global mean.
import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func independentWritePoints(t *testing.T, s *Solver, name string) {
	t.Helper()
	dir := os.Getenv("MOMENT_VALIDATION_DIR")
	if dir == "" {
		return
	}
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	x, mass := []float64{}, []float64{}
	for i, m := range s.Mass {
		if m > 0 {
			x, mass = append(x, s.X[i]), append(mass, m)
		}
	}
	payload, err := json.MarshalIndent(struct {
		Bins       int       `json:"bins"`
		NormalQ    int       `json:"normal_q"`
		NormalRule string    `json:"normal_rule"`
		X          []float64 `json:"x"`
		Mass       []float64 `json:"mass"`
	}{s.Config.Bins, s.Config.NormalQ, s.Config.NormalRule, x, mass}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name+".json"), append(payload, '\n'), 0644); err != nil {
		t.Fatal(err)
	}
}

func independentMomentSolver(t *testing.T, bins int, x, w, edge []float64, q int) *Solver {
	t.Helper()
	s, err := newFixtureSolver(Config{Bins: bins, NormalQ: q, NormalRule: "gauss_hermite", Alpha: .02, Degree: 15, Recommendations: 10,
		InitialPositions: x, InitialMasses: w, InitialEdges: edge})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func independentPointMoments(x, w []float64) (mass, mean, variance float64) {
	for i, p := range w {
		mass += p
		mean += p * x[i]
	}
	mean /= mass
	for i, p := range w {
		variance += p * (x[i] - mean) * (x[i] - mean)
	}
	variance /= mass
	return
}

func independentMomentCheck(t *testing.T, s *Solver) {
	t.Helper()
	n := len(s.X)
	degree := float64(s.Config.Degree)
	if len(s.Mass) != n || len(s.Edge) != n*n {
		t.Fatal("actual point-state dimensions")
	}
	mass := 0.
	maxNormalized := 0.
	for i, w := range s.Mass {
		if math.IsNaN(w) || math.IsInf(w, 0) || w < 0 || math.IsNaN(s.X[i]) || math.IsInf(s.X[i], 0) || s.X[i] < -1-1e-12 || s.X[i] > 1+1e-12 {
			t.Fatalf("invalid point%d x=%g mass=%g", i, s.X[i], w)
		}
		mass += w
		row := 0.
		for j := 0; j < n; j++ {
			p := s.Edge[i*n+j]
			if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
				t.Fatal("negative/NaN edge")
			}
			row += p
		}
		denom := math.Max(row, degree*w)
		// Below the binary64 normal range a relative-only requirement is
		// impossible: each of n edge products may round by a subnormal ulp.
		// This explicit ulp floor is not a mass cutoff or a pruning license.
		bound := 1e-11*denom + 8*float64(n)*math.SmallestNonzeroFloat64
		maxNormalized = math.Max(maxNormalized, math.Abs(row-degree*w)/bound)
	}
	if math.Abs(mass-1) > 1e-10 || maxNormalized > 1 {
		t.Fatalf("mass/source-marginal tolerance multiple %g/%g", mass-1, maxNormalized)
	}
}

func independentConditionalPoints(s *Solver, lower, upper float64) (mass, mean, variance float64) {
	for i, w := range s.Mass {
		if s.X[i] >= lower && s.X[i] < upper {
			mass += w
			mean += w * s.X[i]
		}
	}
	if mass == 0 {
		return
	}
	mean /= mass
	for i, w := range s.Mass {
		if s.X[i] >= lower && s.X[i] < upper {
			variance += w * (s.X[i] - mean) * (s.X[i] - mean)
		}
	}
	variance /= mass
	return
}

func independentEdgeRectangle(s *Solver, l1, r1, l2, r2 float64) float64 {
	n := len(s.X)
	mass := 0.
	for i, x := range s.X {
		if x < l1 || x >= r1 {
			continue
		}
		for j, y := range s.X {
			if y >= l2 && y < r2 {
				mass += s.Edge[i*n+j]
			}
		}
	}
	return mass
}

func TestMomentCanonicalNoop(t *testing.T) {
	const bins = 81
	h := 2. / bins
	mean := .2 * h
	x := []float64{.13 * h, .23 * h}
	w := []float64{.3, .7}
	p := []float64{.18, .12, .07, .63}
	edge := make([]float64, 4)
	for i, v := range p {
		edge[i] = 15 * v
	}
	s := independentMomentSolver(t, bins, x, w, edge, 33)
	for step := 0; step < 5; step++ {
		if err := s.StepAffine(1, 0, 0); err != nil {
			t.Fatal(err)
		}
	}
	independentMomentCheck(t, s)
	for i, bounds := range [][2]float64{{-1, mean}, {mean, 1}} {
		mass, m, v := independentConditionalPoints(s, bounds[0], bounds[1])
		if math.Abs(mass-w[i]) > 1e-11 || math.Abs(m-x[i]) > 1e-11 || v > 1e-20 {
			t.Fatalf("no-op changed representable component%d mass=%g mean=%g variance=%g", i, mass, m, v)
		}
		for j, target := range [][2]float64{{-1, mean}, {mean, 1}} {
			got := independentEdgeRectangle(s, bounds[0], bounds[1], target[0], target[1])
			if math.Abs(got-edge[2*i+j]) > 1e-10 {
				t.Fatalf("no-op changed directed edge block%d,%d", i, j)
			}
		}
	}
}

func TestMomentNoncanonicalTwoAtomShape(t *testing.T) {
	const bins = 81
	h := 2. / bins
	x, w := []float64{-.17 * h, .38 * h}, []float64{.8, .2}
	p := []float64{.45, .35, .07, .13}
	edge := make([]float64, 4)
	for i, v := range p {
		edge[i] = 15 * v
	}
	s := independentMomentSolver(t, bins, x, w, edge, 33)
	check := func(wantX []float64, phase string) {
		mid := (wantX[0] + wantX[1]) / 2
		bounds := [][2]float64{{-1, mid}, {mid, 1}}
		for i, interval := range bounds {
			mass, mean, variance := independentConditionalPoints(s, interval[0], interval[1])
			if math.Abs(mass-w[i]) > 1e-11 || math.Abs(mean-wantX[i]) > 1e-11 || variance > 1e-20 {
				t.Fatalf("%s changed a representable noncanonical atom%d: mass=%g mean=%g want=%g variance=%g", phase, i, mass, mean, wantX[i], variance)
			}
			for j, target := range bounds {
				if math.Abs(independentEdgeRectangle(s, interval[0], interval[1], target[0], target[1])-edge[2*i+j]) > 1e-10 {
					t.Fatalf("%s changed noncanonical directed edge block%d,%d", phase, i, j)
				}
			}
		}
		independentMomentCheck(t, s)
	}
	for n := 0; n < 20; n++ {
		if err := s.StepAffine(1, 0, 0); err != nil {
			t.Fatal(err)
		}
	}
	check(x, "identity")
	const lambda, shift, steps = .98, .00004, 100
	for n := 0; n < steps; n++ {
		if err := s.StepAffine(lambda, shift, 0); err != nil {
			t.Fatal(err)
		}
	}
	want := make([]float64, 2)
	for i, xi := range x {
		want[i] = math.Pow(lambda, steps)*xi + shift*(1-math.Pow(lambda, steps))/(1-lambda)
	}
	check(want, "affine contraction")
}

func TestMomentWeakForceMigration(t *testing.T) {
	const bins, steps = 81, 1000
	const alpha, force = .02, .002
	u := alpha * force
	s := independentMomentSolver(t, bins, []float64{0}, []float64{1}, []float64{15}, 33)
	maxMeanError, maxVariance := 0., 0.
	for n := 1; n <= steps; n++ {
		if err := s.StepAffine(1, u, 0); err != nil {
			t.Fatal(err)
		}
		_, mean, variance := independentPointMoments(s.X, s.Mass)
		maxMeanError = math.Max(maxMeanError, math.Abs(mean-float64(n)*u))
		maxVariance = math.Max(maxVariance, variance)
		if n%100 == 0 {
			independentMomentCheck(t, s)
		}
	}
	_, mean, variance := independentPointMoments(s.X, s.Mass)
	t.Logf("weak force B=%d steps=%d actual mean=%.17g true=.04 maxMeanError=%g maxVariance=%g", bins, steps, mean, maxMeanError, maxVariance)
	if maxMeanError > 1e-10 || variance > 1e-10*math.Pow(2./bins, 2) {
		t.Fatal("weak force is pinned, delayed or broadened")
	}
}

func TestMomentFixedSubcellAttractor(t *testing.T) {
	const bins, steps = 81, 1000
	h := 2. / bins
	a := .2 * h
	lambda := .98
	s := independentMomentSolver(t, bins, []float64{0}, []float64{1}, []float64{15}, 33)
	for n := 1; n <= steps; n++ {
		if err := s.StepAffine(lambda, (1-lambda)*a, 0); err != nil {
			t.Fatal(err)
		}
	}
	independentMomentCheck(t, s)
	_, mean, variance := independentPointMoments(s.X, s.Mass)
	want := a * (1 - math.Pow(lambda, steps))
	t.Logf("fixed subcell attractor actual mean/h=%g exact=%g centered variance/h²=%g", mean/h, want/h, variance/(h*h))
	if math.Abs(mean-want) > 1e-10 || variance > 1e-10*h*h {
		t.Fatal("stored moment did not preserve represented subcell attractor")
	}
}

func TestMomentOppositeWeakForces(t *testing.T) {
	const steps = 1000
	u := .02 * .002
	s := independentMomentSolver(t, 81, []float64{-.3, .3}, []float64{.5, .5}, []float64{4.5, 3, 1.5, 6}, 33)
	for n := 0; n < steps; n++ {
		scale := (.3 + float64(n+1)*u) / (.3 + float64(n)*u)
		if err := s.StepAffine(scale, 0, 0); err != nil {
			t.Fatal(err)
		}
	}
	independentMomentCheck(t, s)
	for side, bounds := range [][2]float64{{-1, 0}, {0, 1}} {
		mass, mean, variance := independentConditionalPoints(s, bounds[0], bounds[1])
		want := []float64{-.34, .34}[side]
		if math.Abs(mass-.5) > 1e-10 || math.Abs(mean-want) > 1e-10 || variance > 1e-12 {
			t.Fatalf("conditional drift%d mass%g mean%g want%g var%g", side, mass, mean, want, variance)
		}
	}
	for i, source := range [][2]float64{{-1, 0}, {0, 1}} {
		for j, target := range [][2]float64{{-1, 0}, {0, 1}} {
			want := []float64{4.5, 3, 1.5, 6}[2*i+j]
			if math.Abs(independentEdgeRectangle(s, source[0], source[1], target[0], target[1])-want) > 1e-9 {
				t.Fatal("conditional directed-edge probability changed on exact affine support")
			}
		}
	}
}

func TestMomentSmallNoiseMoments(t *testing.T) {
	const steps = 1000
	const sigma = .00077884
	u := .02 * .002
	s := independentMomentSolver(t, 81, []float64{0}, []float64{1}, []float64{15}, 33)
	for n := 0; n < steps; n++ {
		if err := s.StepAffine(1, u, sigma); err != nil {
			t.Fatal(err)
		}
	}
	independentMomentCheck(t, s)
	_, mean, variance := independentPointMoments(s.X, s.Mass)
	want := steps * sigma * sigma
	t.Logf("small noise mean=%g variance=%g trueVariance=%g relativeVarianceError=%g", mean, variance, want, (variance-want)/want)
	if math.Abs(mean-.04) > 1e-10 || math.Abs(variance-want)/want > .01 {
		t.Fatal("small physical noise is lost or inflated despite the mean")
	}
	independentWritePoints(t, s, "gaussian-weakforce-B81")
}

func TestMomentGaussianShapeGrid(t *testing.T) {
	if os.Getenv("MOMENT_SHAPE_GRID") != "1" {
		t.Skip("enable full independent B241/B481 Gaussian shape diagnostic explicitly")
	}
	for _, bins := range []int{241, 481} {
		s := independentMomentSolver(t, bins, []float64{0}, []float64{1}, []float64{15}, 33)
		for n := 0; n < 1000; n++ {
			if err := s.StepAffine(1, .00004, .00077884); err != nil {
				t.Fatalf("Gaussian shape B%d step%d: %v", bins, n+1, err)
			}
		}
		independentMomentCheck(t, s)
		_, mean, variance := independentPointMoments(s.X, s.Mass)
		want := 1000 * .00077884 * .00077884
		t.Logf("Gaussian shape B%d actual mean=%g variance=%g trueVariance=%g", bins, mean, variance, want)
		if math.Abs(mean-.04) > 1e-10 || math.Abs(variance-want)/want > .01 {
			t.Fatal("grid refinement lost required Gaussian first two moments")
		}
		independentWritePoints(t, s, "gaussian-weakforce-B"+fmt.Sprint(bins))
	}
}

func TestMomentTinyBridgeRetention(t *testing.T) {
	const beta = 1e-12
	x := []float64{-.3, .003, .3}
	w := []float64{(1 - beta) / 2, beta, (1 - beta) / 2}
	edge := make([]float64, 9)
	for i, a := range w {
		for j, b := range w {
			edge[3*i+j] = 15 * a * b
		}
	}
	s := independentMomentSolver(t, 81, x, w, edge, 33)
	u := .02 * .002
	mergedColumns := 0
	for n := 0; n < 1000; n++ {
		if err := s.StepAffine(1, u, 0); err != nil {
			t.Fatal(err)
		}
		mergedColumns += s.LastLedger.ZeroNodeMassColumnsMerged
	}
	independentMomentCheck(t, s)
	left, right := .043-.001, .043+.001
	mass, mean, variance := independentConditionalPoints(s, left, right)
	bridgeEdge := independentEdgeRectangle(s, left, right, left, right)
	t.Logf("retained bridge mass=%g mean=%g variance=%g diagonal edge=%g expectedEdge=%g", mass, mean, variance, bridgeEdge, 15*beta*beta)
	if math.Abs(mass-beta)/beta > 1e-8 || math.Abs(mean-.043) > 1e-10 || math.Abs(bridgeEdge/(15*beta*beta)-1) > 1e-8 {
		t.Fatal("finite bridge was pruned or its conditional moment lost")
	}
	if mergedColumns != 0 {
		t.Fatal("ordinary finite bridge incorrectly triggered machine-zero remap")
	}
}

func TestMomentReflectionAndAsymmetricControl(t *testing.T) {
	s := independentMomentSolver(t, 17, nil, nil, nil, 33)
	for n := 0; n < 30; n++ {
		if err := s.StepAffine(.98, 0, .00077884); err != nil {
			t.Fatal(err)
		}
	}
	independentMomentCheck(t, s)
	bins := s.Config.Bins
	h := 2 / float64(bins)
	mass, first, second := make([]float64, bins), make([]float64, bins), make([]float64, bins)
	for i, w := range s.Mass {
		if w == 0 {
			continue
		}
		b := min(bins-1, max(0, int(math.Floor((s.X[i]+1)/h))))
		mass[b] += w
		first[b] += w * s.X[i]
		second[b] += w * s.X[i] * s.X[i]
	}
	d0, d1, d2 := 0., 0., 0.
	for i := range mass {
		j := bins - 1 - i
		d0 += math.Abs(mass[i] - mass[j])
		d1 += math.Abs(first[i] + first[j])
		d2 += math.Abs(second[i] - second[j])
	}
	t.Logf("reflection cell mass/first/second defects %g %g %g", d0, d1, d2)
	if d0 > 1e-10 || d1 > 1e-10 || d2 > 1e-10 {
		t.Fatal("reflection-invariant affine transport broke moment parity")
	}
	e0, e1, e2 := make([]float64, bins*bins), make([]float64, bins*bins), make([]float64, bins*bins)
	for i, x := range s.X {
		bi := min(bins-1, max(0, int(math.Floor((x+1)/h))))
		for j, y := range s.X {
			bj := min(bins-1, max(0, int(math.Floor((y+1)/h))))
			v, cell := s.Edge[i*len(s.X)+j], bi*bins+bj
			e0[cell] += v
			e1[cell] += v * x
			e2[cell] += v * x * x
		}
	}
	ed0, ed1, ed2 := 0., 0., 0.
	for i := 0; i < bins; i++ {
		for j := 0; j < bins; j++ {
			cell, reflected := i*bins+j, (bins-1-i)*bins+(bins-1-j)
			ed0 += math.Abs(e0[cell] - e0[reflected])
			ed1 += math.Abs(e1[cell] + e1[reflected])
			ed2 += math.Abs(e2[cell] - e2[reflected])
		}
	}
	t.Logf("reflection edge cell mass/source-first/source-second defects %g %g %g", ed0, ed1, ed2)
	if ed0 > 1e-9 || ed1 > 1e-9 || ed2 > 1e-9 {
		t.Fatal("reflection-invariant transport broke simultaneous edge moment parity")
	}
	// The canonical no-op fixture has nonzero centroid and asymmetric weights;
	// it is the separate control against unconditional reflection projection.
}

func TestMomentNormalQuadratureControl(t *testing.T) {
	for _, q := range []int{9, 33, 65} {
		s := independentMomentSolver(t, 31, []float64{.123}, []float64{1}, []float64{15}, q)
		for n := 0; n < 100; n++ {
			if err := s.StepAffine(1, .00004, .00077884); err != nil {
				t.Fatal(err)
			}
		}
		_, mean, variance := independentPointMoments(s.X, s.Mass)
		want := 100 * .00077884 * .00077884
		t.Logf("GH Q%d mean error=%g variance error=%g", q, mean-.127, variance-want)
		if math.Abs(mean-.127) > 1e-10 || math.Abs(variance-want) > 1e-10 {
			t.Fatal("normal quadrature does not preserve its required first two moments")
		}
	}
}

func TestMomentMovingAttractor(t *testing.T) {
	const bins, steps = 81, 1000
	h, lambda, u := 2./bins, .98, .00004
	a := .2 * h
	s := independentMomentSolver(t, bins, []float64{0}, []float64{1}, []float64{15}, 33)
	maxMeanError, maxVariance := 0., 0.
	for n := 0; n < steps; n++ {
		an, anext := a+float64(n)*u, a+float64(n+1)*u
		if err := s.StepAffine(lambda, anext-lambda*an, 0); err != nil {
			t.Fatal(err)
		}
		_, mean, variance := independentPointMoments(s.X, s.Mass)
		want := anext - a*math.Pow(lambda, float64(n+1))
		maxMeanError = math.Max(maxMeanError, math.Abs(mean-want))
		maxVariance = math.Max(maxVariance, variance)
	}
	independentMomentCheck(t, s)
	t.Logf("moving attractor max mean error=%g max variance=%g", maxMeanError, maxVariance)
	if maxMeanError > 1e-10 || maxVariance > 1e-10*h*h {
		t.Fatal("contraction plus sustained weak drift lost subcell moments")
	}
}

func TestMomentNarrowClusterAffineMoments(t *testing.T) {
	const bins = 81
	h := 2. / bins
	for _, kind := range []string{"weak_translation", "subcell_contraction"} {
		s := independentMomentSolver(t, bins, []float64{-.03 * h, .03 * h}, []float64{.5, .5}, []float64{3.75, 3.75, 3.75, 3.75}, 33)
		lambda, shift := 1., .00004
		if kind == "subcell_contraction" {
			lambda, shift = .98, .02*.2*h
		}
		maxMeanError, maxVarianceError := 0., 0.
		for n := 1; n <= 1000; n++ {
			if err := s.StepAffine(lambda, shift, 0); err != nil {
				t.Fatal(err)
			}
			_, mean, variance := independentPointMoments(s.X, s.Mass)
			wantMean := float64(n) * shift
			if lambda != 1 {
				wantMean = .2 * h * (1 - math.Pow(lambda, float64(n)))
			}
			wantVariance := .0009 * h * h * math.Pow(lambda, float64(2*n))
			maxMeanError = math.Max(maxMeanError, math.Abs(mean-wantMean))
			maxVarianceError = math.Max(maxVarianceError, math.Abs(variance-wantVariance))
		}
		independentMomentCheck(t, s)
		t.Logf("narrow cluster %s max mean error=%g max variance error/h²=%g", kind, maxMeanError, maxVarianceError/(h*h))
		if maxMeanError > 1e-10 || maxVarianceError > 1e-10*h*h {
			t.Fatal("narrow represented width is reset, diffused or lost")
		}
	}
}

// This checks moments independently in every physical bin. In particular,
// agreement of the final global mean cannot conceal redistribution between bins.
func TestMomentPerBinLedgerAndConditionalDiagnostics(t *testing.T) {
	x, w := []float64{-.014, .001, .019}, []float64{.2, .5, .3}
	p := []float64{.11, .01, .08, .24, .05, .21, .15, .04, .11}
	edge := make([]float64, len(p))
	for i, v := range p {
		edge[i] = 15 * v
	}
	s := independentMomentSolver(t, 81, x, w, edge, 33)
	const scale, shift, noise = .91, .006, .003
	n := s.Config.Bins
	mass, first, second := make([]float64, n), make([]float64, n), make([]float64, n)
	// A direct finite normal rule oracle precedes all solver compression. The
	// rule's global M1/M2 are also checked against the analytic Gaussian below.
	for i, xi := range x {
		for q, z := range s.Quadrature.Nodes {
			y := math.Max(-1, math.Min(1, scale*xi+shift+noise*z))
			b := min(n-1, max(0, int(math.Floor((y+1)/s.H))))
			m := w[i] * s.Quadrature.Weights[q]
			mass[b] += m
			first[b] += m * y
			second[b] += m * y * y
		}
	}
	if err := s.StepAffine(scale, shift, noise); err != nil {
		t.Fatal(err)
	}
	independentMomentCheck(t, s)
	actualMass, actualFirst, actualSecond := make([]float64, n), make([]float64, n), make([]float64, n)
	for i, m := range s.Mass {
		if m == 0 {
			continue
		}
		b := min(n-1, max(0, int(math.Floor((s.X[i]+1)/s.H))))
		actualMass[b] += m
		actualFirst[b] += m * s.X[i]
		actualSecond[b] += m * s.X[i] * s.X[i]
	}
	d0, d1, d2 := 0., 0., 0.
	for b := 0; b < n; b++ {
		d0 = math.Max(d0, math.Abs(actualMass[b]-mass[b]))
		d1 = math.Max(d1, math.Abs(actualFirst[b]-first[b]))
		d2 = math.Max(d2, math.Abs(actualSecond[b]-second[b]))
	}
	if d0 > 1e-12 || d1 > 1e-12 || d2 > 1e-12 {
		t.Fatalf("actual bin M0/M1/M2 disagree with incoming measure: %g %g %g", d0, d1, d2)
	}
	ledger := s.LastLedger
	seen := make([]bool, n)
	for _, b := range ledger.PerBin {
		if b.Bin < 0 || b.Bin >= n || seen[b.Bin] {
			t.Fatal("invalid/duplicate ledger bin")
		}
		seen[b.Bin] = true
		if math.Abs(b.Mass-mass[b.Bin]) > 1e-12 || math.Abs(b.Mass*b.Mean-first[b.Bin]) > 1e-12 || math.Abs(b.Mass*(b.Variance+b.Mean*b.Mean)-second[b.Bin]) > 1e-12 {
			t.Fatalf("ledger bin%d does not describe its incoming measure", b.Bin)
		}
	}
	for b, m := range mass {
		if m > 0 && !seen[b] {
			t.Fatalf("occupied bin%d is absent from ledger", b)
		}
	}
	weightedFirst, weightedSecond, maxFirst, maxSecond := 0., 0., 0., 0.
	projectedFirst, projectedSecond := 0., 0.
	for i := range x {
		wantFirst := scale*x[i] + shift
		wantSecond := wantFirst*wantFirst + noise*noise
		if math.Abs(ledger.SourceExpectedFirst[i]-wantFirst) > 1e-12 || math.Abs(ledger.SourceExpectedSecond[i]-wantSecond) > 1e-12 {
			t.Fatalf("source%d precompression expectation disagrees with analytic Gaussian", i)
		}
		df := math.Abs(ledger.SourceProjectedFirst[i] - ledger.SourceExpectedFirst[i])
		ds := math.Abs(ledger.SourceProjectedSecond[i] - ledger.SourceExpectedSecond[i])
		weightedFirst += w[i] * df
		weightedSecond += w[i] * ds
		maxFirst, maxSecond = math.Max(maxFirst, df), math.Max(maxSecond, ds)
		projectedFirst += w[i] * ledger.SourceProjectedFirst[i]
		projectedSecond += w[i] * ledger.SourceProjectedSecond[i]
	}
	_, actualMean, actualVariance := independentPointMoments(s.X, s.Mass)
	if math.Abs(projectedFirst-actualMean) > 1e-12 || math.Abs(projectedSecond-(actualVariance+actualMean*actualMean)) > 1e-12 {
		t.Fatal("conditional projected moments do not sum to the actual represented state")
	}
	if math.Abs(weightedFirst-ledger.WeightedAbsRowMeanResidual) > 1e-12 || math.Abs(weightedSecond-ledger.WeightedAbsRowSecondResidual) > 1e-12 || math.Abs(maxFirst-ledger.MaxRowMeanResidual) > 1e-12 || math.Abs(maxSecond-ledger.MaxRowSecondResidual) > 1e-12 {
		t.Fatal("conditional compression error is hidden or incorrectly reported")
	}
	if weightedFirst <= 1e-8 {
		t.Fatal("fixture did not exercise nonzero conditional compression error")
	}
	t.Logf("independent max bin M0/M1/M2 error=%g %g %g; conditional weighted |M1|=%g max|M1|=%g weighted|M2|=%g", d0, d1, d2, weightedFirst, maxFirst, weightedSecond)
}

func TestMomentHKFiniteCountOracle(t *testing.T) {
	x, w := []float64{-.06, .02, .09}, []float64{.2, .5, .3}
	p := []float64{.11, .01, .08, .24, .05, .21, .15, .04, .11}
	edge := make([]float64, 9)
	for i, v := range p {
		edge[i] = 15 * v
	}
	s := independentMomentSolver(t, 81, x, w, edge, 33)
	s.Config.Recommender = "random"
	populationMean, populationSecond := 0., 0.
	for j, m := range w {
		populationMean += m * x[j]
		populationSecond += m * x[j] * x[j]
	}
	wantFirst, wantSecond := 0., 0.
	for i, xi := range x {
		neighborMean, neighborSecond := 0., 0.
		for j, y := range x {
			neighborMean += p[3*i+j] / w[i] * y
			neighborSecond += p[3*i+j] / w[i] * y * y
		}
		mean := xi + .02*(15*(neighborMean-xi)+10*(populationMean-xi))/25
		variance := .02 * .02 * (15*(neighborSecond-neighborMean*neighborMean) + 10*(populationSecond-populationMean*populationMean)) / (25 * 25)
		wantFirst += w[i] * mean
		wantSecond += w[i] * (mean*mean + variance)
	}
	if err := s.Step(); err != nil {
		t.Fatal(err)
	}
	independentMomentCheck(t, s)
	_, mean, variance := independentPointMoments(s.X, s.Mass)
	if math.Abs(mean-wantFirst) > 1e-12 || math.Abs(variance+mean*mean-wantSecond) > 1e-12 {
		t.Fatalf("physical finite-count mean/second disagree with independent all-accepted oracle: %g %g", mean-wantFirst, variance+mean*mean-wantSecond)
	}
	t.Logf("HK all-accepted independent finite-count M1/M2 error=%g %g", mean-wantFirst, variance+mean*mean-wantSecond)
}

func TestMomentHKNoDisplacement(t *testing.T) {
	// Every neighbor is outside confidence; recommendations that are accepted
	// coincide with the source. The count=0 event and all nonzero-count events
	// therefore have the same exact no-op output, with no Gaussian variance.
	s := independentMomentSolver(t, 81, []float64{-.7, .7}, []float64{.3, .7}, []float64{0, 4.5, 10.5, 0}, 33)
	s.Config.Recommender = "random"
	for n := 0; n < 10; n++ {
		if err := s.Step(); err != nil {
			t.Fatal(err)
		}
	}
	independentMomentCheck(t, s)
	for i, interval := range [][2]float64{{-1, 0}, {0, 1}} {
		mass, mean, variance := independentConditionalPoints(s, interval[0], interval[1])
		if math.Abs(mass-[]float64{.3, .7}[i]) > 1e-12 || math.Abs(mean-[]float64{-.7, .7}[i]) > 1e-12 || variance > 1e-22 {
			t.Fatal("zero-displacement finite-count mixture changed actual node law")
		}
	}
	if math.Abs(independentEdgeRectangle(s, -1, 0, 0, 1)-4.5) > 1e-11 || math.Abs(independentEdgeRectangle(s, 0, 1, -1, 0)-10.5) > 1e-11 {
		t.Fatal("zero-displacement finite-count mixture changed directed edge law")
	}
}

func TestMomentIndependentSourceVariance(t *testing.T) {
	// Target spread is tiny compared with the source-to-target displacement.
	// E[d²]-E[d]² loses the nonzero ~1e-18 physical variance in this fixture.
	x, w := []float64{-.15, .15 - 1e-9, .15 + 1e-9}, []float64{1e-30, .5, .5}
	edge := make([]float64, 9)
	for i, m := range w {
		for j, target := range w {
			edge[3*i+j] = 15 * m * target
		}
	}
	edge[0], edge[1], edge[2] = 0, 15*w[0]*.25, 15*w[0]*.75
	s := independentMomentSolver(t, 81, x, w, edge, 33)
	s.Config.Recommender = "random"
	f, err := s.FieldsForSource(0)
	if err != nil {
		t.Fatal(err)
	}
	neighborMean := .25*x[1] + .75*x[2]
	neighborVariance := .25*math.Pow(x[1]-neighborMean, 2) + .75*math.Pow(x[2]-neighborMean, 2)
	populationMean := .5*x[1] + .5*x[2]
	populationVariance := .5*math.Pow(x[1]-populationMean, 2) + .5*math.Pow(x[2]-populationMean, 2) + w[0]*math.Pow(x[0]-populationMean, 2)
	t.Logf("source displaced=.3 targetspread=1e-9 VN=%g oracle=%g VR=%g oracle=%g", f.VN, neighborVariance, f.VR, populationVariance)
	if math.Abs(f.VN/neighborVariance-1) > 1e-6 || math.Abs(f.VR/populationVariance-1) > 1e-6 {
		t.Fatal("subcell target variance vanished by displacement-moment subtraction")
	}
}

func TestMomentClippingLedger(t *testing.T) {
	// Signed mean clipping cancels exactly in this symmetric law; the absolute
	// clipping displacement must still be reported as a positive quantity.
	s := independentMomentSolver(t, 41, []float64{-.995, .995}, []float64{.5, .5}, []float64{3.75, 3.75, 3.75, 3.75}, 65)
	postFirst, postSecond, absChange := 0., 0., 0.
	for _, x := range []float64{-.995, .995} {
		for q, z := range s.Quadrature.Nodes {
			raw := x + .05*z
			y := math.Max(-1, math.Min(1, raw))
			m := .5 * s.Quadrature.Weights[q]
			postFirst += m * y
			postSecond += m * y * y
			absChange += m * math.Abs(y-raw)
		}
	}
	if err := s.StepAffine(1, 0, .05); err != nil {
		t.Fatal(err)
	}
	independentMomentCheck(t, s)
	_, mean, variance := independentPointMoments(s.X, s.Mass)
	l := s.LastLedger
	if math.Abs(mean-postFirst) > 1e-12 || math.Abs(variance+mean*mean-postSecond) > 1e-12 || math.Abs(l.Postclip.First-postFirst) > 1e-12 || math.Abs(l.Postclip.Second-postSecond) > 1e-12 {
		t.Fatal("clipped finite normal rule moments do not match actual represented state")
	}
	if math.Abs(l.Preclip.First) > 1e-12 || math.Abs(l.Preclip.Second-(.995*.995+.05*.05)) > 1e-12 || math.Abs(l.ClippingFirstChange) > 1e-12 || math.Abs(l.ClippingAbsoluteDisplacement-absChange) > 1e-12 || math.Abs(l.ClippingAbsFirstChange+absChange) > 1e-12 || absChange <= 0 {
		t.Fatalf("signed/absolute clipping ledger is invalid: signed=%g absoluteDisplacement=%g absMomentChange=%g expected absolute=%g", l.ClippingFirstChange, l.ClippingAbsoluteDisplacement, l.ClippingAbsFirstChange, absChange)
	}
	// Independent closed-form clipped-Gaussian reference. This last difference
	// is a finite-Q diagnostic, not compression error.
	mu, sd := .995, .05
	a, b := (-1-mu)/sd, (1-mu)/sd
	phi := func(z float64) float64 { return math.Exp(-z*z/2) / math.Sqrt(2*math.Pi) }
	pa, pb := .5*math.Erfc(-a/math.Sqrt2), .5*math.Erfc(-b/math.Sqrt2)
	exactSecond := (mu*mu+sd*sd)*(pb-pa) + 2*mu*sd*(phi(a)-phi(b)) + sd*sd*(a*phi(a)-b*phi(b)) + pa + (1 - pb)
	t.Logf("clipping signed mean change=%g absolute displacement=%g finite-GH second=%g exact clipped-Gaussian second=%g quadrature difference=%g", l.ClippingFirstChange, absChange, postSecond, exactSecond, postSecond-exactSecond)
}

func TestMomentMachineZeroCommonMap(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	// GH2 has exactly equal binary64 weights. GH33's final two compression
	// weights straddle .5 by roundoff, so only one product necessarily rounds0.
	s := independentMomentSolver(t, 81, []float64{0, .6}, []float64{tiny, 1}, []float64{0, 15 * tiny, 0, 15}, 2)
	if len(s.Quadrature.Weights) != 2 || s.Quadrature.Weights[0] != .5 || s.Quadrature.Weights[1] != .5 {
		t.Fatal("machine-zero fixture requires exact equal half probabilities")
	}
	if err := s.StepAffine(1, 0, 1e-4); err != nil {
		t.Fatal(err)
	}
	independentMomentCheck(t, s)
	l := s.LastLedger
	if l.ZeroNodeMassColumnsMerged < 1 || l.ZeroNodeMassMergedConditionalProbability < .99 || l.ZeroNodeMassWeightedMassUpperBound <= 0 || l.ZeroNodeMassWeightedMassUpperBound > 1e-300 {
		t.Fatalf("unreported/overbroad machine-zero remap: columns=%d conditionalProbability=%g massUpperBound=%g", l.ZeroNodeMassColumnsMerged, l.ZeroNodeMassMergedConditionalProbability, l.ZeroNodeMassWeightedMassUpperBound)
	}
	for _, source := range []int{0, 1} {
		probability := 0.
		for _, p := range s.LastTransition.Rows[source] {
			probability += p.Weight
			if p.Weight <= 0 || s.Mass[p.Index] <= 0 {
				t.Fatal("common map kept a positive transition to an unrepresented node")
			}
		}
		if math.Abs(probability-1) > 1e-13 {
			t.Fatal("machine-zero remap pruned source conditional probability")
		}
	}
	if l.MaxRowMeanResidual < .5 || l.ZeroNodeMassMaxDistance < .5 {
		t.Fatal("isolated subnormal source remap hid its large conditional displacement")
	}
	t.Logf("machine-zero common remap columns=%d conditionalProbability=%g massUpperBound=%g firstUpperBound=%g secondUpperBound=%g maxDistance=%g maxRowMeanResidual=%g", l.ZeroNodeMassColumnsMerged, l.ZeroNodeMassMergedConditionalProbability, l.ZeroNodeMassWeightedMassUpperBound, l.ZeroNodeMassFirstMomentUpperBound, l.ZeroNodeMassSecondMomentUpperBound, l.ZeroNodeMassMaxDistance, l.MaxRowMeanResidual)
}

func TestMomentSelfConsistentWeakDriftHeadline(t *testing.T) {
	for _, bins := range []int{81, 241, 481} {
		h := 2 / float64(bins)
		offset := h / math.Sqrt(12)
		s := independentMomentSolver(t, bins, []float64{-offset, offset}, []float64{.5, .5}, []float64{3.75, 3.75, 3.75, 3.75}, 33)
		maxMeanError, maxVarianceError := 0., 0.
		for n := 1; n <= 1000; n++ {
			_, currentMean, _ := independentPointMoments(s.X, s.Mass)
			if err := s.StepAffine(.98, .02*currentMean+.00004, 0); err != nil {
				t.Fatalf("B%d step%d: %v", bins, n, err)
			}
			_, mean, variance := independentPointMoments(s.X, s.Mass)
			wantVariance := h * h / 12 * math.Pow(.98, float64(2*n))
			maxMeanError = math.Max(maxMeanError, math.Abs(mean-float64(n)*.00004))
			maxVarianceError = math.Max(maxVarianceError, math.Abs(variance-wantVariance))
		}
		independentMomentCheck(t, s)
		_, mean, variance := independentPointMoments(s.X, s.Mass)
		wantVariance := h * h / 12 * math.Pow(.98, 2000)
		t.Logf("headline self-consistent weak drift B%d mean=%.17g maxMeanError=%g variance=%g exactVariance=%g varianceRatio=%g maxVarianceError/h²=%g", bins, mean, maxMeanError, variance, wantVariance, variance/wantVariance, maxVarianceError/(h*h))
		if maxMeanError > 1e-10 || maxVarianceError > 1e-10*h*h || math.Abs(variance/wantVariance-1) > .001 {
			t.Fatal("self-consistent weak drift is pinned or its narrowing variance was reset")
		}
	}
}
