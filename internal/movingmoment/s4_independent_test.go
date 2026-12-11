package movingmoment

import (
	"fmt"
	"math"
	"testing"
)

type s4Atom struct{ x, p float64 }

func s4Solver(t *testing.T, cfg Config) *Solver {
	t.Helper()
	s, err := newFixtureSolver(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func s4Fixture() ([]float64, []float64, []float64) {
	return []float64{-.8, -.17, .12, .72}, []float64{.17, .23, .31, .29},
		[]float64{0, .6, .1, .3, .3, .1, .4, .2, .2, .3, .1, .4, .2, .2, .6, 0}
}

func s4Edges(w, p []float64, k int) []float64 {
	e := make([]float64, len(p))
	n := len(w)
	for i, m := range w {
		for j := range w {
			e[i*n+j] = float64(k) * m * p[i*n+j]
		}
	}
	return e
}

func s4Close(t *testing.T, got, want, tol float64, label string) {
	t.Helper()
	if math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-want) > tol {
		t.Fatalf("%s got %.17g want %.17g tolerance %g", label, got, want, tol)
	}
}

// Scalar physical-cell Gram oracle; no runtime score or backend is reused.
func s4ScalarLaws(s *Solver, i int) (neighbor, rec []float64) {
	n := len(s.Mass)
	neighbor = make([]float64, n)
	rec = make([]float64, n)
	grams := make([][]float64, n)
	for a, m := range s.Mass {
		grams[a] = make([]float64, s.Config.Bins)
		if m == 0 {
			continue
		}
		for j := range s.Mass {
			b := min(s.Config.Bins-1, max(0, int(math.Floor((s.X[j]+1)/s.H))))
			grams[a][b] += s.Edge[a*n+j] / (float64(s.Config.Degree) * m)
		}
	}
	for j, m := range s.Mass {
		neighbor[j] = s.Edge[i*n+j] / (float64(s.Config.Degree) * s.Mass[i])
		score := 1.
		switch s.Config.Recommender {
		case "opinion_random":
			score = math.Pow(math.Max(1-math.Abs(s.X[j]-s.X[i])/s.Config.Support, 0), s.Config.Steepness)
		case "structure_random_l0":
			overlap := 0.
			for c := range grams[i] {
				overlap += grams[i][c] * grams[j][c] / s.H
			}
			score = math.Pow(overlap, s.Config.Steepness)
		}
		rec[j] = m * score
	}
	totalN, totalR := 0., 0.
	for j := range rec {
		totalN += neighbor[j]
		totalR += rec[j]
	}
	for j := range rec {
		neighbor[j] /= totalN
		if totalR > 0 {
			rec[j] /= totalR
		} else {
			rec[j] = s.Mass[j]
		}
	}
	return
}

// Enumerate every neighbor/recommendation draw, then uniformly choose one
// accepted slot. This independently validates exact finite-count DD choice.
func s4ChoiceOracle(s *Solver, source int) []s4Atom {
	nlaw, rlaw := s4ScalarLaws(s, source)
	slots := s.Config.Degree + s.Config.Recommendations
	answer := []s4Atom{}
	add := func(x, p float64) {
		for j := range answer {
			if math.Abs(answer[j].x-x) < 1e-14 {
				answer[j].p += p
				return
			}
		}
		answer = append(answer, s4Atom{x, p})
	}
	var enumerate func(int, float64, []int)
	enumerate = func(slot int, p float64, accepted []int) {
		if slot == slots {
			if len(accepted) == 0 {
				add(s.X[source], p)
				return
			}
			for _, j := range accepted {
				add(s.X[source]+s.Config.Alpha*(s.X[j]-s.X[source]), p/float64(len(accepted)))
			}
			return
		}
		law := rlaw
		if slot < s.Config.Degree {
			law = nlaw
		}
		for j, q := range law {
			if q == 0 {
				continue
			}
			chosen := accepted
			if math.Abs(s.X[j]-s.X[source]) <= s.Config.Epsilon {
				chosen = append(append([]int(nil), accepted...), j)
			}
			enumerate(slot+1, p*q, chosen)
		}
	}
	enumerate(0, 1, nil)
	return answer
}

func TestS4DDExactCountChoice(t *testing.T) {
	x, w, p := s4Fixture()
	for _, law := range []struct {
		rec string
		z   float64
	}{{"random", 1}, {"opinion_random", 1}, {"opinion_random", 4}, {"structure_random_l0", 1}, {"structure_random_l0", 4}} {
		s := s4Solver(t, Config{Bins: 11, Dynamics: "deffuant", Recommender: law.rec, Steepness: law.z, Alpha: .13, Epsilon: .4, Support: .4, Degree: 2, Recommendations: 2, InitialPositions: x, InitialMasses: w, InitialEdges: s4Edges(w, p, 2)})
		expected := make([][]s4Atom, len(x))
		for i := range x {
			expected[i] = s4ChoiceOracle(s, i)
		}
		ledger, _, err := s.preparePhysicalPackets()
		if err != nil {
			t.Fatal(err)
		}
		actual := make([][]s4Atom, len(x))
		for _, packets := range s.packets {
			for _, a := range packets {
				if a.Source < len(x) {
					actual[a.Source] = append(actual[a.Source], s4Atom{a.X, a.Prob})
				}
			}
		}
		for i, wanted := range expected {
			got := make([]float64, len(wanted))
			for _, a := range actual[i] {
				match := -1
				for j, b := range wanted {
					if math.Abs(a.x-b.x) < 1e-13 {
						match = j
						break
					}
				}
				if match < 0 {
					t.Fatalf("DD emitted non-exact partner atom (%s z%g source%d x%.17g)", law.rec, law.z, i, a.x)
				}
				got[match] += a.p
			}
			first, second, total := 0., 0., 0.
			for j, b := range wanted {
				s4Close(t, got[j], b.p, 2e-12, "DD exhaustive slot probability")
				first += b.p * b.x
				second += b.p * b.x * b.x
				total += got[j]
			}
			s4Close(t, total, 1, 2e-12, "DD row sum")
			s4Close(t, ledger.SourceExpectedFirst[i], first, 2e-12, "DD exact first moment")
			s4Close(t, ledger.SourceExpectedSecond[i], second, 2e-12, "DD exact second moment")
		}
	}
}

func TestS4StructureScalarGramAndSplit(t *testing.T) {
	x, w := []float64{-.35, .02, .46, .8}, []float64{.2, .3, .25, .25}
	p := []float64{.1, .2, .3, .4, .3, .4, .2, .1, .2, .1, .5, .2, .4, .2, .1, .3}
	for _, z := range []float64{1, 4} {
		cfg := Config{Bins: 11, Recommender: "structure_random_l0", Steepness: z, Degree: 15, InitialPositions: x, InitialMasses: w, InitialEdges: s4Edges(w, p, 15)}
		s := s4Solver(t, cfg)
		if err := s.PrepareStructureScores(); err != nil {
			t.Fatal(err)
		}
		for i := range x {
			nwant, rwant := s4ScalarLaws(s, i)
			ngot, rgot, err := s.ExposureLaws(i)
			if err != nil {
				t.Fatal(err)
			}
			row := 0.
			for j := range s.Mass {
				if rgot[j] < 0 {
					t.Fatal("negative structure recommendation")
				}
				row += rgot[j]
				s4Close(t, ngot[j], nwant[j], 2e-13, "neighbor row")
				s4Close(t, rgot[j], rwant[j], 2e-13, "independent scalar recommendation")
			}
			s4Close(t, row, 1, 2e-13, "structure row sum")
			for j := range x {
				g := 0.
				for a := range x {
					for b := range x {
						ca := int(math.Floor((x[a] + 1) / s.H))
						cb := int(math.Floor((x[b] + 1) / s.H))
						if ca == cb {
							g += p[i*len(x)+a] * p[j*len(x)+b] / s.H
						}
					}
				}
				s4Close(t, s.StructureOverlap(i, j), g, 2e-12, "scalar histogram Gram")
			}
		}
		// Split source/target0 within its same physical cell, preserving all
		// conditional neighbor laws. A naive atomwise dot product would change.
		fractions := []float64{.37, .63, 1, 1, 1}
		old := []int{0, 0, 1, 2, 3}
		sx := []float64{x[0] - .02*s.H, x[0] + .02*s.H, x[1], x[2], x[3]}
		sw := make([]float64, 5)
		se := make([]float64, 25)
		for a := range old {
			sw[a] = w[old[a]] * fractions[a]
			for b := range old {
				se[a*5+b] = cfg.InitialEdges[old[a]*4+old[b]] * fractions[a] * fractions[b]
			}
		}
		cfg.InitialPositions, cfg.InitialMasses, cfg.InitialEdges = sx, sw, se
		split := s4Solver(t, cfg)
		if err := split.PrepareStructureScores(); err != nil {
			t.Fatal(err)
		}
		for a := range old {
			_, base, err := s.ExposureLaws(old[a])
			if err != nil {
				t.Fatal(err)
			}
			_, rec, err := split.ExposureLaws(a)
			if err != nil {
				t.Fatal(err)
			}
			agg := make([]float64, 4)
			for b := range old {
				agg[old[b]] += rec[b]
			}
			for j := range agg {
				s4Close(t, agg[j], base[j], 2e-12, "same-target-cell split invariant")
			}
		}
	}
}

func TestS4CommonTransitionAndMoments(t *testing.T) {
	x, w, p := s4Fixture()
	s := s4Solver(t, Config{Bins: 11, Dynamics: "deffuant", Recommender: "structure_random_l0", Steepness: 4, RewiringProbability: .02 * 32, Degree: 15, Recommendations: 10, InitialPositions: x, InitialMasses: w, InitialEdges: s4Edges(w, p, 15)})
	oldMass := append([]float64(nil), s.Mass...)
	_, rewired, err := s.preparePhysicalPackets()
	if err != nil {
		t.Fatal(err)
	}
	if err = s.Step(); err != nil {
		t.Fatal(err)
	}
	independentMomentCheck(t, s)
	n := len(s.Mass)
	wm, we := make([]float64, n), make([]float64, n*n)
	for i, m := range oldMass {
		for _, a := range s.LastTransition.Rows[i] {
			wm[a.Index] += m * a.Weight
		}
		for j := range oldMass {
			if rewired[i*n+j] == 0 {
				continue
			}
			for _, a := range s.LastTransition.Rows[i] {
				for _, b := range s.LastTransition.Rows[j] {
					we[a.Index*n+b.Index] += rewired[i*n+j] * a.Weight * b.Weight
				}
			}
		}
	}
	for i := range wm {
		s4Close(t, s.Mass[i], wm[i], 2e-12, "common-T node mass")
		for j := range wm {
			s4Close(t, s.Edge[i*n+j], we[i*n+j], 2e-12, "direct common-T edge sandwich")
		}
	}
	mass, mean, variance := independentPointMoments(s.X, s.Mass)
	s4Close(t, mass, s.LastLedger.Postclip.Mass, 2e-12, "node M0")
	s4Close(t, mass*mean, s.LastLedger.Postclip.First, 2e-12, "node M1")
	s4Close(t, mass*(variance+mean*mean), s.LastLedger.Postclip.Second, 2e-12, "node M2")
	for bin := 0; bin < s.Config.Bins; bin++ {
		for q := 0; q <= 2; q++ {
			a, b := 0., 0.
			for i, m := range s.Mass {
				if min(s.Config.Bins-1, max(0, int(math.Floor((s.X[i]+1)/s.H)))) != bin {
					continue
				}
				a += m * math.Pow(s.X[i], float64(q))
				for j := range s.Mass {
					b += s.Edge[i*n+j] / 15 * math.Pow(s.X[i], float64(q))
				}
			}
			s4Close(t, b, a, 2e-12, "source-E bin moment")
		}
	}
}

func TestS4R32RareRejectionBound(t *testing.T) {
	for _, delta := range []float64{1e-6, 1e-10, 1e-14} {
		w := []float64{.7, .3}
		p := []float64{1 - delta, delta, .2, .8}
		s := s4Solver(t, Config{Bins: 11, RewiringProbability: .02 * 32, Recommender: "opinion_random", Steepness: 4, Degree: 15, Recommendations: 10, InitialPositions: []float64{0, .9}, InitialMasses: w, InitialEdges: s4Edges(w, p, 15)})
		_, edge, err := s.preparePhysicalPackets()
		if err != nil {
			t.Fatal(err)
		}
		n := len(s.Mass)
		retained := edge[1] / s.Edge[1]
		a := -math.Expm1(15 * math.Log1p(-delta))
		want := 1 - .02*32*a/(15*delta)
		s4Close(t, retained, want, 2e-11, "r32 exact rare-rejection loss")
		if retained < 1-.02*32-1e-11 {
			t.Fatal("r32 positivity rate bound violated")
		}
		for i, m := range s.Mass {
			row := 0.
			for _, v := range edge[i*n : (i+1)*n] {
				if v < 0 {
					t.Fatal("negative r32 rewiring")
				}
				row += v
			}
			s4Close(t, row, 15*m, 2e-12, "rewire source mass")
		}
	}
	if _, err := newFixtureSolver(Config{Alpha: .02, RewiringProbability: .02 * 50.001}); err == nil {
		t.Fatal("unsafe alpha*r>1 accepted")
	}
}

func TestS4StoppingObservesSubcellMotion(t *testing.T) {
	makeState := func() *Solver {
		s := s4Solver(t, Config{Bins: 161, InitialPositions: []float64{0}, InitialMasses: []float64{1}, InitialEdges: []float64{15}})
		if err := s.StepAffine(1, 0, 0); err != nil {
			t.Fatal(err)
		}
		return s
	}
	cfg := StoppingConfig{Mode: "state_and_energy", CheckEvery: 1, PatienceSteps: 3, StateL1Tolerance: 2e-7, EnergyAbsoluteTolerance: 2e-9, EnergyRelativeTolerance: 2e-7}
	s := makeState()
	plan, err := NewStoppingPlan(s, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for step := 1; step <= 10; step++ {
		if err = s.StepAffine(1, .00004, 0); err != nil {
			t.Fatal(err)
		}
		status := plan.Check(step, s)
		if status.Stop || status.StableSteps != 0 || status.StateL1Rate < .00004/s.H {
			t.Fatalf("same-bin motion incorrectly stationary: %+v", status)
		}
	}
	s = makeState()
	plan, err = NewStoppingPlan(s, cfg)
	if err != nil {
		t.Fatal(err)
	}
	status := StoppingStatus{}
	for step := 1; step <= 3; step++ {
		if err = s.StepAffine(1, 0, 0); err != nil {
			t.Fatal(err)
		}
		status = plan.Check(step, s)
	}
	if !status.Stop {
		t.Fatal("stationary control did not stop; motion check would be vacuous")
	}
}

func TestS4RulesLawsEpsilonSmoke(t *testing.T) {
	for _, dynamics := range []string{"hk", "deffuant"} {
		for _, law := range []struct {
			r string
			z float64
		}{{"random", 1}, {"opinion_random", 1}, {"opinion_random", 4}, {"structure_random_l0", 1}, {"structure_random_l0", 4}} {
			for _, eps := range []float64{.2, .4, .8} {
				t.Run(fmt.Sprintf("%s_%s_z%g_eps%g", dynamics, law.r, law.z, eps), func(t *testing.T) {
					s := s4Solver(t, Config{Bins: 7, Dynamics: dynamics, Recommender: law.r, Steepness: law.z, Epsilon: eps, RewiringProbability: .02 * 32, Degree: 15, Recommendations: 10})
					for step := 0; step < 2; step++ {
						if err := s.Step(); err != nil {
							t.Fatal(err)
						}
						independentMomentCheck(t, s)
						m, mu, v := independentPointMoments(s.X, s.Mass)
						s4Close(t, m*mu, s.LastLedger.Postclip.First, 2e-12, "smoke first")
						s4Close(t, m*(v+mu*mu), s.LastLedger.Postclip.Second, 2e-12, "smoke second")
					}
				})
			}
		}
	}
}

func TestS4ZeroRewiringAnalyticProduct(t *testing.T) {
	for _, dynamics := range []string{"hk", "deffuant"} {
		var random *Solver
		for _, law := range []struct {
			r string
			z float64
		}{{"random", 1}, {"opinion_random", 1}, {"opinion_random", 4}, {"structure_random_l0", 1}, {"structure_random_l0", 4}} {
			s := s4Solver(t, Config{Bins: 7, Dynamics: dynamics, Recommender: law.r, Steepness: law.z, Degree: 15, Recommendations: 10})
			for step := 0; step <= 3; step++ {
				n := len(s.Mass)
				for i, a := range s.Mass {
					for j, b := range s.Mass {
						s4Close(t, s.Edge[i*n+j]/15, a*b, 2e-12, "r0 product edge")
					}
				}
				node, edge := s.Energies()
				s4Close(t, edge, 2*node, 2e-12, "r0 U_E=2U_rho")
				if step < 3 {
					if err := s.Step(); err != nil {
						t.Fatal(err)
					}
				}
			}
			if law.r == "random" {
				random = s
			}
			if law.r == "structure_random_l0" {
				for i := range s.Mass {
					s4Close(t, s.Mass[i], random.Mass[i], 2e-11, "r0 structure=random mass")
					s4Close(t, s.X[i], random.X[i], 2e-11, "r0 structure=random support")
					for j := range s.Mass {
						s4Close(t, s.Edge[i*len(s.Mass)+j], random.Edge[i*len(s.Mass)+j], 2e-11, "r0 structure=random edge")
					}
				}
			}
		}
	}
}
