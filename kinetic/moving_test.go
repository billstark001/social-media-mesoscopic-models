package kinetic

import (
	"encoding/json"
	"math"
	"reflect"
	"smp-meso/internal/movingmoment"
	"smp-meso/numerics"
	"smp-meso/protocol"
	"testing"
)

func movingRequest(dynamics, recommender string) RunRequest {
	r := testRequest(dynamics, "measure_moving", recommender)
	r.NoiseDiffusion = 0
	r.ConfidenceMode = "actual_support"
	r.Dt = 1
	r.Dynamics.Influence = .02
	r.Dynamics.RewiringRate = .04
	r.Recommender.RandomRatio = 0
	r.Resolution.OpinionQuadratureRule = numerics.GaussHermiteRule
	r.Resolution.OpinionQuadraturePoints = 3
	r.Observables.NodeEnergy = true
	r.Observables.EdgeEnergy = true
	return r
}
func bitsEqual(t *testing.T, got, want []float64, label string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s dimensions", label)
	}
	for i, v := range got {
		if math.Float64bits(v) != math.Float64bits(want[i]) {
			t.Fatalf("%s[%d] %x != %x", label, i, math.Float64bits(v), math.Float64bits(want[i]))
		}
	}
}
func array(t *testing.T, a *protocol.EncodedArray) []float64 {
	t.Helper()
	if a == nil {
		t.Fatal("missing array")
	}
	v, _, e := a.DecodeFloat64()
	if e != nil {
		t.Fatal(e)
	}
	return v
}
func TestMovingPublicRulesAndStrictCodec(t *testing.T) {
	for _, d := range []string{"hk", "deffuant"} {
		for _, rec := range []string{"random", "opinion_random", "structure_random_l0"} {
			for _, z := range []float64{1, 4} {
				r := movingRequest(d, rec)
				r.Recommender.Steepness = z
				payload, e := json.Marshal(r)
				if e != nil {
					t.Fatal(e)
				}
				decoded, e := DecodeRequest(payload)
				if e != nil {
					t.Fatal(e)
				}
				out, e := Run(decoded)
				if e != nil {
					t.Fatalf("%s/%s/%g: %v", d, rec, z, e)
				}
				if out.Diagnostics.OpinionMethod != "measure_moving" || out.Diagnostics.Moving.NativeSupports != 2*r.OpinionBins || out.Diagnostics.Moving.NormalQuadratureUsed != (d == "hk") {
					t.Fatal("method identity")
				}
				if out.Diagnostics.MaxFixedDegreeResidual > 1e-10 || out.Diagnostics.MaxNodeMassResidual > 1e-12 {
					t.Fatal("conservation")
				}
				if len(array(t, out.Series.NodeEnergy)) != 3 {
					t.Fatal("scalar series")
				}
			}
		}
	}
}
func TestMovingAdapterMatchesScientificBaselineBits(t *testing.T) {
	for _, d := range []string{"hk", "deffuant"} {
		r := movingRequest(d, "opinion_random")
		r.Observables = ObservablesConfig{MinimumBandwidth: .01, ObjectiveEffectiveSamples: 100}
		m, e := newMovingRuntime(r, nil)
		if e != nil {
			t.Fatal(e)
		}
		ref, e := movingmoment.NewSolver(movingmoment.Config{DomainMin: -1, DomainMax: 1,
			Bins: r.OpinionBins, NormalQ: r.Resolution.OpinionQuadraturePoints, NormalRule: r.Resolution.OpinionQuadratureRule,
			Alpha: .02, RewiringProbability: .04, Epsilon: r.Dynamics.Tolerance,
			Degree: r.OutDegree, Recommendations: r.RecommendationCount, Recommender: "opinion_random",
			Steepness: r.Recommender.Steepness, Support: r.Recommender.OpinionTolerance, Dynamics: d,
			Packets: 2, StructureMode: "histogram_l0"})
		if e != nil {
			t.Fatal(e)
		}
		bitsEqual(t, m.solver.X, ref.X, "initial X")
		bitsEqual(t, m.solver.Mass, ref.Mass, "initial mass")
		bitsEqual(t, m.solver.Edge, ref.Edge, "initial edge")
		for k := 1; k <= 4; k++ {
			if e = m.advance(k, nil); e != nil {
				t.Fatal(e)
			}
			if e = ref.Step(); e != nil {
				t.Fatal(e)
			}
			bitsEqual(t, m.solver.X, ref.X, "X")
			bitsEqual(t, m.solver.Mass, ref.Mass, "mass")
			bitsEqual(t, m.solver.Edge, ref.Edge, "edge")
			if !reflect.DeepEqual(m.solver.LastLedger, ref.LastLedger) {
				t.Fatal("raw ledger differs")
			}
		}
	}
}
func TestMovingEffectiveStepAndSnapshotSupport(t *testing.T) {
	r := movingRequest("hk", "opinion_random")
	steps, _ := protocol.EncodeFloat64([]float64{0, 1, 4}, 3)
	r.Snapshots = SnapshotsConfig{RecordSteps: steps, Rho: true, Edge: true, Velocity: true, RewiringFlux: true, NodePotential: true, EdgePotential: true, FinalRho: true, FinalEdge: true, FinalNodePotential: true, FinalEdgePotential: true}
	a, e := Run(r)
	if e != nil {
		t.Fatal(e)
	}
	changed := r
	changed.Dt = .25
	changed.Dynamics.Influence = .08
	changed.Dynamics.RewiringRate = .16
	b, e := Run(changed)
	if e != nil {
		t.Fatal(e)
	}
	bitsEqual(t, array(t, a.Snapshots.FinalNativePositions), array(t, b.Snapshots.FinalNativePositions), "effective alpha X")
	bitsEqual(t, array(t, a.Snapshots.FinalNativeMasses), array(t, b.Snapshots.FinalNativeMasses), "effective alpha mass")
	bitsEqual(t, array(t, a.Snapshots.FinalNativeEdge), array(t, b.Snapshots.FinalNativeEdge), "effective q edge")
	if a.Snapshots.Rho.Shape != "3x7" || a.Snapshots.NativePositions.Shape != "3x14" || a.Snapshots.NativeEdge.Shape != "3x14x14" {
		t.Fatal("native and physical dimensions mixed")
	}
	x, m, edge := array(t, a.Snapshots.FinalNativePositions), array(t, a.Snapshots.FinalNativeMasses), array(t, a.Snapshots.FinalNativeEdge)
	f := DescribeState(x, m, edge, r.Dynamics.Tolerance, r.OutDegree)
	ue := array(t, a.Snapshots.NodeEnergy)
	ee := array(t, a.Snapshots.EdgeEnergy)
	if f.NodeEnergy != ue[len(ue)-1] || f.EdgeEnergy != ee[len(ee)-1] {
		t.Fatal("snapshot energy is not native energy")
	}
}
func TestMovingRejectsUnvalidatedChoices(t *testing.T) {
	cases := []func(*RunRequest){func(r *RunRequest) { r.ConfidenceMode = "center" }, func(r *RunRequest) { r.NoiseDiffusion = .001 }, func(r *RunRequest) { r.Recommender.Type = "structure_random_l1" }, func(r *RunRequest) { r.Moving = &MovingConfig{SupportsPerBin: 4} }, func(r *RunRequest) { r.Moving = &MovingConfig{HKClosure: "bounded_gaussian"} }}
	for _, change := range cases {
		r := movingRequest("hk", "random")
		change(&r)
		if _, e := Run(r); e == nil {
			t.Fatal("accepted an unsupported scientific choice")
		}
	}
	r := testRequest("hk", "measure", "random")
	r.Moving = &MovingConfig{}
	if e := r.Validate(); e == nil {
		t.Fatal("old method accepted moving fields")
	}
}
func TestMovingZeroInfluenceRetainsPositionsAndRewires(t *testing.T) {
	r := movingRequest("deffuant", "random")
	r.Dynamics.Influence = 0
	s, e := newMovingRuntime(r, nil)
	if e != nil {
		t.Fatal(e)
	}
	before := append([]float64(nil), s.solver.X...)
	beforeE := append([]float64(nil), s.solver.Edge...)
	if e = s.advance(1, nil); e != nil {
		t.Fatal(e)
	}
	// Same-cell representation may canonicalize labels; exact measures remain.
	for i, x := range before {
		found := false
		for j, y := range s.solver.X {
			if x == y && s.solver.Mass[j] > 0 {
				found = true
			}
		}
		if !found {
			t.Fatalf("zero-alpha atom %d moved", i)
		}
	}
	if reflect.DeepEqual(beforeE, s.solver.Edge) {
		t.Fatal("independent rewiring q was ignored")
	}
}
func TestMovingAtomicProjectionAndContinuation(t *testing.T) {
	r := movingRequest("deffuant", "random")
	r.RecordEvery = 1
	x, w := []float64{-.6, -.05, .33}, []float64{.2, .3, .5}
	// Nonproduct fixed-degree edge law, including correlated off-diagonal rows.
	e := []float64{.4, .4, 0, .2, .4, .6, .1, .3, 1.6}
	p, err := protocol.EncodeNodeEdgeProjection(w, e, 3)
	if err != nil {
		t.Fatal(err)
	}
	px, _ := protocol.EncodeFloat64(x, 3)
	p.Positions = &px
	options := TraceOptions{InitialState: &p, PhysicalStep: r.Dt, SnapshotSteps: []int{0, 1, 4}, EnergyBudgets: true}
	session, err := NewTraceSession(r, options)
	if err != nil {
		t.Fatal(err)
	}
	if err = session.Continue(2); err != nil {
		t.Fatal(err)
	}
	if session.Result().Diagnostics.StopReason != "partial_horizon" {
		t.Fatal("continuation status")
	}
	if err = session.Continue(4); err != nil {
		t.Fatal(err)
	}
	out := session.Result()
	once, err := TraceFromState(r, options)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(out.Frames, once.Frames) || !reflect.DeepEqual(out.Polarization, once.Polarization) || *out.Pathway != *once.Pathway {
		t.Fatal("continuation changed trajectory")
	}
	first, last := out.Frames[0], out.Frames[len(out.Frames)-1]
	for i := range x {
		if first.Positions[i] != x[i] || first.Rho[i] != w[i] {
			t.Fatal("atomic initial state replaced")
		}
		for j := range x {
			if first.Edge[i*14+j] != e[i*3+j] {
				t.Fatal("nonproduct edge replaced")
			}
		}
	}
	if len(last.ProjectedRho) != r.OpinionBins || len(last.Rho) != 2*r.OpinionBins {
		t.Fatal("trace dimensions")
	}
	if math.Abs((last.EdgeEnergy-first.EdgeEnergy)-(last.BudgetRewire+last.BudgetMotion)) > 1e-15 {
		t.Fatal("split energy budget")
	}
	frozen, err := InspectFrozenState(r, &p)
	if err != nil {
		t.Fatal(err)
	}
	if len(frozen.NextPositions) != 14 || len(frozen.Transition) != 196 {
		t.Fatal("frozen transition lacks destination positions")
	}
}
func TestMovingOverCapacityInitialCommonCompression(t *testing.T) {
	r := movingRequest("deffuant", "random")
	r.OpinionBins = 2
	r.Steps = 1
	r.RecordEvery = 1
	x := []float64{-.9, -.8, -.7, .5, .6, .8}
	w := []float64{.1, .1, .2, .2, .1, .3}
	edge := make([]float64, 36)
	for i, m := range w {
		edge[i*6+(i+1)%6] = float64(r.OutDegree) * m
	}
	p, err := protocol.EncodeNodeEdgeProjection(w, edge, 6)
	if err != nil {
		t.Fatal(err)
	}
	px, _ := protocol.EncodeFloat64(x, 6)
	p.Positions = &px
	m, err := newMovingRuntime(r, &p)
	if err != nil {
		t.Fatal(err)
	}
	if m.initialCompression == nil || m.initialization != "explicit_atomic_node_edge_projection_common_moment_compression" {
		t.Fatal("missing initial compression identity")
	}
	before := DescribeState(x, w, edge, r.Dynamics.Tolerance, r.OutDegree)
	after := DescribeState(m.axis, m.solver.Mass, m.solver.Edge, r.Dynamics.Tolerance, r.OutDegree)
	if math.Abs(before.Variance-after.Variance) > 1e-15 {
		t.Fatal("initial M2 compression")
	}
	l := m.initialCompression
	if math.Abs(l.Compressed.First-l.Before.First) > 1e-15 || math.Abs(l.Compressed.Second-l.Before.Second) > 1e-15 {
		t.Fatal("initial node moments")
	}
	// A product reconstruction would erase this visibly correlated edge law.
	product := true
	for i, a := range m.solver.Mass {
		for j, b := range m.solver.Mass {
			if math.Abs(m.solver.Edge[i*4+j]-float64(r.OutDegree)*a*b) > 1e-8 {
				product = false
			}
		}
	}
	if product {
		t.Fatal("initial E replaced by product")
	}
}

func TestMovingWorkersRepeatExactState(t *testing.T) {
	for _, d := range []string{"hk", "deffuant"} {
		for _, rec := range []string{"random", "opinion_random", "structure_random_l0"} {
			r := movingRequest(d, rec)
			r.Steps = 5
			t.Setenv("MOMENT_TRANSPORT_WORKERS", "1")
			t.Setenv("MOMENT_COMPRESSION_WORKERS", "1")
			ref, e := newMovingRuntime(r, nil)
			if e != nil {
				t.Fatal(e)
			}
			var xs, ms, es, ts [][]float64
			var ls []MovingLedger
			for k := 1; k <= 5; k++ {
				if e = ref.advance(k, nil); e != nil {
					t.Fatal(e)
				}
				xs = append(xs, append([]float64(nil), ref.solver.X...))
				ms = append(ms, append([]float64(nil), ref.solver.Mass...))
				es = append(es, append([]float64(nil), ref.solver.Edge...))
				ts = append(ts, append([]float64(nil), ref.solver.LastTransition.Dense...))
				ls = append(ls, exportMovingLedger(ref.solver.LastLedger))
			}
			for _, workers := range []string{"2", "4"} {
				for repeat := 0; repeat < 2; repeat++ {
					t.Setenv("MOMENT_TRANSPORT_WORKERS", workers)
					t.Setenv("MOMENT_COMPRESSION_WORKERS", workers)
					got, e := newMovingRuntime(r, nil)
					if e != nil {
						t.Fatal(e)
					}
					for k := 1; k <= 5; k++ {
						if e = got.advance(k, nil); e != nil {
							t.Fatal(e)
						}
						bitsEqual(t, got.solver.X, xs[k-1], "worker X")
						bitsEqual(t, got.solver.Mass, ms[k-1], "worker mass")
						bitsEqual(t, got.solver.Edge, es[k-1], "worker edge")
						bitsEqual(t, got.solver.LastTransition.Dense, ts[k-1], "worker transition")
						if !reflect.DeepEqual(exportMovingLedger(got.solver.LastLedger), ls[k-1]) {
							t.Fatal("worker ledger")
						}
					}
				}
			}
		}
	}
}
func TestMovingStoppingDetectsMotionAndIncludesEndpoint(t *testing.T) {
	r := movingRequest("deffuant", "random")
	r.Stopping = StoppingConfig{Mode: "state", CheckEvery: 1, PatienceSteps: 1, StateL1Tolerance: 0}
	r.Steps = 8
	r.RecordEvery = 3
	moving, err := Run(r)
	if err != nil {
		t.Fatal(err)
	}
	if moving.Diagnostics.Converged {
		t.Fatal("nonstationary GL2 state stopped")
	}
	x, w := []float64{0}, []float64{1}
	e := []float64{4}
	px, _ := protocol.EncodeFloat64(x, 1)
	pw, _ := protocol.EncodeFloat64(w, 1)
	pe, _ := protocol.EncodeFloat64(e, 1, 1)
	r.Initial.Type = "atoms"
	r.Initial.Positions = &px
	r.Initial.Masses = &pw
	r.Initial.Edge = &pe
	out, err := Run(r)
	if err != nil {
		t.Fatal(err)
	}
	if !out.Diagnostics.Converged || out.Diagnostics.ExecutedSteps != 2 || out.Diagnostics.StopReason != "converged_state" {
		t.Fatalf("bad stop: %+v", out.Diagnostics)
	}
	times := array(t, out.Series.Time)
	if len(times) != 2 || times[1] != 2*r.Dt {
		t.Fatal("early endpoint missing")
	}
}
func TestMovingPhysicalDomainAndRandomMixture(t *testing.T) {
	r := movingRequest("deffuant", "opinion_random")
	r.Initial.OpinionMin = 3
	r.Initial.OpinionMax = 7
	r.Dynamics.Tolerance = .8
	r.Recommender.OpinionTolerance = .8
	r.Recommender.RandomRatio = .25
	x, w := []float64{3.2, 3.6, 4, 5.7, 6.8}, []float64{.1, .2, .3, .2, .2}
	p, e := protocol.EncodeNodeEdgeProjection(w, []float64{.4, 0, 0, 0, 0, 0, .8, 0, 0, 0, 0, 0, 1.2, 0, 0, 0, 0, 0, .8, 0, 0, 0, 0, 0, .8}, 5)
	if e != nil {
		t.Fatal(e)
	}
	px, _ := protocol.EncodeFloat64(x, 5)
	p.Positions = &px
	m, e := newMovingRuntime(r, &p)
	if e != nil {
		t.Fatal(e)
	}
	bitsEqual(t, m.axis[:5], x, "physical domain inputs")
	frozen, e := InspectFrozenState(r, &p)
	if e != nil {
		t.Fatal(e)
	}
	weighted, total := make([]float64, 5), 0.0
	for j, y := range x {
		weighted[j] = w[j] * math.Pow(math.Max(1-math.Abs(y-x[0])/r.Recommender.OpinionTolerance, 0), r.Recommender.Steepness)
		total += weighted[j]
	}
	for j, y := range x {
		want := .75*weighted[j]/total + .25*w[j]
		if math.Abs(frozen.RecommendationKernel[j]-want) > 2e-16 {
			t.Fatal("random mixture kernel")
		}
		wantAccept := 0.0
		if math.Abs(y-x[0]) <= r.Dynamics.Tolerance {
			wantAccept = 1
		}
		if frozen.Concordance[j] != wantAccept {
			t.Fatal("physical confidence predicate")
		}
	}
	for k := 1; k <= 4; k++ {
		if e = m.advance(k, nil); e != nil {
			t.Fatal(e)
		}
		for _, v := range m.axis {
			if v < 3 || v > 7 {
				t.Fatal("domain clipping")
			}
		}
	}
}

func TestMovingDuplicateAtomicPositionsMergeJointEdges(t *testing.T) {
	r := movingRequest("hk", "structure_random_l0")
	x, w := []float64{-.2, -.2, .3}, []float64{.2, .3, .5}
	edge := []float64{.1, .3, .4, .6, .1, .5, .2, 1.5, .3}
	p, e := protocol.EncodeNodeEdgeProjection(w, edge, 3)
	if e != nil {
		t.Fatal(e)
	}
	px, _ := protocol.EncodeFloat64(x, 3)
	p.Positions = &px
	m, e := newMovingRuntime(r, &p)
	if e != nil {
		t.Fatal(e)
	}
	if m.solver.Mass[0] != .5 || m.solver.Mass[1] != 0 || m.solver.Edge[0]+m.solver.Edge[1]+m.solver.Edge[14]+m.solver.Edge[15] != edge[0]+edge[1]+edge[3]+edge[4] {
		t.Fatal("duplicates did not receive a common endpoint aggregation")
	}
	active := 0
	for _, v := range m.solver.Mass {
		if v > 0 {
			active++
		}
	}
	if active != 2 {
		t.Fatal("duplicate positions retained hidden classes")
	}
}
func TestMovingTinyPositiveConditionalPotential(t *testing.T) {
	r := movingRequest("deffuant", "random")
	r.Dynamics.Influence = 0
	r.Dynamics.RewiringRate = 0
	r.Steps = 1
	r.RecordEvery = 1
	x, w := []float64{-.6, .2}, []float64{1, 1e-20}
	edge := []float64{4, 0, 4e-20, 0}
	px, _ := protocol.EncodeFloat64(x, 2)
	pw, _ := protocol.EncodeFloat64(w, 2)
	pe, _ := protocol.EncodeFloat64(edge, 2, 2)
	r.Initial.Type = "atoms"
	r.Initial.Positions = &px
	r.Initial.Masses = &pw
	r.Initial.Edge = &pe
	steps, _ := protocol.EncodeFloat64([]float64{0}, 1)
	r.Snapshots = SnapshotsConfig{RecordSteps: steps, EdgePotential: true, FinalEdgePotential: true}
	out, e := Run(r)
	if e != nil {
		t.Fatal(e)
	}
	ep := array(t, out.Snapshots.NativeEdgePotential)
	want := .5 * r.Dynamics.Tolerance * r.Dynamics.Tolerance
	if math.IsNaN(ep[1]) || math.Abs(ep[1]-want) > 1e-16 {
		t.Fatalf("tiny positive row conditional potential %g, want %g", ep[1], want)
	}
}

func TestMovingInspectionUsesCurrentStructureAndPreservesCounters(t *testing.T) {
	r := movingRequest("hk", "structure_random_l0")
	m, e := newMovingRuntime(r, nil)
	if e != nil {
		t.Fatal(e)
	}
	if e = m.advance(1, nil); e != nil {
		t.Fatal(e)
	}
	got, e := m.solver.Inspect()
	if e != nil {
		t.Fatal(e)
	}
	cfg := m.solver.Config
	cfg.InitialPositions = append([]float64(nil), m.solver.X...)
	cfg.InitialMasses = append([]float64(nil), m.solver.Mass...)
	cfg.InitialEdges = append([]float64(nil), m.solver.Edge...)
	fresh, e := movingmoment.NewSolver(cfg)
	if e != nil {
		t.Fatal(e)
	}
	want, e := fresh.Inspect()
	if e != nil {
		t.Fatal(e)
	}
	bitsEqual(t, got.Recommendation, want.Recommendation, "current structure inspect")
	bitsEqual(t, got.Mean, want.Mean, "current structure drift")
	bitsEqual(t, got.Rewired, want.Rewired, "current structure rewired")
	// A valid absolute-tolerance tiny source may use the zero-row fallback.
	tiny := movingRequest("deffuant", "random")
	tiny.Dynamics.Influence = 0
	tiny.Dynamics.RewiringRate = 0
	tiny.Steps = 1
	tiny.RecordEvery = 1
	px, _ := protocol.EncodeFloat64([]float64{-.6, .2}, 2)
	pw, _ := protocol.EncodeFloat64([]float64{1, 1e-20}, 2)
	pe, _ := protocol.EncodeFloat64([]float64{4, 0, 0, 0}, 2, 2)
	tiny.Initial.Type = "atoms"
	tiny.Initial.Positions = &px
	tiny.Initial.Masses = &pw
	tiny.Initial.Edge = &pe
	plain, e := Run(tiny)
	if e != nil {
		t.Fatal(e)
	}
	steps, _ := protocol.EncodeFloat64([]float64{0, 1}, 2)
	tiny.Snapshots = SnapshotsConfig{RecordSteps: steps, Velocity: true, RewiringFlux: true}
	observed, e := Run(tiny)
	if e != nil {
		t.Fatal(e)
	}
	if plain.Diagnostics.Moving.ProbabilityUnderflows != observed.Diagnostics.Moving.ProbabilityUnderflows {
		t.Fatal("read-only snapshot changed scientific counter")
	}
}
func TestMovingNativeLedgerAndBudget(t *testing.T) {
	r := movingRequest("deffuant", "random")
	steps, _ := protocol.EncodeFloat64([]float64{0, 2, 4}, 3)
	r.Snapshots = SnapshotsConfig{RecordSteps: steps, Rho: true, Edge: true}
	out, e := Run(r)
	if e != nil {
		t.Fatal(e)
	}
	if len(out.Snapshots.MovingLedgers) != 3 {
		t.Fatal("missing sampled ledgers")
	}
	bitsEqual(t, array(t, out.Snapshots.MovingLedgerSteps), []float64{0, 2, 4}, "ledger steps")
	if out.Snapshots.MovingLedgers[0].Before.Mass != 0 || out.Snapshots.MovingLedgers[1].Before.Mass < .99 {
		t.Fatal("initial vs last-step ledger semantics")
	}
	if !reflect.DeepEqual(out.Snapshots.MovingLedgers[2], out.Diagnostics.Moving.LastStepLedger) {
		t.Fatal("last sampled ledger")
	}
	// A long native E history exceeds the public 512 MiB budget even when its
	// B-grid pushforward alone would fit. Count the two representations once.
	r.OpinionBins = 120
	r.Steps = 2000
	if e = r.validateMovingWorkingSet(1000, 0, false); e == nil {
		t.Fatal("underbudgeted native snapshot history")
	}
	r.Snapshots = SnapshotsConfig{RecordSteps: r.Initial.Probabilities}
	if e = r.validateMovingWorkingSet(0, 10000, false); e == nil {
		t.Fatal("underbudgeted over-capacity atomic initial state")
	}
	r.Steps = 100000000
	r.RecordEvery = 1
	if e = r.validateMovingWorkingSet(0, 0, false); e == nil {
		t.Fatal("underbudgeted scalar history")
	}
	r.Observables = ObservablesConfig{}
	if e = r.validateMovingWorkingSet(0, 0, true); e == nil {
		t.Fatal("underbudgeted trace frame metadata")
	}
}

func TestMovingLazyGeometryMatchesEagerObservations(t *testing.T) {
	for _, d := range []string{"hk", "deffuant"} {
		for _, path := range []bool{false, true} {
			for _, cadence := range []int{1, 3, 20} {
				r := movingRequest(d, "structure_random_l0")
				r.Observables.Pathway = path
				r.RecordEvery = cadence
				r.Steps = 7
				lazy, e := newMovingRuntime(r, nil)
				if e != nil {
					t.Fatal(e)
				}
				eager, e := newMovingRuntime(r, nil)
				if e != nil {
					t.Fatal(e)
				}
				lazy.record(0)
				eager.refreshMeasureGeometry()
				eager.measure.Record(0, eager.solver.Mass, eager.solver.Edge)
				for k := 1; k <= r.Steps; k++ {
					if e = lazy.advance(k, nil); e != nil {
						t.Fatal(e)
					}
					if e = eager.advance(k, nil); e != nil {
						t.Fatal(e)
					}
					// Reproduce the previous implementation's eager rebuild even on
					// steps with no scalar record and no pathway observation.
					eager.measure.UpdateGeometry(eager.axis)
					eager.measureGeometryDirty = false
					if path && lazy.measureGeometryDirty {
						t.Fatal("pathway geometry became stale")
					}
					if !path && !lazy.measureGeometryDirty {
						t.Fatal("unrecorded geometry was rebuilt eagerly")
					}
					bitsEqual(t, lazy.axis, lazy.solver.X, "actual axis is current independently of statistics")
					bitsEqual(t, lazy.solver.Mass, eager.solver.Mass, "lazy node evolution")
					bitsEqual(t, lazy.solver.Edge, eager.solver.Edge, "lazy edge evolution")
					if k%cadence == 0 || k == r.Steps {
						lazy.record(k)
						eager.measure.Record(float64(k)*r.Dt, eager.solver.Mass, eager.solver.Edge)
					}
				}
				a, b := lazy.measure.Outcome(), eager.measure.Outcome()
				for _, series := range []struct {
					name string
					a, b []float64
				}{{"time", a.Time, b.Time}, {"polarization", a.Polarization, b.Polarization}, {"subjective", a.Subjective, b.Subjective}, {"homophily", a.Homophily, b.Homophily}, {"homophily_raw", a.HomophilyRaw, b.HomophilyRaw}, {"node_energy", a.NodeEnergy, b.NodeEnergy}, {"edge_energy", a.EdgeEnergy, b.EdgeEnergy}} {
					bitsEqual(t, series.a, series.b, "eager/lazy "+series.name)
				}
				bitsEqual(t, []float64{a.Pathway, a.PolarizationPass.Time, a.HomophilyPass.Time}, []float64{b.Pathway, b.PolarizationPass.Time, b.HomophilyPass.Time}, "pathway/passage")
				if a.HasPathway != b.HasPathway || a.PolarizationPass.Reached != b.PolarizationPass.Reached || a.HomophilyPass.Reached != b.HomophilyPass.Reached {
					t.Fatal("lazy passage flags")
				}
			}
		}
	}
}
