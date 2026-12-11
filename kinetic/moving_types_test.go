package kinetic

import (
	"encoding/json"
	"reflect"
	"smp-meso/internal/movingmoment"
	"smp-meso/protocol"
	"strings"
	"testing"
)

func TestMovingPublicNamesNormalizeBeforeStrictEngine(t *testing.T) {
	for _, dynamics := range []string{"hk", "deffuant"} {
		for _, recommender := range []string{"random", "opinion_random", "structure_random_l0"} {
			r := movingRequest(dynamics, recommender)
			r.Steps = 1
			r.Snapshots.FinalRho, r.Snapshots.FinalEdge = true, true
			canonical, err := Run(r)
			if err != nil {
				t.Fatal(err)
			}
			r.Dynamics.Type = " " + strings.ToUpper(dynamics) + " "
			r.Dynamics.OpinionMethod = " MEASURE_MOVING "
			r.Recommender.Type = " " + strings.ToUpper(recommender) + " "
			r.ConfidenceMode, r.Initial.Type = " ACTUAL_SUPPORT ", " UNIFORM "
			payload, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := DecodeRequest(payload)
			if err != nil {
				t.Fatal(err)
			}
			normalized, err := Run(decoded)
			if err != nil {
				t.Fatalf("%s/%s: %v", dynamics, recommender, err)
			}
			bitsEqual(t, array(t, normalized.Snapshots.FinalNativePositions), array(t, canonical.Snapshots.FinalNativePositions), "normalized positions")
			bitsEqual(t, array(t, normalized.Snapshots.FinalNativeMasses), array(t, canonical.Snapshots.FinalNativeMasses), "normalized masses")
			bitsEqual(t, array(t, normalized.Snapshots.FinalNativeEdge), array(t, canonical.Snapshots.FinalNativeEdge), "normalized edges")
		}
	}
}

func TestMovingLedgerExportRetainsJSONAndOwnsEverySlice(t *testing.T) {
	var engine movingmoment.Ledger
	// Distinct nonzero values make this schema check detect forgotten fields,
	// including counters that ordinary scientific fixtures may leave at zero.
	next := 1
	var populate func(reflect.Value)
	populate = func(value reflect.Value) {
		switch value.Kind() {
		case reflect.Struct:
			for i := 0; i < value.NumField(); i++ {
				if value.Type().Field(i).IsExported() {
					populate(value.Field(i))
				}
			}
		case reflect.Slice:
			value.Set(reflect.MakeSlice(value.Type(), 2, 2))
			fallthrough
		case reflect.Array:
			for i := 0; i < value.Len(); i++ {
				populate(value.Index(i))
			}
		case reflect.Float64:
			value.SetFloat(float64(next) / 8)
			next++
		case reflect.Int:
			value.SetInt(int64(next))
			next++
		}
	}
	populate(reflect.ValueOf(&engine).Elem())
	exported := exportMovingLedger(engine)
	want, _ := json.Marshal(engine)
	got, _ := json.Marshal(exported)
	if string(got) != string(want) {
		t.Fatalf("ledger JSON changed\ngot  %s\nwant %s", got, want)
	}
	engine.PerBin[0].Positions[0] = -100
	engine.SourceExpectedFirst[0] = -100
	engine.SourceExpectedSecond[0] = -100
	engine.SourceProjectedFirst[0] = -100
	engine.SourceProjectedSecond[0] = -100
	got, _ = json.Marshal(exported)
	if string(got) != string(want) {
		t.Fatal("public ledger shares engine slices")
	}
	if reflect.TypeOf(exported.Before).PkgPath() != "smp-meso/kinetic" || reflect.TypeOf(exported.PerBin).Elem().PkgPath() != "smp-meso/kinetic" {
		t.Fatal("public ledger exposes an internal engine type")
	}
}

func TestMovingInitialAndLastLedgersStayOwnedAcrossResults(t *testing.T) {
	r := movingRequest("deffuant", "random")
	r.OpinionBins, r.Steps, r.RecordEvery = 2, 2, 1
	r.Moving = &MovingConfig{RepresentationVersion: "moving_moment_source_v1"}
	x := []float64{-.9, -.8, -.7, .5, .6, .8}
	mass := []float64{.1, .1, .2, .2, .1, .3}
	edge := make([]float64, 36)
	for i, w := range mass {
		edge[i*6+(i+1)%6] = float64(r.OutDegree) * w
	}
	projection, err := protocol.EncodeNodeEdgeProjection(mass, edge, 6)
	if err != nil {
		t.Fatal(err)
	}
	positions, _ := protocol.EncodeFloat64(x, 6)
	projection.Positions = &positions
	session, err := NewTraceSession(r, TraceOptions{PhysicalStep: r.Dt, InitialState: &projection, SnapshotSteps: []int{0, 1, 2}})
	if err != nil {
		t.Fatal(err)
	}
	if err := session.Continue(1); err != nil {
		t.Fatal(err)
	}
	previous := session.Result()
	before, _ := json.Marshal(previous.Diagnostics.Moving)
	if err := session.Continue(2); err != nil {
		t.Fatal(err)
	}
	after, _ := json.Marshal(previous.Diagnostics.Moving)
	if string(before) != string(after) {
		t.Fatal("continuation mutated earlier ledger diagnostics")
	}
	current := session.Result()
	want, _ := json.Marshal(current.Diagnostics.Moving)
	previous.Diagnostics.Moving.InitialCompressionLedger.SourceExpectedFirst[0] = -100
	previous.Diagnostics.Moving.InitialCompressionLedger.PerBin[0].Positions[0] = -100
	previous.Diagnostics.Moving.LastStepLedger.SourceProjectedSecond[0] = -100
	current.Diagnostics.Moving.InitialCompressionLedger.SourceExpectedFirst[0] = -200
	current.Diagnostics.Moving.LastStepLedger.SourceExpectedFirst[0] = -200
	fresh := session.Result()
	got, _ := json.Marshal(fresh.Diagnostics.Moving)
	if string(got) != string(want) {
		t.Fatal("a returned public ledger can mutate future results")
	}
}
