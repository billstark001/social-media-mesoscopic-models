package kinetic

import (
	"encoding/json"
	"math"
	"smp-meso/protocol"
	"testing"
)

func TestMovingFinalDiagnosticsAccumulateRewiringRoundoff(t *testing.T) {
	m0 := 0.2624666895238268
	x, m := []float64{0, .1, .8, .9}, []float64{m0, .3, .2, 1 - m0 - .5}
	n := len(m)
	edge := make([]float64, n*n)
	for i, w := range m {
		for j, target := range m {
			edge[i*n+j] = 15 * w * target
		}
	}
	clear(edge[:n])
	edge[0], edge[2], edge[3] = 15*m0, 2*math.SmallestNonzeroFloat64, 1e-26
	r := movingRequest("hk", "random")
	r.OpinionBins, r.OutDegree, r.RecommendationCount = 11, 15, 10
	r.Steps, r.RecordEvery = 2, 1
	r.Dynamics.Influence, r.Dynamics.RewiringRate, r.Dynamics.Tolerance = 0, .64, .4
	r.Initial.Type = "atoms"
	positions, _ := protocol.EncodeFloat64(x, n)
	masses, _ := protocol.EncodeFloat64(m, n)
	edges, _ := protocol.EncodeFloat64(edge, n, n)
	r.Initial.Positions, r.Initial.Masses, r.Initial.Edge = &positions, &masses, &edges
	r.Snapshots.FinalRho, r.Snapshots.FinalEdge = true, true
	out, err := Run(r)
	if err != nil {
		t.Fatal(err)
	}
	d := out.Diagnostics.Moving
	if d.RewiringRoundoff.Rows != 1 || d.LastStepLedger.RewiringRoundoff.Rows != 0 {
		t.Fatalf("final diagnostics lost the earlier correction: %+v", d.RewiringRoundoff)
	}
	encoded, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	var payload map[string]any
	if err = json.Unmarshal(encoded, &payload); err != nil {
		t.Fatal(err)
	}
	got := payload["diagnostics"].(map[string]any)["moving"].(map[string]any)["rewiring_roundoff"].(map[string]any)
	if got["rows"].(float64) != 1 || got["requested_mass"].(float64) <= 0 || got["applied_mass"].(float64) <= 0 {
		t.Fatal("cumulative repair ledger is missing from the public JSON protocol")
	}
}
