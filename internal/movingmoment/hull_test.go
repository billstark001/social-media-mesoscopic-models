package movingmoment

import (
	"math"
	"testing"
)

func TestHullRuleRetainsRawEnvelopeAndMoments(t *testing.T) {
	mass := []float64{.1, .1, .8}
	in := []IncomingAtom{{0, 0, 1}, {1, .2, 1}, {2, .4, 1}}
	old, err := CompressBin(0, 1, mass, in)
	if err != nil {
		t.Fatal(err)
	}
	if old.Positions[1] <= .4 {
		t.Fatal("control no longer demonstrates cell-bound overshoot")
	}
	got, err := CompressBinHull(0, 1, mass, in)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range got.Positions {
		if x < 0 || x > .4 {
			t.Fatalf("raw envelope lost: %v", got.Positions)
		}
	}
	for _, v := range got.NodeMomentResidual {
		if math.Abs(v) > 3e-16 {
			t.Fatalf("moment error: %v", got.NodeMomentResidual)
		}
	}
}

func TestHullRuleRoundedEndpointMean(t *testing.T) {
	// The rounded mean is .5, but the exact positive cloud has a nonzero
	// variance. Absolute-position rounding, not h*h alone, sets feasibility.
	mass := []float64{1, 1e-20, 1e-30}
	in := []IncomingAtom{{0, .5, 1}, {1, .50001, 1}, {2, .50002, 1}}
	got, err := CompressBinHull(.49, .51, mass, in)
	if err != nil {
		t.Fatal(err)
	}
	if got.Mean != .5 || got.Variance <= 0 {
		t.Fatal("rounded-endpoint control invalid")
	}
	for _, x := range got.Positions {
		if x < .5 || x > .50002 {
			t.Fatalf("raw envelope lost: %v", got.Positions)
		}
	}
	if len(got.Entries) < 3 {
		t.Fatal("positive source probability discarded")
	}
	if math.Abs(got.NodeMomentResidual[2]) > 1e-28 {
		t.Fatal("unaccounted moment loss")
	}
}
