package kinetic

import (
	"encoding/json"
	"math"
	"reflect"
	"smp-meso/protocol"
	"testing"
)

func TestMovingIndependentCompressionIdentities(t *testing.T) {
	for _, version := range []string{"moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1"} {
		for _, dynamics := range []string{"hk", "deffuant"} {
			r := movingRequest(dynamics, "opinion_random")
			r.Moving = &MovingConfig{RepresentationVersion: version}
			payload, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := DecodeRequest(payload)
			if err != nil {
				t.Fatal(err)
			}
			got, err := Run(decoded)
			if err != nil {
				t.Fatalf("%s/%s: %v", version, dynamics, err)
			}
			if got.Diagnostics.Moving.RepresentationVersion != version {
				t.Fatal("lost scientific identity")
			}
			if got.Diagnostics.MaxNodeMassResidual > 1e-12 || got.Diagnostics.MaxFixedDegreeResidual > 1e-10 {
				t.Fatal("conservation")
			}
		}
	}
}

func TestMovingVersionIdentityIsExact(t *testing.T) {
	r := movingRequest("deffuant", "opinion_random")
	r.Moving = &MovingConfig{RepresentationVersion: "MOVING_MOMENT_HULL_V1"}
	if err := r.Validate(); err == nil {
		t.Fatal("normalized representation can claim a different algorithm")
	}
}

func TestMovingHullControlsBoundDDWholeEnvelope(t *testing.T) {
	for _, bounds := range []string{"incoming_hull", "linear_hull"} {
		r := movingRequest("deffuant", "opinion_random")
		r.OpinionBins = 3
		m, err := newMovingRuntime(r, nil)
		if err != nil {
			t.Fatal(err)
		}
		m.solver.Config.CompressionBounds = bounds
		lower, upper := math.Inf(1), math.Inf(-1)
		for i, w := range m.solver.Mass {
			if w > 0 {
				lower = math.Min(lower, m.solver.X[i])
				upper = math.Max(upper, m.solver.X[i])
			}
		}
		for step := 1; step <= 20; step++ {
			if err := m.advance(step, nil); err != nil {
				t.Fatal(err)
			}
			for i, w := range m.solver.Mass {
				if w > 0 && (m.solver.X[i] < lower || m.solver.X[i] > upper) {
					t.Fatalf("%s expands DD envelope", bounds)
				}
			}
		}
	}
}

func TestMovingCompressionControlWorkersRepeat(t *testing.T) {
	for _, version := range []string{"moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1"} {
		for _, dynamics := range []string{"hk", "deffuant"} {
			r := movingRequest(dynamics, "opinion_random")
			r.Moving = &MovingConfig{RepresentationVersion: version}
			r.Snapshots.FinalRho, r.Snapshots.FinalEdge = true, true
			var reference *Result
			for _, workers := range []string{"1", "2", "4"} {
				t.Setenv("MOMENT_TRANSPORT_WORKERS", workers)
				t.Setenv("MOMENT_COMPRESSION_WORKERS", workers)
				out, err := Run(r)
				if err != nil {
					t.Fatal(err)
				}
				if reference == nil {
					reference = &out
					continue
				}
				if !reflect.DeepEqual(out.Snapshots, reference.Snapshots) || !reflect.DeepEqual(out.Diagnostics.Moving, reference.Diagnostics.Moving) {
					t.Fatalf("%s/%s worker %s differs", version, dynamics, workers)
				}
			}
		}
	}
}

func TestMovingCompressionControlsOverCapacityInitialState(t *testing.T) {
	x := []float64{-.9, -.8, -.7, .2, .3, .4}
	w := []float64{.1, .2, .2, .1, .2, .2}
	edge := make([]float64, 36)
	r := movingRequest("deffuant", "random")
	r.OpinionBins = 2
	for i, m := range w {
		edge[i*6+(i+1)%6] = float64(r.OutDegree) * m
	}
	p, err := protocol.EncodeNodeEdgeProjection(w, edge, 6)
	if err != nil {
		t.Fatal(err)
	}
	px, _ := protocol.EncodeFloat64(x, 6)
	p.Positions = &px
	for _, version := range []string{"moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1"} {
		r.Moving = &MovingConfig{RepresentationVersion: version}
		m, err := newMovingRuntime(r, &p)
		if err != nil {
			t.Fatal(err)
		}
		ledger := m.initialCompression
		if ledger == nil {
			t.Fatal("lost initial compression ledger")
		}
		if math.Abs(ledger.Compressed.First-ledger.Before.First) > 1e-15 {
			t.Fatal("initial M1")
		}
		secondError := ledger.Compressed.Second - ledger.Before.Second
		if version == "moving_linear_hull_v1" {
			if secondError <= 1e-5 {
				t.Fatal("linear control silently claims M2 preservation")
			}
		} else if math.Abs(secondError) > 1e-15 {
			t.Fatal("initial M2")
		}
		if err := m.advance(1, nil); err != nil {
			t.Fatal(err)
		}
	}
}
