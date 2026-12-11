package kinetic

import (
	"reflect"
	"smp-meso/protocol"
	"testing"
)

func TestMovingSnapshotSelectionKeepsOwnedScientificArrays(t *testing.T) {
	steps, _ := protocol.EncodeFloat64([]float64{0, 1, 2}, 3)
	for _, version := range []string{"moving_moment_v1", "moving_moment_hull_v1", "moving_linear_hull_v1", "moving_moment_source_v1"} {
		r := movingRequest("deffuant", "random")
		r.OpinionBins, r.Steps, r.RecordEvery = 3, 2, 1
		r.Moving = &MovingConfig{RepresentationVersion: version}
		r.Snapshots = SnapshotsConfig{RecordSteps: steps, Rho: true, Edge: true, Velocity: true, RewiringFlux: true, NodePotential: true, EdgePotential: true, FinalRho: true, FinalEdge: true, FinalNodePotential: true, FinalEdgePotential: true}
		full, err := Run(r)
		if err != nil {
			t.Fatal(err)
		}
		for _, selection := range []struct {
			name     string
			flags    SnapshotsConfig
			required func(*SnapshotSeries) *protocol.EncodedArray
		}{
			{"rho", SnapshotsConfig{Rho: true, FinalRho: true}, func(s *SnapshotSeries) *protocol.EncodedArray { return s.Rho }},
			{"edge", SnapshotsConfig{Edge: true, FinalEdge: true}, func(s *SnapshotSeries) *protocol.EncodedArray { return s.Edge }},
			{"velocity", SnapshotsConfig{Velocity: true}, func(s *SnapshotSeries) *protocol.EncodedArray { return s.Velocity }},
			{"flux", SnapshotsConfig{RewiringFlux: true}, func(s *SnapshotSeries) *protocol.EncodedArray { return s.RewiringFlux }},
			{"potentials", SnapshotsConfig{NodePotential: true, EdgePotential: true}, func(s *SnapshotSeries) *protocol.EncodedArray { return s.EdgePotential }},
			{"final_potentials", SnapshotsConfig{Rho: true, FinalNodePotential: true, FinalEdgePotential: true}, func(s *SnapshotSeries) *protocol.EncodedArray { return s.FinalEdgePotential }},
		} {
			t.Run(version+"/"+selection.name, func(t *testing.T) {
				r.Snapshots = selection.flags
				r.Snapshots.RecordSteps = steps
				got, err := Run(r)
				if err != nil {
					t.Fatal(err)
				}
				if selection.required(got.Snapshots) == nil {
					t.Fatal("requested observation missing")
				}
				if !reflect.DeepEqual(got.Series, full.Series) {
					t.Fatal("snapshot selection changed scalar evolution")
				}
				// Every retained field must still be an owned copy of the same
				// scientific history, including after final scratch is reused.
				gv, fv := reflect.ValueOf(*got.Snapshots), reflect.ValueOf(*full.Snapshots)
				for i := 0; i < gv.NumField(); i++ {
					if gv.Field(i).Type() != reflect.TypeOf((*protocol.EncodedArray)(nil)) || gv.Field(i).IsNil() {
						continue
					}
					ga := gv.Field(i).Interface().(*protocol.EncodedArray)
					fa := fv.Field(i).Interface().(*protocol.EncodedArray)
					bitsEqual(t, array(t, ga), array(t, fa), gv.Type().Field(i).Name)
				}
				if selection.name == "rho" && (got.Snapshots.Edge != nil || got.Snapshots.NativeEdge != nil) {
					t.Fatal("rho-only snapshots exported unrequested edge histories")
				}
			})
		}
	}
}
