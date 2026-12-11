package stopcontrol

import "testing"

func TestModeUsesBothEnergyChannels(t *testing.T) {
	for _, test := range []struct {
		mode string
		want bool
	}{
		{"state", true}, {"energy", false},
		{"state_and_energy", false}, {"state_or_energy", true},
	} {
		t.Run(test.mode, func(t *testing.T) {
			control := New(Config{Mode: test.mode, CheckEvery: 2, PatienceSteps: 2,
				StateTolerance: .1, EnergyAbsoluteTolerance: .01, EnergyRelativeTolerance: .1})
			decision := control.Evaluate(2, 2, Sample{
				StateRate: .05, NodeEnergyRate: .2, EdgeEnergyRate: .5,
				PreviousNodeEnergy: 2, NodeEnergy: 1, PreviousEdgeEnergy: 1, EdgeEnergy: 1,
			})
			if decision.Stop != test.want || decision.Reason != "converged_"+test.mode {
				t.Fatalf("decision=%+v, stop want %v", decision, test.want)
			}
		})
	}
}

func TestMinimumAndUnstableCheckpointsResetPatience(t *testing.T) {
	control := New(Config{Mode: "state", CheckEvery: 2, MinimumSteps: 3,
		PatienceSteps: 3, StateTolerance: .1})
	if control.Due(0) || control.Due(1) || !control.Due(2) {
		t.Fatal("checkpoint schedule changed")
	}
	for _, checkpoint := range []struct {
		step   int
		rate   float64
		stable int
		stop   bool
	}{
		{2, 0, 0, false}, {4, 0, 2, false},
		{6, 1, 0, false}, {8, 0, 2, false}, {10, 0, 4, true},
	} {
		decision := control.Evaluate(checkpoint.step, 2, Sample{StateRate: checkpoint.rate})
		if decision.Stop != checkpoint.stop || decision.StableSteps != checkpoint.stable {
			t.Fatalf("step %d: %+v", checkpoint.step, decision)
		}
	}
}
