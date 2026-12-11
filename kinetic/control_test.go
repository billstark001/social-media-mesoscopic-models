package kinetic

import (
	"errors"
	"math"
	"reflect"
	"smp-meso/protocol"
	"testing"
)

func TestRunAndTraceKeepDistinctRecordsAtSnapshotsAndStopping(t *testing.T) {
	r := testRequest("hk", "measure", "random")
	r.Steps, r.RecordEvery = 8, 5
	r.Dynamics.Influence, r.Dynamics.RewiringRate, r.NoiseDiffusion = 0, 0, 0
	r.Stopping = StoppingConfig{Mode: "state", MinimumSteps: 3, CheckEvery: 2,
		PatienceSteps: 3, StateL1Tolerance: 1e-12}
	r.Snapshots.RecordSteps, _ = protocol.EncodeFloat64([]float64{0, 1, 3, 6, 8}, 5)
	r.Snapshots.Rho, r.Snapshots.Velocity = true, true
	var progress []protocol.ProgressEvent
	run, err := RunWithProgress(r, 2, func(event protocol.ProgressEvent) { progress = append(progress, event) })
	if err != nil {
		t.Fatal(err)
	}
	if run.Diagnostics.ExecutedSteps != 6 || run.Diagnostics.StableSteps != 4 || !run.Diagnostics.Converged {
		t.Fatalf("unexpected stop: %+v", run.Diagnostics)
	}
	times, _, _ := run.Series.Time.DecodeFloat64()
	if !reflect.DeepEqual(times, []float64{0, 5 * r.Dt, 6 * r.Dt}) {
		t.Fatalf("snapshot request changed scalar cadence: %v", times)
	}
	snapshotTimes, _, _ := run.Snapshots.Time.DecodeFloat64()
	if !reflect.DeepEqual(snapshotTimes, []float64{0, r.Dt, 3 * r.Dt, 6 * r.Dt}) {
		t.Fatalf("reached snapshots=%v", snapshotTimes)
	}
	var eventSteps []int
	for _, event := range progress {
		if event.RequestID != r.RequestID || event.Solver != "kinetic" || event.TotalSteps != r.Steps {
			t.Fatalf("progress lost request metadata: %+v", event)
		}
		eventSteps = append(eventSteps, event.Step)
	}
	if !reflect.DeepEqual(eventSteps, []int{0, 2, 4, 6, 6}) || progress[0].Event != "request_started" || progress[4].Event != "request_completed" {
		t.Fatalf("progress order=%v", progress)
	}
	session, err := NewTraceSession(r, TraceOptions{PhysicalStep: r.Dt, SnapshotSteps: []int{0, 1, 3, 6, 8}})
	if err != nil {
		t.Fatal(err)
	}
	for _, horizon := range []int{3, 3, 8, 8} {
		if err := session.Continue(horizon); err != nil {
			t.Fatal(err)
		}
	}
	trace := session.Result()
	var traceSteps []int
	for _, frame := range trace.Frames {
		traceSteps = append(traceSteps, frame.Step)
	}
	if !reflect.DeepEqual(traceSteps, []int{0, 1, 3, 5, 6}) || session.Step() != 6 {
		t.Fatalf("trace records or continuation changed: %v, step %d", traceSteps, session.Step())
	}
	last := trace.Frames[len(trace.Frames)-1]
	if len(last.Rho) != r.OpinionBins || len(last.Velocity) != r.OpinionBins {
		t.Fatal("stopped trace endpoint lost state fields")
	}
}

func TestStoppingMeasurementsAdvanceBeforeMinimumSteps(t *testing.T) {
	r := testRequest("hk", "measure", "random")
	r.Steps = 8
	r.Stopping = StoppingConfig{Mode: "state", MinimumSteps: 5, CheckEvery: 2,
		PatienceSteps: 5, StateL1Tolerance: 0}
	s, err := newProjectedState(r, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	plan := newStoppingPlan(r, s.grid.Axis, s)
	plan.check(2, s)
	s.Rho[0] += .04
	s.Rho[1] -= .04
	plan.check(3, s)
	if plan.previousStep != 2 {
		t.Fatal("non-checkpoint changed the measurement baseline")
	}
	status := plan.check(4, s)
	if math.Abs(status.stateL1Rate-.04) > 1e-14 || plan.previousStep != 4 || status.stableSteps != 0 {
		t.Fatalf("pre-minimum checkpoint history was lost: %+v, step %d", status, plan.previousStep)
	}
	status = plan.check(6, s)
	if status.stateL1Rate != 0 || status.stableSteps != 2 || plan.previousStep != 6 {
		t.Fatalf("checkpoint did not retain its last measured state: %+v", status)
	}
}

func TestExecutionDoesNotReplayFailedPhysicalStep(t *testing.T) {
	failure := errors.New("physical step failed")
	advances, observations := []int{}, []int{}
	execution, err := newExecution(4, func(next int) error {
		advances = append(advances, next)
		if next == 2 {
			return failure
		}
		return nil
	}, func(step int) (bool, error) {
		observations = append(observations, step)
		return false, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := execution.Continue(4); !errors.Is(err, failure) || err.Error() != "step 2: physical step failed" {
			t.Fatalf("step error changed: %v", err)
		}
	}
	if execution.Step() != 1 || !reflect.DeepEqual(advances, []int{1, 2}) || !reflect.DeepEqual(observations, []int{0, 1}) {
		t.Fatalf("failed step replayed: step=%d advance=%v observe=%v", execution.Step(), advances, observations)
	}
}
