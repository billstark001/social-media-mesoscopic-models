package kinetic

import "fmt"

// recordSchedule keeps scalar cadence separate from requested state snapshots.
// Ordinary runs do not add scalar records at requested snapshot steps.
type recordSchedule struct {
	every, maximum int
	snapshots      map[int]bool
}

func newRecordSchedule(every, maximum int, snapshots []int) recordSchedule {
	s := recordSchedule{every: every, maximum: maximum, snapshots: make(map[int]bool, len(snapshots))}
	for _, step := range snapshots {
		s.snapshots[step] = true
	}
	return s
}

func (s recordSchedule) Regular(step int) bool {
	return step == 0 || step%s.every == 0 || step == s.maximum
}

func (s recordSchedule) TraceRecord(step int, stopped bool) bool {
	return s.Regular(step) || s.snapshots[step] || stopped
}

func (s recordSchedule) StateSnapshot(step int, stopped bool) bool {
	return s.snapshots[step] || step == s.maximum || stopped
}

func validateSnapshotSteps(steps []int, maximum int) error {
	for i, step := range steps {
		if step < 0 || step > maximum || (i > 0 && step <= steps[i-1]) {
			return fmt.Errorf("snapshot steps must increase within [0,steps]")
		}
	}
	return nil
}

// snapshotSchedule advances only after its collector successfully stores a state.
type snapshotSchedule struct {
	steps []int
	next  int
}

func (s *snapshotSchedule) Wants(step int) bool {
	return s.next < len(s.steps) && s.steps[s.next] == step
}
