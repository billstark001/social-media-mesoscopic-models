package kinetic

import (
	"fmt"
	"math/rand/v2"
	"smp-meso/trajectory"
	"time"
)

type executionHooks struct {
	advance func(nextStep int) error
	observe func(step int) (bool, error)
}

// execution owns continuation, observation and failure history. Model state and
// the order of physical measurements remain in its callbacks.
type execution struct {
	cursor       *trajectory.Cursor[executionHooks, struct{}]
	advance      trajectory.Stepper[executionHooks, struct{}]
	observe      trajectory.Observer[executionHooks, struct{}]
	maximumSteps int
	elapsed      time.Duration
}

func newExecution(maximumSteps int, advance func(int) error, observe func(int) (bool, error)) (*execution, error) {
	hooks := &executionHooks{advance: advance, observe: observe}
	cursor, err := trajectory.New[executionHooks, struct{}](hooks, nil, 0)
	if err != nil {
		return nil, err
	}
	e := &execution{cursor: cursor, maximumSteps: maximumSteps}
	e.advance = func(hooks *executionHooks, _ *rand.Rand) (struct{}, error) {
		return struct{}{}, hooks.advance(e.cursor.Step() + 1)
	}
	e.observe = func(point trajectory.Point[executionHooks, struct{}]) (bool, error) {
		return point.State.observe(point.Step)
	}
	return e, nil
}

func (e *execution) Continue(lastStep int) error {
	if lastStep > e.maximumSteps {
		return fmt.Errorf("horizon exceeds configured maximum")
	}
	started := time.Now()
	err := e.cursor.Continue(lastStep, e.advance, e.observe)
	e.elapsed += time.Since(started)
	return err
}

func (e *execution) Step() int { return e.cursor.Step() }
