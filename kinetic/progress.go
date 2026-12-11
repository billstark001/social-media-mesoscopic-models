package kinetic

import (
	"smp-meso/protocol"
	"time"
)

type progressReporter struct {
	requestID            string
	totalSteps, interval int
	started              time.Time
	callback             protocol.ProgressFunc
}

func newProgressReporter(request RunRequest, interval int, started time.Time, callback protocol.ProgressFunc) progressReporter {
	return progressReporter{request.RequestID, request.Steps, interval, started, callback}
}

func (p progressReporter) Send(event protocol.ProgressEvent) {
	if p.callback == nil {
		return
	}
	event.RequestID = p.requestID
	event.Solver = "kinetic"
	event.TotalSteps = p.totalSteps
	event.ElapsedSeconds = time.Since(p.started).Seconds()
	p.callback(event)
}

func (p progressReporter) Heartbeat(step int) {
	if p.interval > 0 && step%p.interval == 0 {
		p.Send(protocol.ProgressEvent{Event: "step_heartbeat", Step: step})
	}
}
