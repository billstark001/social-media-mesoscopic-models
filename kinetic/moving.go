// Public integration of the positive moving-moment numerical representation.
package kinetic

import (
	"errors"
	"fmt"
	"math"
	"smp-meso/internal/movingmoment"
	"smp-meso/kinetic/statistics"
	"smp-meso/numerics"
	"smp-meso/protocol"
	"time"
)

func movingIdentity(r RunRequest) MovingConfig {
	c := MovingConfig{RepresentationVersion: "moving_moment_v1", SupportsPerBin: 2, HKClosure: "finite_count_gaussian", StructureMode: "histogram_l0"}
	if r.Moving != nil {
		if r.Moving.RepresentationVersion != "" {
			c.RepresentationVersion = r.Moving.RepresentationVersion
		}
		if r.Moving.SupportsPerBin != 0 {
			c.SupportsPerBin = r.Moving.SupportsPerBin
		}
		if r.Moving.HKClosure != "" {
			c.HKClosure = r.Moving.HKClosure
		}
		if r.Moving.StructureMode != "" {
			c.StructureMode = r.Moving.StructureMode
		}
	}
	return c
}

func (r RunRequest) validateMoving() error {
	moving := normalize(r.Dynamics.OpinionMethod) == "measure_moving"
	if !moving {
		if r.Moving != nil || r.Initial.Positions != nil || r.Initial.Masses != nil || r.Initial.Edge != nil {
			return errors.New("moving configuration and atomic initial arrays require measure_moving")
		}
		if normalize(r.ConfidenceMode) == "actual_support" {
			return errors.New("actual_support confidence requires measure_moving")
		}
		return nil
	}
	c := movingIdentity(r)
	validVersion := c.RepresentationVersion == "moving_moment_v1" || c.RepresentationVersion == "moving_moment_hull_v1" || c.RepresentationVersion == "moving_linear_hull_v1" || c.RepresentationVersion == "moving_moment_source_v1"
	if !validVersion || c.SupportsPerBin != 2 || c.HKClosure != "finite_count_gaussian" || c.StructureMode != "histogram_l0" {
		return errors.New("unsupported moving representation: require a supported moving version, two supports, finite_count_gaussian and histogram_l0")
	}
	if normalize(r.ConfidenceMode) != "actual_support" {
		return errors.New("measure_moving requires confidence_mode actual_support")
	}
	if r.NoiseDiffusion != 0 {
		return errors.New("measure_moving does not support background noise_diffusion")
	}
	if normalize(r.Recommender.Type) == "structure_random_l1" {
		return errors.New("measure_moving does not support Structure L1/wedge")
	}
	if normalize(r.Initial.Type) != "atoms" && (r.Initial.Positions != nil || r.Initial.Masses != nil || r.Initial.Edge != nil) {
		return errors.New("atomic initial arrays require initial.type atoms")
	}
	return nil
}

func decodeInitialAtoms(r RunRequest) ([]float64, []float64, []float64, error) {
	if r.Initial.Positions == nil || r.Initial.Masses == nil {
		return nil, nil, nil, errors.New("atoms initial state requires positions and masses")
	}
	x, shape, err := r.Initial.Positions.DecodeFloat64()
	if err != nil {
		return nil, nil, nil, fmt.Errorf("initial.positions: %w", err)
	}
	if len(shape) != 1 || len(x) < 1 {
		return nil, nil, nil, errors.New("initial.positions must have positive one-dimensional shape")
	}
	m, ms, err := r.Initial.Masses.DecodeFloat64()
	if err != nil {
		return nil, nil, nil, fmt.Errorf("initial.masses: %w", err)
	}
	if len(ms) != 1 || len(m) != len(x) {
		return nil, nil, nil, errors.New("initial masses/positions shape mismatch")
	}
	var e []float64
	if r.Initial.Edge != nil {
		var es []int
		e, es, err = r.Initial.Edge.DecodeFloat64()
		if err != nil {
			return nil, nil, nil, err
		}
		if len(es) != 2 || es[0] != len(x) || es[1] != len(x) {
			return nil, nil, nil, errors.New("initial.edge must match atomic support square")
		}
	}
	if err := validateAtomicState(x, m, e, r); err != nil {
		return nil, nil, nil, err
	}
	return x, m, e, nil
}

func validateAtomicState(x, m, e []float64, r RunRequest) error {
	n := len(m)
	if n < 1 || len(x) != n {
		return errors.New("atomic state dimensions")
	}
	square, err := numerics.CheckedProduct("atomic initialization", n, n)
	if err != nil {
		return err
	}
	if e != nil && len(e) != square {
		return errors.New("atomic state dimensions")
	}
	if err := r.MaxRequestWorkingSetBytes.CheckFloat64Budget("atomic initialization", square); err != nil {
		return err
	}
	total := 0.0
	for i, w := range m {
		if !isFiniteNonnegative(w) || math.IsNaN(x[i]) || math.IsInf(x[i], 0) || x[i] < r.Initial.OpinionMin || x[i] > r.Initial.OpinionMax {
			return fmt.Errorf("invalid atomic node %d", i)
		}
		total += w
		if e != nil {
			row := 0.0
			for j, v := range e[i*n : (i+1)*n] {
				if !isFiniteNonnegative(v) || (w == 0 && v > 0) || (m[j] == 0 && v > 0) {
					return fmt.Errorf("invalid atomic edge %d,%d", i, j)
				}
				row += v
			}
			if math.Abs(row-float64(r.OutDegree)*w) > 2e-9 {
				return fmt.Errorf("atomic fixed-degree residual at %d", i)
			}
		}
	}
	if math.Abs(total-1) > 2e-9 {
		return fmt.Errorf("atomic mass must sum to one, got %g", total)
	}
	return nil
}

type movingRuntime struct {
	measureGeometryDirty  bool
	request               RunRequest
	solver                *movingmoment.Solver
	measure               *statistics.Plan
	stopper               *movingmoment.StoppingPlan
	status                movingmoment.StoppingStatus
	axis, observationAxis []float64
	center, scale         float64
	initialCompression    *movingmoment.Ledger
	initialization        string
	projectionIndices     []int
}

func newMovingRuntime(r RunRequest, projection *protocol.NodeEdgeProjection) (*movingRuntime, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	scale := (r.Initial.OpinionMax - r.Initial.OpinionMin) / 2
	center := r.Initial.OpinionMin + scale
	q := r.Dt * r.Dynamics.RewiringRate
	cfg := movingmoment.Config{DomainMin: r.Initial.OpinionMin, DomainMax: r.Initial.OpinionMax, RewiringProbability: q, RandomRatio: r.Recommender.RandomRatio, Bins: r.OpinionBins, NormalQ: r.Resolution.OpinionQuadraturePoints, NormalRule: r.Resolution.OpinionQuadratureRule, Alpha: r.Dt * r.Dynamics.Influence, Epsilon: r.Dynamics.Tolerance, Degree: r.OutDegree, Recommendations: r.RecommendationCount, Recommender: normalize(r.Recommender.Type), Steepness: r.Recommender.Steepness, Support: r.Recommender.OpinionTolerance, Dynamics: normalize(r.Dynamics.Type), Packets: 2, StructureMode: "histogram_l0"}
	if movingIdentity(r).RepresentationVersion == "moving_moment_hull_v1" {
		cfg.CompressionBounds = "incoming_hull"
	} else if movingIdentity(r).RepresentationVersion == "moving_linear_hull_v1" {
		cfg.CompressionBounds = "linear_hull"
	} else if movingIdentity(r).RepresentationVersion == "moving_moment_source_v1" {
		cfg.CompressionBounds = "source_mean"
	}
	var x, m, e []float64
	var err error
	initialization := "uniform_cell_GL2_product_edge"
	if projection != nil {
		if projection.Positions != nil {
			var xs []int
			x, xs, err = projection.Positions.DecodeFloat64()
			if err != nil {
				return nil, err
			}
			if len(xs) != 1 {
				return nil, errors.New("atomic projection positions shape")
			}
			var ms []int
			m, ms, err = projection.Rho.DecodeFloat64()
			if err != nil {
				return nil, err
			}
			if len(ms) != 1 || len(m) != len(x) {
				return nil, errors.New("atomic projection rho shape")
			}
			var shape []int
			e, shape, err = projection.Edge.DecodeFloat64()
			if err != nil {
				return nil, err
			}
			if len(shape) != 2 || shape[0] != len(x) || shape[1] != len(x) {
				return nil, errors.New("atomic projection edge shape")
			}
			if err = validateAtomicState(x, m, e, r); err != nil {
				return nil, err
			}
			initialization = "explicit_atomic_node_edge_projection"
		} else {
			m, e, err = projection.Decode(r.OpinionBins)
			if err != nil {
				return nil, err
			}
			x = make([]float64, r.OpinionBins)
			for i := range x {
				x[i] = r.Initial.OpinionMin + (float64(i)+.5)*2*scale/float64(r.OpinionBins)
			}
			if err = validateAtomicState(x, m, e, r); err != nil {
				return nil, err
			}
			initialization = "fixed_cell_centers_node_edge_projection"
		}
	} else if normalize(r.Initial.Type) == "atoms" {
		x, m, e, err = decodeInitialAtoms(r)
		if err != nil {
			return nil, err
		}
		initialization = "explicit_atomic_product_edge"
		if e != nil {
			initialization = "explicit_atomic_node_edge"
		}
	} else {
		probabilities, err := r.initialProbabilities()
		if err != nil {
			return nil, err
		}
		n := 2 * r.OpinionBins
		x, m = make([]float64, n), make([]float64, n)
		h := 2 * scale / float64(r.OpinionBins)
		for b, w := range probabilities {
			c := r.Initial.OpinionMin + (float64(b)+.5)*h
			d := h / (2 * math.Sqrt(3))
			x[2*b], x[2*b+1] = c-d, c+d
			m[2*b], m[2*b+1] = w/2, w/2
		}
		if normalize(r.Initial.Type) == "uniform" {
			// Preserve the scientific baseline's exact reflected GL2 leaves
			// on the canonical domain, including odd B.
			hn := 2 / float64(r.OpinionBins)
			for i := 0; i < n/2; i++ {
				v := -1 + (float64(i/2)+.5)*hn - hn/(2*math.Sqrt(3))
				if i%2 == 1 {
					v = -1 + (float64(i/2)+.5)*hn + hn/(2*math.Sqrt(3))
				}
				x[i], x[n-1-i] = center+scale*v, center-scale*v
			}
		}
		if normalize(r.Initial.Type) == "categorical" {
			initialization = "categorical_cell_GL2_product_edge"
		}
	}
	if err = validateAtomicState(x, m, e, r); err != nil {
		return nil, err
	}
	snapshotSteps, err := r.snapshotSteps()
	if err != nil {
		return nil, err
	}
	if err = r.validateMovingWorkingSet(len(snapshotSteps), len(m), false); err != nil {
		return nil, err
	}
	var initialLedger *movingmoment.Ledger
	if len(m) > 2*r.OpinionBins {
		if e == nil {
			e = make([]float64, len(m)*len(m))
			for i, w := range m {
				for j, v := range m {
					e[i*len(m)+j] = float64(r.OutDegree) * w * v
				}
			}
		}
		var ledger movingmoment.Ledger
		x, m, e, ledger, err = movingmoment.CompressInitialDomainBounds(r.OpinionBins, r.Initial.OpinionMin, r.Initial.OpinionMax, x, m, e, cfg.CompressionBounds)
		if err != nil {
			return nil, fmt.Errorf("initial common compression: %w", err)
		}
		initialLedger = &ledger
		initialization += "_common_moment_compression"
	}
	cfg.InitialPositions, cfg.InitialMasses, cfg.InitialEdges = x, m, e
	s, err := movingmoment.NewSolver(cfg)
	if err != nil {
		return nil, err
	}
	checked := r
	checked.ConfidenceMode = "center"
	grid, err := newGrid(checked)
	if err != nil {
		return nil, err
	}
	measure := statisticsPlan(r, grid)
	stop, err := movingmoment.NewStoppingPlan(s, movingmoment.StoppingConfig{Mode: r.Stopping.Mode, MinimumSteps: r.Stopping.MinimumSteps, CheckEvery: r.Stopping.CheckEvery, PatienceSteps: r.Stopping.PatienceSteps, StateL1Tolerance: r.Stopping.StateL1Tolerance, EnergyAbsoluteTolerance: r.Stopping.EnergyAbsoluteTolerance, EnergyRelativeTolerance: r.Stopping.EnergyRelativeTolerance})
	if err != nil {
		return nil, err
	}
	out := &movingRuntime{request: r, solver: s, measure: measure, stopper: stop, center: 0, scale: 1, observationAxis: grid.Axis, initialCompression: initialLedger, initialization: initialization, status: movingmoment.StoppingStatus{Reason: "max_steps"}}
	out.updateGeometry()
	if r.Observables.Pathway {
		out.refreshMeasureGeometry()
	}
	measure.ObservePathway(s.Mass, s.Edge)
	return out, nil
}

func (m *movingRuntime) updateGeometry() {
	if len(m.axis) == len(m.solver.X) {
		unchanged := true
		for i, x := range m.solver.X {
			if math.Float64bits(x) != math.Float64bits(m.axis[i]) {
				unchanged = false
				break
			}
		}
		if unchanged {
			return
		}
	}
	m.axis = append(m.axis[:0], m.solver.X...)
	m.measureGeometryDirty = true
}

// Exact pair-distance geometry is an observation workspace. State, stopping,
// inspection and native exports retain the current actual axis independently.
func (m *movingRuntime) refreshMeasureGeometry() {
	if m.measureGeometryDirty {
		m.measure.UpdateGeometry(m.axis)
		m.measureGeometryDirty = false
	}
}
func (m *movingRuntime) record(step int) {
	m.refreshMeasureGeometry()
	m.measure.Record(float64(step)*m.request.Dt, m.solver.Mass, m.solver.Edge)
}
func (m *movingRuntime) advance(step int, onRewire func([]float64)) error {
	if err := m.solver.StepObserved(onRewire); err != nil {
		return err
	}
	m.updateGeometry()
	if m.request.Observables.Pathway {
		m.refreshMeasureGeometry()
	}
	m.measure.ObservePathway(m.solver.Mass, m.solver.Edge)
	m.status = m.stopper.Check(step, m.solver)
	return nil
}
func (m *movingRuntime) stopStatus() stoppingStatus {
	s := m.status
	reason := "max_steps"
	if s.Stop {
		reason = s.Reason
	}
	return stoppingStatus{stop: s.Stop, reason: reason, stateL1Rate: s.StateL1Rate, nodeEnergyRate: s.NodeEnergyRate * m.scale * m.scale, edgeEnergyRate: s.EdgeEnergyRate * m.scale * m.scale, stableSteps: s.StableSteps}
}
func (m *movingRuntime) diagnostics() *MovingDiagnostics {
	s := m.solver
	var initial *MovingLedger
	if m.initialCompression != nil {
		ledger := exportMovingLedger(*m.initialCompression)
		initial = &ledger
	}
	kernel := "finite_count_gaussian"
	if normalize(m.request.Dynamics.Type) == "deffuant" {
		kernel = "exact_finite_count_atomic_partner"
	}
	return &MovingDiagnostics{MovingConfig: movingIdentity(m.request), RewiringRoundoff: exportMovingRewiring(s.RewiringRoundoff), PhysicalBins: m.request.OpinionBins, NativeSupports: len(s.Mass), ActiveOpinionKernel: kernel, NormalQuadratureUsed: normalize(m.request.Dynamics.Type) == "hk", Initialization: m.initialization, InitialCompressionLedger: initial, LastStepLedger: exportMovingLedger(s.LastLedger), MaxNodeFirstResidual: s.MaxNodeFirstResidual * m.scale, MaxNodeSecondResidual: s.MaxNodeSecondResidual * m.scale * m.scale, ProbabilityUnderflows: s.ProbabilityUnderflows, WeightedProductUnderflows: s.WeightedProductUnderflows, ScaledWeightUnderflows: s.ScaledWeightUnderflows, ZeroNodeMassColumnsMerged: s.ZeroNodeMassColumnsMerged, ObservationReference: "fixed physical B-cell uniform reference; exact actual-support pair distances", Projection: "physical-cell mass pushforward; read-only; never fed back"}
}

// projectInto preserves native source order and writes only requested physical
// cell observations. Callers choose owned exports or retained scratch arrays.
func (m *movingRuntime) projectInto(rho, projectedEdge, edge []float64) {
	if rho == nil && projectedEdge == nil {
		return
	}
	b, n := m.request.OpinionBins, len(m.solver.Mass)
	clear(rho)
	clear(projectedEdge)
	if cap(m.projectionIndices) < n {
		m.projectionIndices = make([]int, n)
	}
	indices := m.projectionIndices[:n]
	for i, x := range m.solver.X {
		j := m.solver.BinForPosition(x)
		indices[i] = j
		if rho != nil {
			rho[j] += m.solver.Mass[i]
		}
	}
	if projectedEdge == nil {
		return
	}
	for i := 0; i < n; i++ {
		for j, v := range edge[i*n : (i+1)*n] {
			projectedEdge[indices[i]*b+indices[j]] += v
		}
	}
}

func runMoving(r RunRequest, interval int, progress protocol.ProgressFunc) (Result, error) {
	started := time.Now()
	m, err := newMovingRuntime(r, nil)
	if err != nil {
		return Result{}, err
	}
	collector, err := newMovingSnapshots(r)
	if err != nil {
		return Result{}, err
	}
	reporter := newProgressReporter(r, interval, started, progress)
	reporter.Send(protocol.ProgressEvent{Event: "request_started"})
	schedule := newRecordSchedule(r.RecordEvery, r.Steps, nil)
	m.record(0)
	recorded, executed := 1, 0
	if err = collector.record(0, m); err != nil {
		return Result{}, err
	}
	for step := 1; step <= r.Steps; step++ {
		if err = m.advance(step, nil); err != nil {
			return Result{}, fmt.Errorf("step %d: %w", step, err)
		}
		executed = step
		if schedule.Regular(step) || m.status.Stop {
			m.record(step)
			recorded++
		}
		if err = collector.record(step, m); err != nil {
			return Result{}, err
		}
		reporter.Heartbeat(step)
		if m.status.Stop {
			break
		}
	}
	dim := len(m.solver.X) + len(m.solver.Mass) + len(m.solver.Edge)
	out, err := resultFromOutcome(r, m.measure.Outcome(), dim, recorded, time.Since(started), m.solver.MaxMassResidual, m.solver.MaxDegreeResidual, executed, m.stopStatus())
	if err != nil {
		return Result{}, err
	}
	out.Diagnostics.Moving = m.diagnostics()
	out.Snapshots, err = collector.outcome(m)
	if err != nil {
		return Result{}, err
	}
	reporter.Send(protocol.ProgressEvent{Event: "request_completed", Step: executed, StateDimension: dim})
	return out, nil
}
