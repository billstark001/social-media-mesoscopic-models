package kinetic

import (
	"errors"
	"fmt"
	"os"
	"smp-meso/numerics"
	"strconv"
)

// This is independent of the old grid budget: native states, their B-cell
// observation pushforwards and per-snapshot last-step ledgers coexist.
func (r RunRequest) validateMovingWorkingSet(snapshotCount, initialCount int, trace bool) error {
	if r.RecordEvery < 1 || r.Steps < 1 {
		return errors.New("moving steps and record_every must be positive")
	}
	b := r.OpinionBins
	s, err := numerics.CheckedProduct("moving native supports", 2, b)
	if err != nil {
		return err
	}
	square, err := numerics.CheckedProduct("moving native matrix", s, s)
	if err != nil {
		return err
	}
	total := 0
	add := func(name string, factors ...int) error {
		n, e := numerics.CheckedProduct(name, factors...)
		if e != nil {
			return e
		}
		total, e = numerics.CheckedSum("moving working set", total, n)
		return e
	}
	if err = add("moving dense workspace", 20, square); err != nil {
		return err
	}
	// A full fixed-point replay owns physical E, T and sparse T rows, plus
	// independent ledger/state/normal-rule copies. It never borrows exports.
	if err = add("moving stationary matrix cache", 4, square); err != nil {
		return err
	}
	if err = add("moving stationary vectors and ledger", 24, s); err != nil {
		return err
	}
	if err = add("moving stationary normal rule", 2, r.Resolution.OpinionQuadraturePoints); err != nil {
		return err
	}
	if err = add("moving stationary scalar cache", 256); err != nil {
		return err
	}
	if err = add("moving transport reachability", 2, s); err != nil {
		return err
	}
	if err = add("moving sparse structure row indices", s); err != nil {
		return err
	}
	if err = add("moving sparse structure index stack", 64); err != nil {
		return err
	}
	if err = add("moving vector workspace", 20, s); err != nil {
		return err
	}
	if movingIdentity(r).RepresentationVersion == "moving_moment_source_v1" {
		workers := 1
		if value := os.Getenv("MOMENT_COMPRESSION_WORKERS"); value != "" {
			workers, err = strconv.Atoi(value)
			if err != nil || workers < 1 {
				return fmt.Errorf("MOMENT_COMPRESSION_WORKERS must be a positive integer")
			}
		}
		if err = add("moving source coupling workspace", 24, s, min(workers, b)); err != nil {
			return err
		}
	}
	records, err := numerics.CheckedSum("moving scalar records", r.Steps/r.RecordEvery, 2)
	if err != nil {
		return err
	}
	if trace {
		records, err = numerics.CheckedSum("moving trace records", records, snapshotCount)
		if err != nil {
			return err
		}
	}
	o := r.Observables
	perScalar := 0
	if o.Polarization || o.PolarizationFirstPassage {
		perScalar++
	}
	if o.Subjective {
		perScalar++
	}
	if o.Homophily || o.HomophilyRaw || o.HomophilyFirstPassage {
		perScalar += 2
	}
	if o.NodeEnergy {
		perScalar++
	}
	if o.EdgeEnergy {
		perScalar++
	}
	if perScalar > 0 {
		perScalar++
	} // shared time coordinates
	if err = add("moving scalar histories", 2, records, perScalar); err != nil {
		return err
	}
	if trace {
		if err = add("moving trace frame metadata", 2, records, 64); err != nil {
			return err
		}
	}

	// Raw packets are retained for common compression. Include incoming,
	// scaled records, stable-sort keys/indices and transition-entry storage
	// rather than budgeting only E. Sorting adds 16 bytes per worst-case
	// packet: one uint64 key and two uint32 indices.
	packetsPerSource := s
	if normalize(r.Dynamics.Type) == "hk" {
		packetsPerSource, err = numerics.CheckedProduct("moving finite-count packets", r.OutDegree+1, r.RecommendationCount+1, r.Resolution.OpinionQuadraturePoints)
		if err != nil {
			return err
		}
	}
	if err = add("moving packet and compression workspace", 20, s, packetsPerSource); err != nil {
		return err
	}
	per := 1 + 2*s + 2 + 24*b + 4*s + 128 + 1 // time, X/m, energies, ledger+step
	addPer := func(n int) error {
		var e error
		per, e = numerics.CheckedSum("moving snapshot fields", per, n)
		return e
	}
	addSquare := func(on bool, n int) error {
		if !on {
			return nil
		}
		v, e := numerics.CheckedProduct("moving snapshot matrix", n, n)
		if e != nil {
			return e
		}
		return addPer(v)
	}
	flags := r.Snapshots
	if flags.Rho || trace {
		if err = addPer(b); err != nil {
			return err
		}
	}
	if err = addSquare(flags.Edge || trace, b); err != nil {
		return err
	}
	if err = addSquare(flags.Edge || trace, s); err != nil {
		return err
	}
	if flags.Velocity || trace {
		if err = addPer(b + s); err != nil {
			return err
		}
	}
	if flags.RewiringFlux {
		if err = addSquare(true, b); err != nil {
			return err
		}
		if err = addSquare(true, s); err != nil {
			return err
		}
	}
	if flags.NodePotential || trace {
		if err = addPer(b + s); err != nil {
			return err
		}
	}
	if flags.EdgePotential || trace {
		if err = addPer(b + s); err != nil {
			return err
		}
	}
	if err = add("moving snapshot histories", snapshotCount, per); err != nil {
		return err
	}
	if flags.FinalRho {
		if err = add("moving final projected rho", b); err != nil {
			return err
		}
	}
	if flags.FinalEdge {
		if err = add("moving final projected edge", b, b); err != nil {
			return err
		}
		if err = add("moving final native edge", s, s); err != nil {
			return err
		}
	}
	if flags.FinalRho || flags.FinalEdge || flags.FinalNodePotential || flags.FinalEdgePotential {
		if err = add("moving final X/m", 2, s); err != nil {
			return err
		}
	}
	if flags.FinalNodePotential {
		if err = add("moving final node potentials", b+s); err != nil {
			return err
		}
	}
	if flags.FinalEdgePotential {
		if err = add("moving final edge potentials", b+s); err != nil {
			return err
		}
	}
	if initialCount == 0 && r.Initial.Positions != nil {
		x, _, e := r.Initial.Positions.DecodeFloat64()
		if e != nil {
			return e
		}
		initialCount = len(x)
	}
	if initialCount > 0 {
		// Encoded input decode, retained source E, and rectangular E*T coexist
		// with the destination state during over-capacity initialization.
		if err = add("moving initial node arrays", 4, initialCount); err != nil {
			return err
		}
		if err = add("moving initial edge arrays", 2, initialCount, initialCount); err != nil {
			return err
		}
		if initialCount > s {
			if err = add("moving initial rectangular transport", initialCount, s); err != nil {
				return err
			}
			if movingIdentity(r).RepresentationVersion == "moving_moment_source_v1" {
				if err = add("moving initial source coupling workspace", 24, initialCount); err != nil {
					return err
				}
			}
		}
	}
	return r.MaxRequestWorkingSetBytes.CheckFloat64Budget("moving request", total)
}
