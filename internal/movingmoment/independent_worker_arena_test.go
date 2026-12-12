package movingmoment

// Cross-bin ownership tests independent of the candidate's fresh-workspace
// helper. Expected compression uses the frozen V2 function bodies, not the
// candidate sorter or workspaceCompression wrapper. These are compression-only
// synthetic fixtures unless the test explicitly constructs a real Solver.
import (
	"fmt"
	"math"
	"reflect"
	"sort"
	"testing"
)

type independentArenaPlan struct{ order, owners, loads, maxima, offsets []int }

func independentArenaReferencePlan(counts []int, workers int) independentArenaPlan {
	workers = max(1, min(workers, len(counts)))
	p := independentArenaPlan{order: make([]int, len(counts)), owners: make([]int, len(counts)), loads: make([]int, workers), maxima: make([]int, workers), offsets: make([]int, workers+1)}
	for i := range p.order {
		p.order[i] = i
	}
	if workers == 1 {
		for _, count := range counts {
			p.loads[0] += count
			p.maxima[0] = max(p.maxima[0], count)
		}
	} else {
		sort.SliceStable(p.order, func(i, j int) bool { return counts[p.order[i]] > counts[p.order[j]] })
		for bin := range p.owners {
			p.owners[bin] = -1
		}
		for worker := 0; worker < workers; worker++ {
			bin := p.order[worker]
			p.owners[bin] = worker
			p.maxima[worker] = counts[bin]
		}
	}
	for w := range p.maxima {
		p.offsets[w+1] = p.offsets[w] + p.maxima[w]
	}
	return p
}

func independentArenaFixture(bounds string, counts []int, phase int) *Solver {
	b := len(counts)
	n := 2 * b
	s := &Solver{Config: Config{Bins: b, DomainMin: -1, DomainMax: 1, CompressionBounds: bounds, Packets: 2}, H: 2 / float64(b), Mass: make([]float64, n), packets: make([][]IncomingAtom, b)}
	if n >= 5 {
		s.Mass[1], s.Mass[2], s.Mass[3], s.Mass[4] = .25, .25, .5, math.SmallestNonzeroFloat64
	} else {
		s.Mass[1] = 1
	}
	s.compressionSortSettings = radixSortSettings{digitBits: -1, minRecords: 1, sortedCheck: false}
	for bin, count := range counts {
		left := -1 + float64(bin)*s.H
		right := -1 + float64(bin+1)*s.H
		center := left + (right-left)/2
		s.packets[bin] = make([]IncomingAtom, count)
		for i := 0; i < count; i++ {
			source := (i*7 + bin + phase) % n
			x := center + float64((i*5+phase)%9-4)*s.H/16
			probability := []float64{.1, .5, 1, math.SmallestNonzeroFloat64, 0, math.Copysign(0, -1)}[(i+phase)%6]
			switch (bin + phase) % 6 {
			case 0:
				x = center // one weighted position
			case 1:
				x = center + float64(2*(i%2)-1)*s.H/8
				if i%11 == 0 {
					source = 0
					x = center + s.H*.3
					probability = .3
				} // zero-source off-support
			case 2:
				if probability == 0 {
					x = center + s.H*.4
				} // zero-probability off-support
			case 3:
				probability = 0 // occupied scratch but no positive law
			case 4:
				if left <= 0 && right >= 0 {
					x = 0
					if i%2 == 0 {
						x = math.Copysign(0, -1)
					}
				}
			case 5:
				if i%13 == 0 {
					x = math.Nextafter(left, right)
				} // a physical face neighbor
			}
			s.packets[bin][i] = IncomingAtom{Source: source, X: x, Prob: probability}
		}
	}
	return s
}

func independentArenaGolden(s *Solver, bin int) (BinCompression, error) {
	left := s.Config.DomainMin + float64(bin)*s.H
	right := s.Config.DomainMin + float64(bin+1)*s.H
	var w compressionWorkspace
	switch s.Config.CompressionBounds {
	case "incoming_hull":
		return campaignBaselineCompressBin(left, right, s.Mass, s.packets[bin], true, &w)
	case "linear_hull":
		return campaignBaselineLinearHull(left, right, s.Mass, s.packets[bin], &w)
	case "source_mean":
		return campaignBaselineSourceMean(left, right, s.Mass, s.packets[bin], &w)
	default:
		return campaignBaselineCompressBin(left, right, s.Mass, s.packets[bin], false, &w)
	}
}
func independentArenaClone(out BinCompression) BinCompression {
	clone := out
	if out.Entries != nil {
		clone.Entries = make([]CompressionEntry, len(out.Entries))
		copy(clone.Entries, out.Entries)
	}
	if out.Residuals != nil {
		clone.Residuals = make([]SourceProjectionResidual, len(out.Residuals))
		copy(clone.Residuals, out.Residuals)
	}
	return clone
}
func independentArenaCompare(t *testing.T, s *Solver, got []BinCompression, errors []error) {
	t.Helper()
	if len(got) != s.Config.Bins || len(errors) != s.Config.Bins {
		t.Fatal("output bin shape changed")
	}
	for bin := range got {
		want, err := independentArenaGolden(s, bin)
		if fmt.Sprint(err) != fmt.Sprint(errors[bin]) {
			t.Fatalf("bin%d errors %v != %v", bin, errors[bin], err)
		}
		if d := independentBitDifference(reflect.ValueOf(got[bin]), reflect.ValueOf(want), fmt.Sprintf("bin%d", bin)); d != "" {
			t.Fatal(d)
		}
	}
}

func independentArenaRange(v reflect.Value) (uintptr, uintptr) {
	if v.Cap() == 0 {
		return 0, 0
	}
	first := v.Pointer()
	return first, first + uintptr(v.Cap())*v.Type().Elem().Size()
}
func independentArenaAssertSlots(t *testing.T, s *Solver, counts []int, requested, historicalP int) {
	t.Helper()
	p := independentArenaReferencePlan(counts, requested)
	workers := len(p.maxima)
	for _, pair := range []struct {
		name             string
		actual, expected []int
	}{{"order", s.compressionBinOrder, p.order}, {"maxima", s.compressionWorkerMaxima, p.maxima}, {"offsets", s.compressionSlotOffsets, p.offsets}} {
		if d := independentBitDifference(reflect.ValueOf(pair.actual), reflect.ValueOf(pair.expected), pair.name); d != "" {
			t.Fatal(d)
		}
	}
	// Dynamic tail ownership is intentionally not a fixed LPT assignment.
	// Reconstruct every actual worker load from the per-bin owner. The sum
	// equals P only if positive-length jobs were neither omitted nor duplicated.
	actualLoads := make([]int, workers)
	if len(s.compressionBinWorkers) != len(counts) {
		t.Fatal("owner shape changed")
	}
	for bin, count := range counts {
		owner := s.compressionBinWorkers[bin]
		if owner < 0 || owner >= workers {
			t.Fatalf("bin%d was not computed by a valid worker: %d", bin, owner)
		}
		if p.owners[bin] >= 0 && owner != p.owners[bin] {
			t.Fatalf("top bin%d owner=%d want%d", bin, owner, p.owners[bin])
		}
		if count > p.maxima[owner] {
			t.Fatalf("bin%d length%d exceeds worker%d slot%d", bin, count, owner, p.maxima[owner])
		}
		actualLoads[owner] += count
	}
	if d := independentBitDifference(reflect.ValueOf(s.compressionWorkerLoads), reflect.ValueOf(actualLoads), "actual-loads"); d != "" {
		t.Fatal(d)
	}
	P := 0
	for _, n := range counts {
		P += n
	}
	slots := p.offsets[workers]
	if slots > P {
		t.Fatalf("sum(worker maxima)=%d > P=%d", slots, P)
	}
	arenas := []reflect.Value{reflect.ValueOf(s.compressionRecords), reflect.ValueOf(s.compressionSortIndices), reflect.ValueOf(s.compressionSortScratch), reflect.ValueOf(s.compressionSortKeys)}
	for _, arena := range arenas {
		if arena.Len() != slots || arena.Cap() > historicalP {
			t.Fatalf("global arena len/cap=%d/%d slots=%d pastPmax=%d", arena.Len(), arena.Cap(), slots, historicalP)
		}
	}
	// Strong contract includes idle active workers, the P=0 case, and every
	// inactive historical workspace. Zero-cap pointers themselves are unspecified.
	for i, w := range s.compressionWorkspaces {
		views := []reflect.Value{reflect.ValueOf(w.records), reflect.ValueOf(w.sortIndices), reflect.ValueOf(w.sortScratch), reflect.ValueOf(w.sortKeys)}
		if i >= workers {
			for _, v := range views {
				if !v.IsNil() {
					t.Fatalf("inactive worker%d retained an arena view", i)
				}
			}
			continue
		}
		for k, v := range views {
			if v.Cap() != p.maxima[i] {
				t.Fatalf("worker%d arena%d cap=%d want%d", i, k, v.Cap(), p.maxima[i])
			}
			if v.Cap() > 0 {
				start, end := independentArenaRange(v)
				base, _ := independentArenaRange(arenas[k])
				want := base + uintptr(p.offsets[i])*v.Type().Elem().Size()
				if start != want || end != want+uintptr(p.maxima[i])*v.Type().Elem().Size() {
					t.Fatalf("worker%d arena%d escaped its exact slot", i, k)
				}
			}
		}
	}
	for k := range arenas {
		for i := 0; i < workers; i++ {
			for j := i + 1; j < workers; j++ {
				a := []reflect.Value{reflect.ValueOf(s.compressionWorkspaces[i].records), reflect.ValueOf(s.compressionWorkspaces[i].sortIndices), reflect.ValueOf(s.compressionWorkspaces[i].sortScratch), reflect.ValueOf(s.compressionWorkspaces[i].sortKeys)}[k]
				b := []reflect.Value{reflect.ValueOf(s.compressionWorkspaces[j].records), reflect.ValueOf(s.compressionWorkspaces[j].sortIndices), reflect.ValueOf(s.compressionWorkspaces[j].sortScratch), reflect.ValueOf(s.compressionWorkspaces[j].sortKeys)}[k]
				lo, hi := independentArenaRange(a)
				left, right := independentArenaRange(b)
				if hi > lo && right > left && lo < right && left < hi {
					t.Fatalf("workers%d/%d overlap arena%d", i, j, k)
				}
			}
		}
	}
}

func independentArenaPoison(s *Solver) {
	for i := range s.compressionRecords[:cap(s.compressionRecords)] {
		s.compressionRecords[:cap(s.compressionRecords)][i] = scaledIncomingAtom{IncomingAtom: IncomingAtom{Source: -13, X: math.NaN(), Prob: math.Inf(-1)}, mantissa: math.NaN(), scaledMass: math.NaN(), exponent: int(^uint(0) >> 1)}
	}
	for i := range s.compressionSortIndices[:cap(s.compressionSortIndices)] {
		s.compressionSortIndices[:cap(s.compressionSortIndices)][i] = ^uint32(0)
	}
	for i := range s.compressionSortScratch[:cap(s.compressionSortScratch)] {
		s.compressionSortScratch[:cap(s.compressionSortScratch)][i] = ^uint32(0)
	}
	for i := range s.compressionSortKeys[:cap(s.compressionSortKeys)] {
		s.compressionSortKeys[:cap(s.compressionSortKeys)][i] = ^uint64(0)
	}

	for i := range s.compressionWorkspaces {
		w := &s.compressionWorkspaces[i]
		for _, v := range w.sums {
			for j := range v[:cap(v)] {
				v[:cap(v)][j] = compensatedMomentSum{sum: math.NaN(), correction: math.Inf(-1)}
			}
		}
		for _, v := range w.probabilities {
			for j := range v[:cap(v)] {
				v[:cap(v)][j] = math.NaN()
			}
		}
		for j := range w.sortCounts[:cap(w.sortCounts)] {
			w.sortCounts[:cap(w.sortCounts)][j] = int(^uint(0) >> 1)
		}
	}
}

func TestIndependentAccelerationWorkerArenaAcrossBins(t *testing.T) {
	patterns := [][]int{{1, 8193, 0, 511, 2, 1025, 0, 257, 3}, {0, 0, 0, 0, 0, 0, 0, 0, 12289}, {513, 129, 0, 1537, 257, 0, 1025, 65, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 2, 0, 1, 0, 3, 0}, {1000, 0, 1000, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 2000, 0, 0, 0, 0}, {777, 777, 777, 777, 0, 0, 0, 0, 0}, {0, 17, 0, 1009, 0, 1001, 0, 1, 0}}
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		for _, initialWorkers := range []int{1, 2, 4} {
			s := independentArenaFixture(bounds, patterns[0], 0)
			pastP := 0
			retained := []BinCompression{}
			snapshots := []BinCompression{}
			for pass, counts := range patterns {
				next := independentArenaFixture(bounds, counts, pass)
				s.packets = next.packets
				if pass%2 == 1 {
					s.Mass[0], s.Mass[1] = .125, .125
				} else {
					s.Mass[0], s.Mass[1] = 0, .25
				}
				requested := []int{initialWorkers, 4, 2, 4, 1, 2, 4, 1, 4}[pass]
				P := 0
				for _, n := range counts {
					P += n
				}
				pastP = max(pastP, P)
				beforeMass := append([]float64(nil), s.Mass...)
				beforePackets := make([][]IncomingAtom, len(s.packets))
				for bin := range s.packets {
					if s.packets[bin] != nil {
						beforePackets[bin] = make([]IncomingAtom, len(s.packets[bin]))
						copy(beforePackets[bin], s.packets[bin])
					}
				}
				results, errors := s.collectBinCompressions(requested)
				independentArenaCompare(t, s, results, errors)
				independentArenaAssertSlots(t, s, counts, requested, pastP)
				if d := independentBitDifference(reflect.ValueOf(s.Mass), reflect.ValueOf(beforeMass), "input-mass"); d != "" {
					t.Fatal(d)
				}
				if d := independentBitDifference(reflect.ValueOf(s.packets), reflect.ValueOf(beforePackets), "input-packets"); d != "" {
					t.Fatal(d)
				}
				for _, out := range results {
					retained = append(retained, out)
					snapshots = append(snapshots, independentArenaClone(out))
				}
				independentArenaPoison(s)
				for i := range retained {
					if d := independentBitDifference(reflect.ValueOf(retained[i]), reflect.ValueOf(snapshots[i]), "retained-bin"); d != "" {
						t.Fatalf("bounds=%s W%d pass%d result%d: %s", bounds, requested, pass, i, d)
					}
				}
			}
		}
	}
}

func TestIndependentAccelerationWorkerArenaFirstErrorFold(t *testing.T) {
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		for _, workers := range []int{1, 2, 4} {
			s := independentArenaFixture(bounds, []int{5, 511, 7, 0, 1, 9000, 2, 17, 0}, 1)
			s.packets[2][0].Source = -17
			s.packets[5][0].X = math.NaN()
			results, errors := s.collectBinCompressions(workers)
			independentArenaCompare(t, s, results, errors)
			first := -1
			for bin, e := range errors {
				if e != nil && first < 0 {
					first = bin
				}
			}
			if first != 2 {
				t.Fatalf("first indexed error=%d, want2", first)
			}
			s.compressionWorkers = workers
			s.transitionDense = make([]float64, len(s.Mass)*len(s.Mass))
			err := s.compressAndTransport(Ledger{}, nil)
			if fmt.Sprint(err) != fmt.Sprintf("compress bin %d: %v", first, errors[first]) {
				t.Fatalf("parallel completion changed first error: %v", err)
			}
			// Remove the errors and reuse every slot without constructing a new Solver.
			next := independentArenaFixture(bounds, []int{5, 511, 7, 0, 1, 9000, 2, 17, 0}, 2)
			s.packets = next.packets
			results, errors = s.collectBinCompressions(workers)
			independentArenaCompare(t, s, results, errors)
		}
	}
}

func TestIndependentAccelerationWorkerArenaRetainAcrossStep(t *testing.T) {
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		for _, workers := range []int{1, 2, 4} {
			s, err := newFixtureSolver(Config{Bins: 9, NormalQ: 3, Degree: 2, Recommendations: 2, CompressionBounds: bounds, InitialPositions: []float64{-.7, -.4, -.01, .01, .4, .7}, InitialMasses: []float64{.1, .15, .25, .25, .15, .1}})
			if err != nil {
				t.Fatal(err)
			}
			s.compressionWorkers = workers
			s.transportWorkers = workers
			if _, _, err = s.preparePhysicalPackets(); err != nil {
				t.Fatal(err)
			}
			results, errors := s.collectBinCompressions(workers)
			independentArenaCompare(t, s, results, errors)
			saved := make([]BinCompression, len(results))
			for i := range saved {
				saved[i] = independentArenaClone(results[i])
			}
			independentArenaPoison(s)
			for step := 0; step < 2; step++ {
				if err = s.Step(); err != nil {
					t.Fatal(err)
				}
				for i := range results {
					if d := independentBitDifference(reflect.ValueOf(results[i]), reflect.ValueOf(saved[i]), "retained-before-Step"); d != "" {
						t.Fatal(d)
					}
				}
			}
		}
	}
}

// The schedule itself is a permutation split into distinct top jobs and a
// disjoint tail. Together with one send per tail value and channel receive
// semantics in the frozen source, this proves exactly-once for empty bins too;
// load totals alone could not detect duplicate zero-length work.
func TestIndependentAccelerationWorkerDynamicPartition(t *testing.T) {
	patterns := [][]int{{0}, {0, 0, 0, 0, 0}, {3, 0, 0, 0, 0}, {0, 7, 0, 0, 0}, {3, 3, 3, 0, 0}, {1, 9, 2, 9, 0, 7, 1, 0, 5}}
	for _, counts := range patterns {
		for _, requested := range []int{1, 2, 4, 100} {
			s := independentArenaFixture("", counts, 0)
			workers := max(1, min(requested, len(counts)))
			expected := independentArenaReferencePlan(counts, workers)
			slots := s.planCompressionSlots(workers)
			if d := independentBitDifference(reflect.ValueOf(s.compressionBinOrder), reflect.ValueOf(expected.order), "plan-order"); d != "" {
				t.Fatal(d)
			}
			if d := independentBitDifference(reflect.ValueOf(s.compressionBinWorkers), reflect.ValueOf(expected.owners), "planning-owner"); d != "" {
				t.Fatal(d)
			}
			if d := independentBitDifference(reflect.ValueOf(s.compressionWorkerMaxima), reflect.ValueOf(expected.maxima), "plan-maxima"); d != "" {
				t.Fatal(d)
			}
			seen := make([]int, len(counts))
			for _, bin := range s.compressionBinOrder {
				if bin < 0 || bin >= len(counts) {
					t.Fatal("invalid scheduled bin")
				}
				seen[bin]++
			}
			for bin, n := range seen {
				if n != 1 {
					t.Fatalf("bin%d scheduled %d times", bin, n)
				}
			}
			P := 0
			for _, n := range counts {
				P += n
			}
			if slots > P {
				t.Fatal("top-W slots exceed P")
			}
			if workers > 1 {
				for _, bin := range s.compressionBinOrder[workers:] {
					if counts[bin] > expected.maxima[workers-1] {
						t.Fatal("tail does not fit every worker slot")
					}
				}
			}
			results, errors := s.collectBinCompressions(requested)
			independentArenaCompare(t, s, results, errors)
			independentArenaAssertSlots(t, s, counts, requested, P)
		}
	}
}
