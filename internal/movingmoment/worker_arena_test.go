package movingmoment

import (
	"math"
	"reflect"
	"slices"
	"testing"
	"unsafe"
)

func TestWorkerArenaDeterministicAssignment(t *testing.T) {
	s := &Solver{Config: Config{Bins: 6}, packets: make([][]IncomingAtom, 6)}
	for bin, count := range []int{3, 1, 7, 7, 2, 9} {
		s.packets[bin] = make([]IncomingAtom, count)
	}
	if total := s.planCompressionSlots(2); total != 16 {
		t.Fatalf("top-W slot size %d, want maxima 9+7", total)
	}
	wantOrder := []int{5, 2, 3, 0, 4, 1}
	wantOwners := []int{-1, -1, 1, -1, -1, 0}
	if !slices.Equal(s.compressionBinOrder, wantOrder) || !slices.Equal(s.compressionBinWorkers, wantOwners) {
		t.Fatalf("unexpected deterministic top-W order/initial owners: %v / %v", s.compressionBinOrder, s.compressionBinWorkers)
	}
	s.planCompressionSlots(2)
	if !slices.Equal(s.compressionBinOrder, wantOrder) || !slices.Equal(s.compressionBinWorkers, wantOwners) {
		t.Fatal("unchanged packet counts changed assignment")
	}
	if total := s.planCompressionSlots(1); total != 9 || !slices.Equal(s.compressionBinOrder, []int{0, 1, 2, 3, 4, 5}) {
		t.Fatal("single worker did not preserve ascending bins", total, s.compressionBinOrder)
	}
	for _, owner := range s.compressionBinWorkers {
		if owner != 0 {
			t.Fatal("single-worker ownership")
		}
	}
}

func workerArenaFixture(bounds string, counts []int) *Solver {
	bins := len(counts)
	s := &Solver{Config: Config{Bins: bins, DomainMin: -1, DomainMax: 1, CompressionBounds: bounds}, H: 2 / float64(bins), Mass: []float64{0, .4, .6, math.SmallestNonzeroFloat64}, packets: make([][]IncomingAtom, bins)}
	for bin, count := range counts {
		center := -1 + (float64(bin)+.5)*s.H
		for i := 0; i < count; i++ {
			probability := 1 / float64(max(count, 1))
			if i%13 == 0 {
				probability = 0
			}
			s.packets[bin] = append(s.packets[bin], IncomingAtom{Source: i % len(s.Mass), X: center + float64(i%7-3)*s.H/16, Prob: probability})
		}
	}
	return s
}

func cloneWorkerArenaResults(results []BinCompression) []BinCompression {
	out := slices.Clone(results)
	for i := range out {
		out[i].Entries = slices.Clone(out[i].Entries)
		out[i].Residuals = slices.Clone(out[i].Residuals)
	}
	return out
}

func assertWorkerArenaFreshResults(t *testing.T, s *Solver, actual []BinCompression, errors []error) {
	t.Helper()
	for bin := 0; bin < s.Config.Bins; bin++ {
		left := s.Config.DomainMin + float64(bin)*s.H
		right := s.Config.DomainMin + float64(bin+1)*s.H
		var fresh compressionWorkspace
		want, err := workspaceCompression(s.Config.CompressionBounds, left, right, s.Mass, s.packets[bin], &fresh)
		if (err == nil) != (errors[bin] == nil) || err != nil && err.Error() != errors[bin].Error() {
			t.Fatalf("bin %d errors: %v / %v", bin, errors[bin], err)
		}
		noSortAssertBits(t, actual[bin], want)
	}
}

func TestWorkerArenaAllBoundsRetainOwnedResults(t *testing.T) {
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		for _, workers := range []int{1, 2, 4} {
			s := workerArenaFixture(bounds, []int{513, 97, 800, 0, 277, 611, 5, 401})
			results, errors := s.collectBinCompressions(workers)
			assertWorkerArenaFreshResults(t, s, results, errors)
			saved := cloneWorkerArenaResults(results)
			// Returned slices must survive explicit destruction of every reused
			// scratch buffer before the next set of bins is processed.
			for i := range s.compressionRecords {
				s.compressionRecords[i] = scaledIncomingAtom{IncomingAtom: IncomingAtom{Source: -7, X: math.NaN(), Prob: math.Inf(-1)}, mantissa: math.NaN(), scaledMass: math.NaN(), exponent: math.MaxInt}
			}
			for i := range s.compressionSortIndices {
				s.compressionSortIndices[i] = math.MaxUint32
				s.compressionSortScratch[i] = math.MaxUint32
			}
			for i := range s.compressionSortKeys {
				s.compressionSortKeys[i] = math.MaxUint64
			}
			for i := range s.compressionWorkspaces {
				w := &s.compressionWorkspaces[i]
				for _, sums := range w.sums {
					for j := range sums {
						sums[j] = compensatedMomentSum{sum: math.NaN(), correction: math.Inf(-1)}
					}
				}
				for _, probabilities := range w.probabilities {
					for j := range probabilities {
						probabilities[j] = math.NaN()
					}
				}
				for j := range w.sortCounts {
					w.sortCounts[j] = math.MaxInt
				}
			}
			for bin := range results {
				noSortAssertBits(t, results[bin], saved[bin])
			}
			// Every array is cleared/reinitialized before use, including after
			// changing worker ownership and making a formerly zero mass positive.
			s.Mass[0], s.Mass[1] = .1, .3
			next, nextErrors := s.collectBinCompressions(5 - workers)
			assertWorkerArenaFreshResults(t, s, next, nextErrors)
			for bin := range results {
				noSortAssertBits(t, results[bin], saved[bin])
			}
		}
	}
}

func TestWorkerArenaGlobalCapacityNeverAccumulatesWorkerPeaks(t *testing.T) {
	patterns := [][]int{{400, 0, 0, 0, 0, 0, 0, 0}, {50, 50, 50, 50, 50, 50, 50, 50}, {0, 0, 200, 0, 0, 0, 200, 0}, {0, 0, 0, 0, 0, 400, 0, 0}, {100, 100, 100, 100, 100, 100, 100, 100}, {1, 1, 1, 1, 1, 1, 1, 1}}
	s := workerArenaFixture("", patterns[0])
	historicalPackets := 0
	for pass, counts := range patterns {
		replacement := workerArenaFixture("", counts)
		s.packets = replacement.packets
		workers := []int{2, 4, 3, 1, 4, 2}[pass]
		results, errors := s.collectBinCompressions(workers)
		assertWorkerArenaFreshResults(t, s, results, errors)
		packets, expectedSlots := 0, 0
		for _, count := range counts {
			packets += count
		}
		for _, count := range s.compressionWorkerMaxima {
			expectedSlots += count
		}
		historicalPackets = max(historicalPackets, packets)
		if len(s.compressionRecords) != expectedSlots || expectedSlots > packets {
			t.Fatalf("pass %d slots=%d expected=%d packets=%d", pass, len(s.compressionRecords), expectedSlots, packets)
		}
		for _, capacity := range []int{cap(s.compressionRecords), cap(s.compressionSortIndices), cap(s.compressionSortScratch), cap(s.compressionSortKeys)} {
			if capacity > historicalPackets {
				t.Fatalf("pass %d retained capacity %d > past maximum P=%d", pass, capacity, historicalPackets)
			}
		}
		for worker, w := range s.compressionWorkspaces {
			if worker >= workers {
				if w.records != nil || w.sortIndices != nil || w.sortScratch != nil || w.sortKeys != nil {
					t.Fatal("inactive workspace retained an old slot view")
				}
				continue
			}
			if cap(w.records) > s.compressionWorkerMaxima[worker] || cap(w.sortIndices) > s.compressionWorkerMaxima[worker] || cap(w.sortScratch) > s.compressionWorkerMaxima[worker] || cap(w.sortKeys) > s.compressionWorkerMaxima[worker] {
				t.Fatal("workspace escaped its assigned slot")
			}
		}
	}
}

func TestWorkerArenaBinErrorsRemainIndexed(t *testing.T) {
	s := workerArenaFixture("incoming_hull", []int{1, 900, 300, 700, 1})
	s.packets[1][0].Source = -1
	s.packets[3][0].X = math.NaN()
	_, errors := s.collectBinCompressions(4)
	var observed []int
	for bin, err := range errors {
		if err != nil {
			observed = append(observed, bin)
		}
	}
	if !reflect.DeepEqual(observed, []int{1, 3}) {
		t.Fatal("parallel assignment changed ascending error indexing", observed)
	}
}

func TestWorkerDynamicEmptyAndSmallPositivePartitions(t *testing.T) {
	patterns := [][]int{{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 500, 0, 0, 0, 0, 0}, {0, 5, 0, 0, 700, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 1}}
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		s := workerArenaFixture(bounds, patterns[0])
		for phase, counts := range patterns {
			s.packets = workerArenaFixture(bounds, counts).packets
			for _, workers := range []int{1, 4, 2, 8, 3} {
				results, errors := s.collectBinCompressions(workers)
				assertWorkerArenaFreshResults(t, s, results, errors)
				sum, assigned := 0, make([]int, workers)
				for bin, owner := range s.compressionBinWorkers {
					if owner < 0 || owner >= workers {
						t.Fatalf("phase %d bin %d has no valid owner: %d", phase, bin, owner)
					}
					if counts[bin] > s.compressionWorkerMaxima[owner] {
						t.Fatal("a queued bin exceeded its worker's reserved slot")
					}
					assigned[owner] += counts[bin]
					sum += counts[bin]
				}
				if !slices.Equal(assigned, s.compressionWorkerLoads) {
					t.Fatalf("actual ownership and completed load differ: %v / %v", assigned, s.compressionWorkerLoads)
				}
				total := 0
				for _, count := range s.compressionWorkerLoads {
					total += count
				}
				if total != sum {
					t.Fatal("missing or duplicate positive packet workload")
				}
				if workers > 1 {
					for worker, bin := range s.compressionBinOrder[:workers] {
						if s.compressionBinWorkers[bin] != worker {
							t.Fatal("initial top-W bin was processed by the wrong slot")
						}
					}
				}
			}
		}
	}
}

func TestWorkerKeyCacheBudgetSizes(t *testing.T) {
	if unsafe.Sizeof(uint32(0)) != 4 || unsafe.Sizeof(uint64(0)) != 8 || unsafe.Sizeof(int(0)) > 8 {
		t.Fatal("index/keycache budget assumptions need updating")
	}
}

func TestWorkerKeyCacheRefreshedBeforeUse(t *testing.T) {
	for _, width := range []int{6, 8, 11, -1} {
		for _, sorted := range []bool{false, true} {
			w := compressionWorkspace{sortSettings: radixSortSettings{digitBits: width, minRecords: 1, sortedCheck: sorted}}
			for phase, n := range []int{513, 1025, 1, 256, 511, 4097, 17, 0, 257} {
				for i := range w.sortKeys[:cap(w.sortKeys)] {
					w.sortKeys[:cap(w.sortKeys)][i] = math.MaxUint64
				}
				input := make([]scaledIncomingAtom, n)
				for i := range input {
					x := float64((i*197+phase*31)%1025-512) / 1024
					if i%9 == 0 {
						x = math.Copysign(0, float64(i%2*2-1))
					}
					input[i] = scaledIncomingAtom{IncomingAtom: IncomingAtom{Source: i, X: x, Prob: math.Float64frombits(0x7ff8000000000000 + uint64(i))}, mantissa: math.Float64frombits(uint64(i) + 1), exponent: i, scaledMass: math.Copysign(0, float64(i%2*2-1))}
				}
				want, got := slices.Clone(input), slices.Clone(input)
				slices.SortStableFunc(want, stableRecordCompare)
				w.stableSortRecords(got)
				for i := range got {
					a, b := got[i], want[i]
					if a.Source != b.Source || a.exponent != b.exponent || math.Float64bits(a.X) != math.Float64bits(b.X) || math.Float64bits(a.Prob) != math.Float64bits(b.Prob) || math.Float64bits(a.mantissa) != math.Float64bits(b.mantissa) || math.Float64bits(a.scaledMass) != math.Float64bits(b.scaledMass) {
						t.Fatalf("width=%d sorted=%v phase=%d record=%d changed complete comparator order", width, sorted, phase, i)
					}
					if w.sortKeys[i] != recordSortKey(input[i].X) {
						t.Fatalf("width=%d phase=%d original-index key %d stale", width, phase, i)
					}
				}
			}
		}
	}
}
