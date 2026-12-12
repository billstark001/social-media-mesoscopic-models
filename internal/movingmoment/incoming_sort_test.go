package movingmoment

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

func compareIncomingPosition(a, b scaledIncomingAtom) int {
	if a.X < b.X {
		return -1
	}
	if a.X > b.X {
		return 1
	}
	return 0
}

func sameIncomingBits(a, b scaledIncomingAtom) bool {
	return a.Source == b.Source && a.exponent == b.exponent &&
		math.Float64bits(a.X) == math.Float64bits(b.X) &&
		math.Float64bits(a.Prob) == math.Float64bits(b.Prob) &&
		math.Float64bits(a.mantissa) == math.Float64bits(b.mantissa) &&
		math.Float64bits(a.scaledMass) == math.Float64bits(b.scaledMass)
}

func TestIncomingSortMatchesStableOrder(t *testing.T) {
	random := rand.New(rand.NewPCG(482, 33))
	var workspace compressionWorkspace
	for _, count := range []int{10000, 0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 255, 256, 257, 4096} {
		for _, order := range []string{"random", "ascending", "descending", "ties", "finite_bits", "adjacent", "subnormal"} {
			input := make([]scaledIncomingAtom, count)
			for i := range input {
				x := float64(random.IntN(17)-8) / 8
				switch order {
				case "ascending":
					x = float64(i / 3)
				case "descending":
					x = -float64(i / 3)
				case "ties":
					x = 0
				case "finite_bits":
					x = math.Float64frombits(random.Uint64())
					if math.IsNaN(x) || math.IsInf(x, 0) {
						x = math.MaxFloat64
					}
				case "adjacent":
					x = math.Float64frombits(math.Float64bits(1) + uint64(random.IntN(256)))
				case "subnormal":
					x = math.SmallestNonzeroFloat64 * float64(random.IntN(1024)-512)
				}
				if x == 0 && i%2 == 0 {
					x = math.Copysign(0, -1)
				}
				input[i] = scaledIncomingAtom{IncomingAtom: IncomingAtom{Source: i, X: x, Prob: random.Float64()}, mantissa: random.Float64(), scaledMass: math.SmallestNonzeroFloat64 * float64(i%7), exponent: i - count}
			}
			want := slices.Clone(input)
			slices.SortStableFunc(want, compareIncomingPosition)
			got := slices.Clone(input)
			workspace.sortIncomingRecords(got)
			if !slices.EqualFunc(got, want, sameIncomingBits) {
				t.Fatalf("n=%d order=%s differs from stable sort", count, order)
			}
		}
	}
}

func TestIncomingSortArenaBoundsOddBinsAndWorkerPeaks(t *testing.T) {
	s := &Solver{Config: Config{Bins: 7, DomainMin: -1, DomainMax: 1}, H: 2. / 7, Mass: make([]float64, 14), packets: make([][]IncomingAtom, 7)}
	s.Mass[0], s.Mass[1] = .5, .5
	counts := []int{0, 1, 2, 3, 5, 33, 101}
	total := 0
	for bin, count := range counts {
		center := s.Config.DomainMin + (float64(bin)+.5)*s.H
		for i := 0; i < count; i++ {
			s.packets[bin] = append(s.packets[bin], IncomingAtom{Source: i % 2, X: center + float64(i%3-1)*s.H/10, Prob: 1. / float64(count)})
		}
		total += count
	}
	for _, workers := range []int{1, 4, 2, 1} {
		_, errors := s.collectBinCompressions(workers)
		for bin, err := range errors {
			if err != nil {
				t.Fatalf("workers=%d bin=%d: %v", workers, bin, err)
			}
		}
		for _, field := range []struct {
			name             string
			length, capacity int
		}{
			{"keys", len(s.compressionSortKeys), cap(s.compressionSortKeys)},
			{"order", len(s.compressionSortOrder), cap(s.compressionSortOrder)},
			{"scratch", len(s.compressionSortScratch), cap(s.compressionSortScratch)},
		} {
			if field.length != total || field.capacity != total {
				t.Fatalf("workers=%d %s arena len/cap=%d/%d, want %d", workers, field.name, field.length, field.capacity, total)
			}
		}
	}
}

// Sorting alone uses a largest bin from actual HK packets. Both candidates
// receive the same unsorted records on every iteration, including exact ties.
func BenchmarkIncomingSort(b *testing.B) {
	for _, bins := range []int{81, 241} {
		s, err := NewSolver(Config{DomainMin: -1, DomainMax: 1, Bins: bins, NormalQ: 33, NormalRule: "gauss_hermite", Alpha: .02, Epsilon: .2, Degree: 15, Recommendations: 10, Recommender: "random", Steepness: 1, Support: .4, Dynamics: "hk", Packets: 2, StructureMode: "histogram_l0"})
		if err != nil {
			b.Fatal(err)
		}
		if _, _, err = s.preparePhysicalPackets(); err != nil {
			b.Fatal(err)
		}
		var input []scaledIncomingAtom
		for _, packets := range s.packets {
			if len(packets) > len(input) {
				input = make([]scaledIncomingAtom, len(packets))
				for i, packet := range packets {
					input[i] = scaledIncomingAtom{IncomingAtom: packet, scaledMass: packet.Prob}
				}
			}
		}
		for _, candidate := range []string{"standard_stable", "buffered_merge", "adaptive_radix"} {
			b.Run("B"+strconv.Itoa(bins)+"/"+candidate, func(b *testing.B) {
				work := make([]scaledIncomingAtom, len(input))
				var workspace compressionWorkspace
				workspace.sortIncomingRecords(work)
				scratch := make([]scaledIncomingAtom, len(input)/2)
				b.ReportAllocs()
				b.ResetTimer()
				for iteration := 0; iteration < b.N; iteration++ {
					copy(work, input)
					if candidate == "standard_stable" {
						slices.SortStableFunc(work, compareIncomingPosition)
					} else if candidate == "buffered_merge" {
						stableMergeIncoming(work, scratch)
					} else {
						workspace.sortIncomingRecords(work)
					}
				}
				b.ReportMetric(float64(len(input)), "records")
			})
		}
	}
}

// Retain the first optimization round's sorter as a benchmark baseline.
func stableMergeIncoming(records, scratch []scaledIncomingAtom) {
	if len(records) <= 16 {
		for i := 1; i < len(records); i++ {
			value, j := records[i], i
			for j > 0 && value.X < records[j-1].X {
				records[j] = records[j-1]
				j--
			}
			records[j] = value
		}
		return
	}
	mid := len(records) / 2
	stableMergeIncoming(records[:mid], scratch)
	stableMergeIncoming(records[mid:], scratch)
	if !(records[mid].X < records[mid-1].X) {
		return
	}
	copy(scratch[:mid], records[:mid])
	left, right, out := 0, mid, 0
	for left < mid && right < len(records) {
		if records[right].X < scratch[left].X {
			records[out] = records[right]
			right++
		} else {
			records[out] = scratch[left]
			left++
		}
		out++
	}
	copy(records[out:], scratch[left:mid])
}
