package movingmoment

import (
	"math"
	"math/rand/v2"
	"reflect"
	"testing"
)

func independentPositionKey(x float64) uint64 {
	if x == 0 {
		x = 0
	}
	word := math.Float64bits(x)
	if math.Signbit(x) {
		return ^word
	}
	return word | uint64(1)<<63
}
func TestIndependentAccelerationKeyCacheRefresh(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x9da239f1, 0x7813b1e))
	for _, bits := range []int{6, 8, 11, -1} {
		for _, check := range []bool{false, true} {
			var w compressionWorkspace
			w.sortSettings = radixSortSettings{digitBits: bits, minRecords: 1, sortedCheck: check}
			for pass, n := range []int{513, 2, 4097, 1, 257, 0, 1025, 3, 256, 4096, 17} {
				input := campaignOrderRecords(rng, n, pass%8)
				for i := range w.sortKeys[:cap(w.sortKeys)] {
					w.sortKeys[:cap(w.sortKeys)][i] = ^uint64(0)
				}
				for operation := 0; operation < 2; operation++ {
					before := append([]scaledIncomingAtom(nil), input...)
					expected := make([]scaledIncomingAtom, len(input))
					copy(expected, input)
					campaignStableReference(expected)
					w.stableSortRecords(input)
					if d := independentBitDifference(reflect.ValueOf(input), reflect.ValueOf(expected), "cached-key-sort"); d != "" {
						t.Fatalf("bits%d check%v n%d: %s", bits, check, n, d)
					}
					// Keys intentionally stay in ORIGINAL index order after a cycle.
					// The next call must refresh them from the new input order.
					if n > 0 {
						if len(w.sortKeys) != n {
							t.Fatal("valid key cache did not refresh actual n")
						}
						for i, record := range before {
							if w.sortKeys[i] != independentPositionKey(record.X) {
								t.Fatalf("stale/or-reordered key at original index%d", i)
							}
						}
					}
				}
			}
		}
	}
}
