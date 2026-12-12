package movingmoment

import (
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func campaignStableReference(records []scaledIncomingAtom) {
	slices.SortStableFunc(records, func(a, b scaledIncomingAtom) int {
		if a.X < b.X {
			return -1
		}
		if a.X > b.X {
			return 1
		}
		return 0
	})
}

func campaignOrderRecords(rng *rand.Rand, n, mode int) []scaledIncomingAtom {
	u := math.SmallestNonzeroFloat64
	zero := math.Copysign(0, -1)
	special := []float64{-math.MaxFloat64, -1, -math.Nextafter(1, 0), -0x1p-1022, -u, zero, 0, u, 0x1p-1022, math.Nextafter(1, 0), 1, math.MaxFloat64}
	records := make([]scaledIncomingAtom, n)
	for i := range records {
		x := special[(i*7+mode)%len(special)]
		switch mode {
		case 0:
			x = math.Float64frombits(rng.Uint64())
			for math.IsNaN(x) || math.IsInf(x, 0) {
				x = math.Float64frombits(rng.Uint64())
			}
		case 1:
			x = []float64{zero, 0}[i%2]
		case 2:
			x = float64(i%17 - 8)
		case 3:
			x = float64(n - i)
		case 4:
			x = float64(i)
		case 5:
			if i%3 == 0 {
				x = .03125
			}
		case 6:
			x = math.Ldexp(float64(i%513)-256, -1074)
		case 7:
			x = math.Float64frombits(uint64(0x3fe0000000000000) + uint64(i%1024))
		case 8:
			if i%37 == 0 {
				x = math.Float64frombits(0x7ff8000000000000 | uint64(i+1))
			} else if i%41 == 0 {
				x = math.Inf(-1)
			}
		}
		// Payloads carry the original record identity and arbitrary floating bits.
		// Only X controls sorting; copying must preserve every other bit verbatim.
		records[i] = scaledIncomingAtom{IncomingAtom: IncomingAtom{Source: i, X: x, Prob: math.Float64frombits(rng.Uint64())}, mantissa: math.Float64frombits(rng.Uint64()), scaledMass: math.Float64frombits(rng.Uint64()), exponent: i*13 - 718}
	}
	return records
}

func TestIndependentAccelerationStableRecordOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x29a9c151, 0x7f231739e))
	var workspace compressionWorkspace
	for _, n := range []int{0, 1, 2, 3, 16, 31, 127, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 16384, 65536} {
		for mode := 0; mode < 9; mode++ {
			input := campaignOrderRecords(rng, n, mode)
			actual := append([]scaledIncomingAtom(nil), input...)
			expected := append([]scaledIncomingAtom(nil), input...)
			campaignStableReference(expected)
			workspace.stableSortRecords(actual)
			if d := independentBitDifference(reflect.ValueOf(actual), reflect.ValueOf(expected), "records"); d != "" {
				t.Fatalf("n=%d mode=%d: %s", n, mode, d)
			}
			// Reuse the same index/record scratch after a sorted input and after shrink.
			workspace.stableSortRecords(actual)
			// The legacy comparator's NaN relation is not a total order and its
			// result need not be idempotent. Compare the same second operation.
			campaignStableReference(expected)
			if d := independentBitDifference(reflect.ValueOf(actual), reflect.ValueOf(expected), "sorted-again"); d != "" {
				t.Fatalf("n=%d mode=%d: %s", n, mode, d)
			}
		}
	}
	for trial := 0; trial < 96; trial++ {
		n := rng.IntN(8193)
		input := campaignOrderRecords(rng, n, trial%8)
		actual := append([]scaledIncomingAtom(nil), input...)
		expected := append([]scaledIncomingAtom(nil), input...)
		campaignStableReference(expected)
		workspace.stableSortRecords(actual)
		if d := independentBitDifference(reflect.ValueOf(actual), reflect.ValueOf(expected), fmt.Sprintf("trial%d", trial)); d != "" {
			t.Fatal(d)
		}
	}
}
