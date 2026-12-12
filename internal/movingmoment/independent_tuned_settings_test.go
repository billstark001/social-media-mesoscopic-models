package movingmoment

import (
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestIndependentAccelerationIndirectTunedSettings(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x37fb572f1, 0x2fd192874))
	for _, sortedCheck := range []bool{false, true} {
		for _, bits := range []int{6, 8, 11, -1} {
			for _, minimum := range []int{1, 256, 512, 1024} {
				var workspace compressionWorkspace
				workspace.sortSettings = radixSortSettings{digitBits: bits, minRecords: minimum, sortedCheck: sortedCheck}
				for _, n := range []int{0, 1, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097} {
					for _, mode := range []int{0, 1, 2, 5, 6, 7, 8} {
						input := campaignOrderRecords(rng, n, mode)
						actual := append([]scaledIncomingAtom(nil), input...)
						expected := append([]scaledIncomingAtom(nil), input...)
						campaignStableReference(expected)
						workspace.stableSortRecords(actual)
						if d := independentBitDifference(reflect.ValueOf(actual), reflect.ValueOf(expected), "configured-records"); d != "" {
							t.Fatalf("digitBits=%d min=%d n=%d mode=%d: %s", bits, minimum, n, mode, d)
						}
					}
				}
			}
		}
	}
}
