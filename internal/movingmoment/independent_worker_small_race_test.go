package movingmoment

import (
	"reflect"
	"testing"
)

// Deliberately tiny: this is the only scheduler/alias gate intended for
// -race. Do not race-instrument the multi-million-packet full-state fixtures.
func TestIndependentAccelerationWorkerSmallRace(t *testing.T) {
	base := []int{3, 0, 7, 1, 9, 0, 2, 1, 0}
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		s := independentArenaFixture(bounds, base, 0)
		retained := []BinCompression{}
		snapshots := []BinCompression{}
		P := 0
		for _, n := range base {
			P += n
		}
		for pass := 0; pass < 8; pass++ {
			counts := make([]int, len(base))
			for bin := range counts {
				counts[bin] = base[(bin+pass)%len(base)]
			}
			s.packets = independentArenaFixture(bounds, counts, pass).packets
			results, errors := s.collectBinCompressions(4)
			independentArenaCompare(t, s, results, errors)
			independentArenaAssertSlots(t, s, counts, 4, P)
			for _, out := range results {
				retained = append(retained, out)
				snapshots = append(snapshots, independentArenaClone(out))
			}
			independentArenaPoison(s)
			for i := range retained {
				if d := independentBitDifference(reflect.ValueOf(retained[i]), reflect.ValueOf(snapshots[i]), "race-retained"); d != "" {
					t.Fatal(d)
				}
			}
		}
	}
}
