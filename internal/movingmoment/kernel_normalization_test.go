package movingmoment

import (
	"math"
	"runtime"
	"smp-meso/numerics"
	"testing"
)

//go:noinline
func normalizationHardwareDivide(value, divisor float64) float64 { return value / divisor }

func TestUnitNormalizerPreservesFiniteEncodingsAfterSelectedBLAS(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	rows := make([]float64, 65*71)
	for i := range rows {
		rows[i] = 1. / 71
	}
	numerics.RowGram(make([]float64, 65*65), rows, 65, 71)
	for _, value := range []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, math.Float64frombits(1<<52 - 1), math.Float64frombits(1 << 52), .5, 1, math.MaxFloat64, -math.MaxFloat64} {
		if math.Float64bits(normalizationHardwareDivide(value, 1)) != math.Float64bits(value) {
			t.Fatalf("unit division changed %016x after the selected BLAS call", math.Float64bits(value))
		}
	}
}

func TestCollectUnitNormalizerRetainsRareProbabilityAndNonunitDivision(t *testing.T) {
	for _, leading := range []float64{1, 2, math.NaN()} {
		s := &Solver{Config: Config{DomainMin: -1, DomainMax: 1, Bins: 3}, H: 2. / 3, Mass: []float64{1}, packets: make([][]IncomingAtom, 3), rowPackets: []rawAtom{{X: -.2, UnclippedX: -.2, Prob: leading}, {X: .2, UnclippedX: .2, Prob: math.SmallestNonzeroFloat64}, {X: 0, Prob: math.Copysign(0, -1)}}}
		ledger := Ledger{SourceExpectedFirst: make([]float64, 1), SourceExpectedSecond: make([]float64, 1)}
		if err := s.collectSourcePackets(0, &ledger); err != nil {
			t.Fatal(err)
		}
		var probabilities []float64
		for _, packets := range s.packets {
			for _, packet := range packets {
				probabilities = append(probabilities, packet.Prob)
			}
		}
		switch {
		case leading == 1:
			if len(probabilities) != 2 || probabilities[0] != 1 || math.Float64bits(probabilities[1]) != math.Float64bits(math.SmallestNonzeroFloat64) {
				t.Fatalf("unit normalizer changed positive tail: %v", probabilities)
			}
		case leading == 2:
			if len(probabilities) != 1 || probabilities[0] != 1 || ledger.MaxProbabilityNormalization != 1 {
				t.Fatalf("nonunit normalizer skipped division: %v", probabilities)
			}
		default:
			if len(probabilities) != 3 {
				t.Fatalf("nonfinite normalizer changed row length: %v", probabilities)
			}
			for _, p := range probabilities {
				if !math.IsNaN(p) {
					t.Fatalf("nonfinite normalizer bypassed division: %v", probabilities)
				}
			}
		}
	}
}
