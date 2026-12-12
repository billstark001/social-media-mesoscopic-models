package movingmoment

import (
	"math"
	"math/rand"
	"testing"
)

func TestNonnegativeCompensatedMomentSumMatchesGeneralBits(t *testing.T) {
	rng := rand.New(rand.NewSource(18637))
	for batch := 0; batch < 256; batch++ {
		var general, positive compensatedMomentSum
		for leaf := 0; leaf < 1024; leaf++ {
			x := math.Ldexp(rng.Float64(), rng.Intn(2100)-1074)
			if leaf%17 == 0 {
				x = math.Copysign(0, -1)
			}
			general.Add(x)
			positive.AddNonnegative(x)
			if math.Float64bits(general.sum) != math.Float64bits(positive.sum) || math.Float64bits(general.correction) != math.Float64bits(positive.correction) {
				t.Fatalf("batch %d leaf %d differs: general %+v, positive %+v", batch, leaf, general, positive)
			}
		}
	}
	var general, positive compensatedMomentSum
	for _, x := range []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, math.MaxFloat64, math.MaxFloat64, 0, math.Inf(1), math.NaN()} {
		general.Add(x)
		positive.AddNonnegative(x)
		if math.Float64bits(general.sum) != math.Float64bits(positive.sum) || math.Float64bits(general.correction) != math.Float64bits(positive.correction) {
			t.Fatalf("nonfinite leaf %g differs: general %+v, positive %+v", x, general, positive)
		}
	}
}
