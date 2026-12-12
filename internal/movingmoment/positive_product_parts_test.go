package movingmoment

import (
	"math"
	"math/rand"
	"testing"
)

func TestPositiveProductPartsMatchesFrexpBits(t *testing.T) {
	rng := rand.New(rand.NewSource(938614))
	values := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, math.Nextafter(math.SmallestNonzeroFloat64, 1), math.Float64frombits(1<<52 - 1), math.Float64frombits(1 << 52), .5, 1, 2, math.MaxFloat64, math.Inf(1), math.NaN()}
	check := func(a, b float64) {
		t.Helper()
		want, exponent := 0., 0
		if a != 0 && b != 0 {
			ma, ea := math.Frexp(a)
			mb, eb := math.Frexp(b)
			want, exponent = ma*mb, ea+eb
			if want < .5 {
				want *= 2
				exponent--
			}
		}
		got, gotExponent := positiveProductParts(a, b)
		if math.Float64bits(got) != math.Float64bits(want) || gotExponent != exponent {
			t.Fatalf("parts(%016x,%016x): got (%016x,%d), want (%016x,%d)", math.Float64bits(a), math.Float64bits(b), math.Float64bits(got), gotExponent, math.Float64bits(want), exponent)
		}
	}
	for _, a := range values {
		for _, b := range values {
			check(a, b)
		}
	}
	for i := 0; i < 100000; i++ {
		a, b := math.Float64frombits(rng.Uint64()), math.Float64frombits(rng.Uint64())
		check(a, b)
	}
}
