package movingmoment

import (
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// Reflection walks every returned field rather than checking only aggregate
// moments. Float bits distinguish signed zero and preserve subnormal evidence.
func noSortAssertBits(t *testing.T, got, want BinCompression) {
	t.Helper()
	var walk func(reflect.Value, reflect.Value, string)
	walk = func(a, b reflect.Value, path string) {
		if a.Type() != b.Type() {
			t.Fatalf("%s: types differ", path)
		}
		switch a.Kind() {
		case reflect.Struct:
			for i := 0; i < a.NumField(); i++ {
				walk(a.Field(i), b.Field(i), path+"."+a.Type().Field(i).Name)
			}
		case reflect.Array, reflect.Slice:
			if a.Kind() == reflect.Slice && a.IsNil() != b.IsNil() {
				t.Fatalf("%s: nil slice differs", path)
			}
			if a.Len() != b.Len() {
				t.Fatalf("%s: lengths %d != %d", path, a.Len(), b.Len())
			}
			for i := 0; i < a.Len(); i++ {
				walk(a.Index(i), b.Index(i), fmt.Sprintf("%s[%d]", path, i))
			}
		case reflect.Float64:
			x, y := math.Float64bits(a.Float()), math.Float64bits(b.Float())
			if x != y {
				t.Fatalf("%s: bits %016x != %016x (%g != %g)", path, x, y, a.Float(), b.Float())
			}
		case reflect.Int:
			if a.Int() != b.Int() {
				t.Fatalf("%s: integers %d != %d", path, a.Int(), b.Int())
			}
		default:
			t.Fatalf("%s: add an explicit comparison for %s", path, a.Kind())
		}
	}
	walk(reflect.ValueOf(got), reflect.ValueOf(want), "BinCompression")
}

func noSortCheck(t *testing.T, left, right float64, mass []float64, input []IncomingAtom, hull bool, work *compressionWorkspace) {
	t.Helper()
	var referenceWorkspace compressionWorkspace
	want, wantErr := legacySortedCompressBin(left, right, mass, input, hull, &referenceWorkspace)
	got, gotErr := compressBin(left, right, mass, input, hull, work)
	if (wantErr == nil) != (gotErr == nil) || (wantErr != nil && wantErr.Error() != gotErr.Error()) {
		t.Fatalf("error differs: got %v, want %v", gotErr, wantErr)
	}
	noSortAssertBits(t, got, want)
}

func TestNoSortCompleteCompressionBits(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	negativeZero := math.Copysign(0, -1)
	cases := []struct {
		name  string
		mass  []float64
		input []IncomingAtom
	}{
		{"empty", []float64{.2, .8}, nil},
		{"one-support-interleaved-sources", []float64{.2, .3, .5}, []IncomingAtom{{2, .125, .25}, {0, .125, .5}, {1, .125, .125}, {0, .125, .25}, {2, .125, .5}}},
		{"two-support-interleaved-sources", []float64{.2, .3, .5}, []IncomingAtom{{2, .25, .25}, {0, -.25, .5}, {1, .25, .125}, {2, -.25, .5}, {0, .25, .25}, {1, -.25, .25}}},
		{"signed-zero-ties", []float64{.5, .5}, []IncomingAtom{{0, negativeZero, .25}, {1, 0, .5}, {0, 0, .5}, {1, negativeZero, .25}}},
		{"signed-zero-plus-positive-support", []float64{.5, .5}, []IncomingAtom{{1, .25, .25}, {0, negativeZero, .5}, {1, 0, .5}, {0, .25, .25}}},
		{"subnormal-products", []float64{tiny, 2 * tiny, 4 * tiny}, []IncomingAtom{{0, -.25, .25}, {1, .25, .25}, {2, -.25, .5}, {0, .25, .5}}},
		{"unequal-positive-exponents", []float64{1, tiny}, []IncomingAtom{{1, .25, .5}, {0, -.25, .5}, {1, -.25, .25}}},
		{"one-positive-zero-source-off-support", []float64{.5, .5, 0}, []IncomingAtom{{2, -.4, .5}, {0, .125, .5}, {2, .4, .25}, {1, .125, .5}, {2, -.3, .125}}},
		{"two-positive-zero-source-off-support", []float64{.5, .5, 0}, []IncomingAtom{{0, -.125, .5}, {2, .4, .5}, {1, .125, .5}, {2, -.4, .25}}},
		{"zero-probability-off-support", []float64{.25, .75}, []IncomingAtom{{0, .4, 0}, {1, -.25, .5}, {0, .25, .5}, {1, negativeZero, negativeZero}}},
		{"cell-faces", []float64{.25, .75}, []IncomingAtom{{1, .5, .5}, {0, -.5, .25}, {1, -.5, .5}, {0, .5, .75}}},
		{"generic-three-supports", []float64{.25, .75}, []IncomingAtom{{0, .25, .5}, {1, -.25, .5}, {0, 0, .25}, {1, .25, .5}}},
	}
	for _, fixture := range cases {
		for _, hull := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/hull=%t", fixture.name, hull), func(t *testing.T) {
				var workspace compressionWorkspace
				noSortCheck(t, -.5, .5, fixture.mass, fixture.input, hull, &workspace)
				reflected := append([]IncomingAtom(nil), fixture.input...)
				for i := range reflected {
					reflected[i].X = -reflected[i].X
				}
				noSortCheck(t, -.5, .5, fixture.mass, reflected, hull, &workspace)
				reversed := append([]IncomingAtom(nil), fixture.input...)
				for i, j := 0, len(reversed)-1; i < j; i, j = i+1, j-1 {
					reversed[i], reversed[j] = reversed[j], reversed[i]
				}
				noSortCheck(t, -.5, .5, fixture.mass, reversed, hull, &workspace)
			})
		}
	}
}

func TestNoSortGeneratedCompressionBitsAndWorkspaceReuse(t *testing.T) {
	rng := rand.New(rand.NewSource(20261212))
	var workspace compressionWorkspace
	for fixture := 0; fixture < 250; fixture++ {
		mass := make([]float64, 6)
		for i := range mass {
			switch rng.Intn(8) {
			case 0:
				mass[i] = 0
			case 1:
				mass[i] = math.SmallestNonzeroFloat64 * float64(1+rng.Intn(4))
			default:
				mass[i] = math.Ldexp(float64(1+rng.Intn(8)), -rng.Intn(30))
			}
		}
		support := []float64{-.25, .25, .125}[:1+fixture%3]
		input := make([]IncomingAtom, 1+rng.Intn(48))
		for i := range input {
			probability := math.Ldexp(1, -rng.Intn(30))
			if rng.Intn(8) == 0 {
				probability = 0
			}
			input[i] = IncomingAtom{Source: rng.Intn(len(mass)), X: support[rng.Intn(len(support))], Prob: probability}
		}
		noSortCheck(t, -.5, .5, mass, input, fixture%2 == 0, &workspace)
	}
}

func TestNoSortInvalidInputsRetainErrorsAndPartialFields(t *testing.T) {
	cases := [][]IncomingAtom{
		{{-1, 0, 1}}, {{1, 0, 1}}, {{0, 0, -1}}, {{0, math.NaN(), 1}}, {{0, 1, 1}},
	}
	for _, input := range cases {
		var workspace compressionWorkspace
		noSortCheck(t, -.5, .5, []float64{1}, input, false, &workspace)
	}
}
