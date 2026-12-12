package movingmoment

// Independent correctness gates. The legacy reference body is separately
// checked byte-for-byte against the archived baseline by the validation driver.
// These tests compare every public compression field, including signed zero,
// counters, entry order, residual order, and fields returned alongside errors.
import (
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"sort"
	"testing"
)

type independentPacketCase struct {
	name        string
	left, right float64
	mass        []float64
	incoming    []IncomingAtom
}

func independentBitDifference(a, b reflect.Value, path string) string {
	if a.Type() != b.Type() {
		return path + ": type differs"
	}
	switch a.Kind() {
	case reflect.Float64:
		if math.Float64bits(a.Float()) != math.Float64bits(b.Float()) {
			return fmt.Sprintf("%s: %016x != %016x (%g != %g)", path, math.Float64bits(a.Float()), math.Float64bits(b.Float()), a.Float(), b.Float())
		}
	case reflect.Struct:
		for i := 0; i < a.NumField(); i++ {
			if d := independentBitDifference(a.Field(i), b.Field(i), path+"."+a.Type().Field(i).Name); d != "" {
				return d
			}
		}
	case reflect.Array, reflect.Slice:
		if a.Kind() == reflect.Slice && a.IsNil() != b.IsNil() {
			return path + ": nil/empty slice differs"
		}
		if a.Len() != b.Len() {
			return fmt.Sprintf("%s: lengths %d != %d", path, a.Len(), b.Len())
		}
		for i := 0; i < a.Len(); i++ {
			if d := independentBitDifference(a.Index(i), b.Index(i), fmt.Sprintf("%s[%d]", path, i)); d != "" {
				return d
			}
		}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		if a.Int() != b.Int() {
			return fmt.Sprintf("%s: %d != %d", path, a.Int(), b.Int())
		}
	default:
		panic("independent comparison must explicitly support " + a.Kind().String())
	}
	return ""
}

func independentCompareCase(t testing.TB, c independentPacketCase, hull bool, actualWorkspace, legacyWorkspace *compressionWorkspace) {
	t.Helper()
	oldMass := append([]float64(nil), c.mass...)
	oldIncoming := append([]IncomingAtom(nil), c.incoming...)
	got, err := compressBin(c.left, c.right, c.mass, c.incoming, hull, actualWorkspace)
	want, wantErr := campaignBaselineCompressBin(c.left, c.right, c.mass, c.incoming, hull, legacyWorkspace)
	if fmt.Sprint(err) != fmt.Sprint(wantErr) {
		t.Fatalf("%s hull=%v error differs: actual=%v legacy=%v", c.name, hull, err, wantErr)
	}
	if d := independentBitDifference(reflect.ValueOf(got), reflect.ValueOf(want), "BinCompression"); d != "" {
		t.Fatalf("%s hull=%v %s\nleft=%g right=%g\nmass=%#v\nincoming=%#v", c.name, hull, d, c.left, c.right, c.mass, c.incoming)
	}
	if d := independentBitDifference(reflect.ValueOf(c.mass), reflect.ValueOf(oldMass), "input.mass"); d != "" {
		t.Fatal(c.name + ": input mutation: " + d)
	}
	if d := independentBitDifference(reflect.ValueOf(c.incoming), reflect.ValueOf(oldIncoming), "input.incoming"); d != "" {
		t.Fatal(c.name + ": input mutation: " + d)
	}
}

func independentVariants(c independentPacketCase) []independentPacketCase {
	clone := func(name string) independentPacketCase {
		return independentPacketCase{name: c.name + "/" + name, left: c.left, right: c.right,
			mass: append([]float64(nil), c.mass...), incoming: append([]IncomingAtom(nil), c.incoming...)}
	}
	result := []independentPacketCase{clone("original")}
	reverse := clone("reversed-packets")
	for i, j := 0, len(reverse.incoming)-1; i < j; i, j = i+1, j-1 {
		reverse.incoming[i], reverse.incoming[j] = reverse.incoming[j], reverse.incoming[i]
	}
	result = append(result, reverse)
	sorted := clone("stable-position-order")
	sort.SliceStable(sorted.incoming, func(i, j int) bool { return sorted.incoming[i].X < sorted.incoming[j].X })
	result = append(result, sorted)
	reflected := clone("reflected-preserving-record-order")
	reflected.left, reflected.right = -c.right, -c.left
	for i := range reflected.incoming {
		reflected.incoming[i].X = -reflected.incoming[i].X
	}
	result = append(result, reflected)
	permuted := clone("reverse-source-labels")
	for i, j := 0, len(permuted.mass)-1; i < j; i, j = i+1, j-1 {
		permuted.mass[i], permuted.mass[j] = permuted.mass[j], permuted.mass[i]
	}
	for i := range permuted.incoming {
		permuted.incoming[i].Source = len(permuted.mass) - 1 - permuted.incoming[i].Source
	}
	result = append(result, permuted)
	return result
}

func independentEdgeCases() []independentPacketCase {
	negzero := math.Copysign(0, -1)
	u := math.SmallestNonzeroFloat64
	probabilities := []float64{0, negzero, u, 2 * u, 0x1p-1022, 0x1p-1000, 0x1p-53, .1, .2, .3, .5, math.Nextafter(1, 0), 1}
	masses := []float64{0, negzero, u, 2 * u, 0x1p-1022, 0x1p-1000, .125, .25, 1}
	result := []independentPacketCase{{name: "empty", left: -1, right: 1, mass: []float64{1}}}
	for _, support := range [][]float64{{negzero}, {0}, {-.4}, {-.4, .2}, {.2, -.4}, {-1, 1}, {negzero, 0}, {-u, u}, {-.6, 0, .6}} {
		c := independentPacketCase{name: fmt.Sprintf("supports-%x", support), left: -1, right: 1, mass: append([]float64(nil), masses...)}
		for i := 0; i < 91; i++ {
			c.incoming = append(c.incoming, IncomingAtom{Source: (i*7 + 3) % len(masses), X: support[(i*5+1)%len(support)], Prob: probabilities[(i*3+2)%len(probabilities)]})
		}
		result = append(result, c)
		// Conditional probabilities of a zero-mass source must still be
		// routed like the legacy sort. Off-support coordinates force fallback.
		off := c
		off.name += "/off-support-zero-source"
		off.incoming = append(append([]IncomingAtom(nil), c.incoming...), IncomingAtom{Source: 0, X: .79, Prob: .3})
		result = append(result, off)
		off = c
		off.name += "/off-support-zero-probability"
		off.incoming = append(append([]IncomingAtom(nil), c.incoming...), IncomingAtom{Source: 8, X: -.81, Prob: 0})
		result = append(result, off)
	}
	for _, bin := range []int{0, 37, 80, 160} {
		h := 2. / 161
		left, right := -1+float64(bin)*h, -1+float64(bin+1)*h
		faces := []float64{left, right, math.Nextafter(left, math.Inf(-1)), math.Nextafter(right, math.Inf(1))}
		for _, pair := range [][2]int{{0, 1}, {2, 1}, {0, 3}} {
			c := independentPacketCase{name: fmt.Sprintf("physical-faces-%d-%v", bin, pair), left: left, right: right, mass: []float64{.5, .5, 0, u}}
			for i := 0; i < 40; i++ {
				c.incoming = append(c.incoming, IncomingAtom{Source: i % 4, X: faces[pair[i%2]], Prob: probabilities[(i*5)%len(probabilities)]})
			}
			result = append(result, c)
		}
	}
	result = append(result,
		independentPacketCase{name: "all-positive-products-underflow", left: -1, right: 1, mass: []float64{u, 2 * u}, incoming: []IncomingAtom{{0, -.3, u}, {1, .4, u}, {0, .4, 2 * u}, {1, -.3, 2 * u}}},
		independentPacketCase{name: "all-zero-mass", left: -1, right: 1, mass: []float64{0, negzero}, incoming: []IncomingAtom{{0, -.2, 1}, {1, .4, .5}}},
		independentPacketCase{name: "zero-probability-nan-location-invalid", left: -1, right: 1, mass: []float64{1}, incoming: []IncomingAtom{{0, math.NaN(), 0}}},
		independentPacketCase{name: "negative-probability-invalid", left: -1, right: 1, mass: []float64{1}, incoming: []IncomingAtom{{0, 0, -u}}},
		independentPacketCase{name: "invalid-source", left: -1, right: 1, mass: []float64{1}, incoming: []IncomingAtom{{1, 0, .5}}},
		independentPacketCase{name: "negative-source-mass-invalid", left: -1, right: 1, mass: []float64{-u}, incoming: []IncomingAtom{{0, 0, .5}}},
	)
	return result
}

func independentRandomCase(rng *rand.Rand, index int) independentPacketCase {
	nsource := 1 + rng.IntN(23)
	count := rng.IntN(192)
	left := -1 + float64(rng.IntN(7))/4
	right := left + .25
	center := left + (right-left)/2
	support := []float64{left + .25*(right-left), left + .75*(right-left)}
	mode := index % 5
	if mode == 0 {
		support[1] = support[0]
	}
	if mode == 2 {
		support[0], support[1] = support[1], support[0]
	}
	c := independentPacketCase{name: fmt.Sprintf("seeded-%04d-mode%d", index, mode), left: left, right: right, mass: make([]float64, nsource)}
	for i := range c.mass {
		switch rng.IntN(10) {
		case 0:
			c.mass[i] = 0
		case 1:
			c.mass[i] = math.Copysign(0, -1)
		case 2:
			c.mass[i] = math.Ldexp(float64(1+rng.IntN(11)), -1074)
		case 3:
			c.mass[i] = math.Ldexp(.5+rng.Float64()/2, -1000-rng.IntN(74))
		default:
			c.mass[i] = math.Ldexp(.5+rng.Float64()/2, -rng.IntN(31))
		}
	}
	for i := 0; i < count; i++ {
		x := support[rng.IntN(2)]
		if mode == 3 && i%7 == 0 {
			x = center
		}
		p := rng.Float64()
		switch rng.IntN(9) {
		case 0:
			p = 0
		case 1:
			p = math.Copysign(0, -1)
		case 2:
			p = math.SmallestNonzeroFloat64
		case 3:
			p = math.Ldexp(.5+rng.Float64()/2, -1020-rng.IntN(54))
		}
		if mode == 4 && p == 0 {
			x = center // Zero-weight off-support fallback must not be filtered.
		}
		c.incoming = append(c.incoming, IncomingAtom{Source: rng.IntN(nsource), X: x, Prob: p})
	}
	return c
}

func TestIndependentAccelerationPacketFieldsAndMetamorphisms(t *testing.T) {
	var actual, legacy compressionWorkspace
	for _, c := range independentEdgeCases() {
		for _, variant := range independentVariants(c) {
			for _, hull := range []bool{false, true} {
				independentCompareCase(t, variant, hull, &actual, &legacy)
			}
		}
	}
}

func TestIndependentAccelerationSeededPacketFuzz(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x8e9913d4a29f, 0x4f2071bc9d11))
	var actual, legacy compressionWorkspace
	for i := 0; i < 2048; i++ {
		c := independentRandomCase(rng, i)
		variants := []independentPacketCase{c}
		if i < 128 {
			variants = independentVariants(c)
		}
		for _, variant := range variants {
			for _, hull := range []bool{false, true} {
				independentCompareCase(t, variant, hull, &actual, &legacy)
			}
		}
	}
}

func FuzzIndependentAccelerationPacketFields(f *testing.F) {
	for _, seed := range []uint64{0, 1, 0xff, 0x100000000, 0x123456789abcdef, ^uint64(0)} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, seed uint64) {
		rng := rand.New(rand.NewPCG(seed, seed^0xe571f493ab2019))
		c := independentRandomCase(rng, int(seed%10000))
		var actual, legacy compressionWorkspace
		independentCompareCase(t, c, false, &actual, &legacy)
		independentCompareCase(t, c, true, &actual, &legacy)
	})
}

// All optional numerical bounds must retain their own baseline behavior.
// This does not compare different bounds to one another.
func TestIndependentAccelerationAllBounds(t *testing.T) {
	type compressor func(float64, float64, []float64, []IncomingAtom, *compressionWorkspace) (BinCompression, error)
	bounds := []struct {
		name              string
		actual, reference compressor
	}{
		{"physical", func(l, r float64, m []float64, p []IncomingAtom, w *compressionWorkspace) (BinCompression, error) {
			return compressBin(l, r, m, p, false, w)
		}, func(l, r float64, m []float64, p []IncomingAtom, w *compressionWorkspace) (BinCompression, error) {
			return campaignBaselineCompressBin(l, r, m, p, false, w)
		}},
		{"incoming_hull", func(l, r float64, m []float64, p []IncomingAtom, w *compressionWorkspace) (BinCompression, error) {
			return compressBin(l, r, m, p, true, w)
		}, func(l, r float64, m []float64, p []IncomingAtom, w *compressionWorkspace) (BinCompression, error) {
			return campaignBaselineCompressBin(l, r, m, p, true, w)
		}},
		{"linear_hull", compressBinLinearHull, campaignBaselineLinearHull},
		{"source_mean", compressBinSourceMean, campaignBaselineSourceMean},
	}
	cases := independentEdgeCases()
	rng := rand.New(rand.NewPCG(0x774a9a1371, 0x5ba92507c))
	for i := 0; i < 512; i++ {
		cases = append(cases, independentRandomCase(rng, i))
	}
	for _, bound := range bounds {
		var actual, reference compressionWorkspace
		for _, c := range cases {
			got, e := bound.actual(c.left, c.right, c.mass, c.incoming, &actual)
			want, f := bound.reference(c.left, c.right, c.mass, c.incoming, &reference)
			if fmt.Sprint(e) != fmt.Sprint(f) {
				t.Fatalf("%s/%s errors differ %v / %v", bound.name, c.name, e, f)
			}
			if d := independentBitDifference(reflect.ValueOf(got), reflect.ValueOf(want), bound.name); d != "" {
				t.Fatalf("%s/%s: %s", bound.name, c.name, d)
			}
		}
	}
}

// This explicitly poisons reusable storage instead of trusting fresh zeroes.
// It also interrupts validation mid-row, then reuses the same workspaces.
func TestIndependentAccelerationPoisonedWorkspace(t *testing.T) {
	var actual, reference compressionWorkspace
	poison := func(w *compressionWorkspace, n int) {
		w.records = make([]scaledIncomingAtom, n)
		for i := range w.records {
			w.records[i] = scaledIncomingAtom{IncomingAtom: IncomingAtom{Source: -7, X: math.NaN(), Prob: math.Inf(-1)}, mantissa: math.NaN(), scaledMass: math.NaN(), exponent: int(^uint(0) >> 1)}
		}
	}
	u := math.SmallestNonzeroFloat64
	for cycle := 0; cycle < 8; cycle++ {
		poison(&actual, 2048)
		poison(&reference, 2048)
		for _, n := range []int{1025, 1, 257, 2, 0, 513, 17, 1023, 3} {
			c := independentPacketCase{name: fmt.Sprintf("poisoned-cycle%d-n%d", cycle, n), left: -1, right: 1, mass: []float64{0, .25, u, .75}}
			for i := 0; i < n; i++ {
				p := []float64{0, 1, .25, u, math.Copysign(0, -1)}[(i+cycle)%5]
				c.incoming = append(c.incoming, IncomingAtom{Source: (i + cycle) % 4, X: []float64{-.8, -.1, .3, .8}[i%4], Prob: p})
			}
			independentCompareCase(t, c, false, &actual, &reference)
			independentCompareCase(t, c, true, &actual, &reference)
			if n > 0 {
				invalid := c
				invalid.name += "/interrupted-invalid"
				invalid.incoming = append([]IncomingAtom(nil), c.incoming...)
				invalid.incoming[n/2].Source = 99
				independentCompareCase(t, invalid, false, &actual, &reference)
				independentCompareCase(t, c, false, &actual, &reference)
			}
		}
	}
}
