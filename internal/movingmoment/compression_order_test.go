package movingmoment

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// These fingerprints were recorded from the stable-sort implementation. JSON
// preserves every finite binary64 value, including the sign of zero, and owns
// the entire result: moments, entries, residuals and underflow diagnostics.
func TestCompressionOrderingMatchesStableSort(t *testing.T) {
	rng := rand.New(rand.NewSource(237))
	mass := []float64{.1, .2, .3, .4, 0, math.SmallestNonzeroFloat64}
	var one, two []IncomingAtom
	for i := 0; i < 2048; i++ {
		source := rng.Intn(len(mass))
		probability := math.Ldexp(rng.Float64(), -rng.Intn(1100))
		one = append(one, IncomingAtom{source, .125, probability})
		x := -.25
		if rng.Intn(2) == 0 {
			x = .375
		}
		two = append(two, IncomingAtom{source, x, probability})
	}
	fixtures := []struct {
		name     string
		mass     []float64
		incoming []IncomingAtom
	}{
		{"one", mass, one},
		{"two", mass, two},
		{"signed_zero", []float64{.25, .75, 0}, []IncomingAtom{{1, math.Copysign(0, -1), .2}, {0, 0, .3}, {2, 0, .5}, {1, 0, .7}, {0, math.Copysign(0, -1), .6}}},
		{"off_support_zero_mass", []float64{.25, .75, 0}, []IncomingAtom{{2, .45, .8}, {0, -.25, .1}, {2, -.45, .1}, {1, .25, .9}, {2, 0, .4}, {0, .25, .8}}},
		{"off_support_zero_probability", []float64{.25, .75}, []IncomingAtom{{0, .45, 0}, {0, -.25, .1}, {0, -.45, 0}, {1, .25, .9}, {1, 0, 0}, {0, .25, .8}}},
		{"one_off_support", []float64{0, 1}, []IncomingAtom{{0, -.25, .3}, {1, .25, 1}, {0, .25, .6}, {0, .4, .1}}},
		{"subnormal", []float64{math.SmallestNonzeroFloat64, 1}, []IncomingAtom{{0, -.25, .1}, {0, .25, .9}, {1, -.25, math.SmallestNonzeroFloat64}, {1, .25, 1}}},
		{"three", []float64{.2, .3, .5}, []IncomingAtom{{0, .4, .2}, {1, -.2, .3}, {0, .1, .4}, {2, -.2, .5}, {1, .4, .6}}},
	}
	want := map[string]string{
		"one/hull=false":                          "4a8aeea81d1cf87199cff88e700f4acd733c6f2b0186ba304c64d0895d8caa5b",
		"one/hull=true":                           "d7f578db0fa94526cd607825a77ca25b5ba0e00eae026bf0ddb60c2cf949bbc7",
		"two/hull=false":                          "78ed8e2f6ac39922756c868e349885c7062e06d01d165778d4a24d8ad55986bf",
		"two/hull=true":                           "480d9ec233f0dcecce54e52517212b8b180f23aa9c7daea96d11dea4840e2279",
		"signed_zero/hull=false":                  "696aa3ed55303de107f3d9c4ea60bb9f1ebe1d8891858dd3f870bc0b337c1a40",
		"signed_zero/hull=true":                   "696aa3ed55303de107f3d9c4ea60bb9f1ebe1d8891858dd3f870bc0b337c1a40",
		"off_support_zero_mass/hull=false":        "bcb5458bf4b7949c0fc2d89683bf8a50517e128e427f89195a088d9cfa30ad88",
		"off_support_zero_mass/hull=true":         "bcb5458bf4b7949c0fc2d89683bf8a50517e128e427f89195a088d9cfa30ad88",
		"off_support_zero_probability/hull=false": "910e881c5fe178c105aba80d051024a37aefa58a75b702567c3e684cdd5bed88",
		"off_support_zero_probability/hull=true":  "910e881c5fe178c105aba80d051024a37aefa58a75b702567c3e684cdd5bed88",
		"one_off_support/hull=false":              "65608f9f4b005b786775cf5655502f5429f183c9d8285091105ebe9a5b069c3e",
		"one_off_support/hull=true":               "65608f9f4b005b786775cf5655502f5429f183c9d8285091105ebe9a5b069c3e",
		"subnormal/hull=false":                    "bb5cc8d40b9ab989eee6a386c1b371251acf4d0cf8ad72ca17c08ba8f7ac59e1",
		"subnormal/hull=true":                     "bb5cc8d40b9ab989eee6a386c1b371251acf4d0cf8ad72ca17c08ba8f7ac59e1",
		"three/hull=false":                        "6fd3b1c0460ed81a8de9d8460d6afb23d8c5dc75cdf5080b508803ea8a9be3a5",
		"three/hull=true":                         "d0c468c18fdd08e81bb55e0fa9b0a71cde5290c3845f0897eab4a5bcaaadff43",
	}
	for _, fixture := range fixtures {
		for _, hull := range []bool{false, true} {
			name := fmt.Sprintf("%s/hull=%t", fixture.name, hull)
			t.Run(name, func(t *testing.T) {
				var workspace compressionWorkspace
				out, err := compressBin(-.5, .5, fixture.mass, fixture.incoming, hull, &workspace)
				if err != nil {
					t.Fatal(err)
				}
				encoded, err := json.Marshal(out)
				if err != nil {
					t.Fatal(err)
				}
				digest := fmt.Sprintf("%x", sha256.Sum256(encoded))
				if digest != want[name] {
					t.Fatalf("compression changed from stable-sort baseline: got %s, want %s", digest, want[name])
				}
			})
		}
	}
}

func BenchmarkCompressionRepresentable(b *testing.B) {
	for _, positions := range []int{1, 2} {
		b.Run(fmt.Sprintf("positions=%d", positions), func(b *testing.B) {
			mass := make([]float64, 64)
			for i := range mass {
				mass[i] = 1. / float64(len(mass))
			}
			incoming := make([]IncomingAtom, 8192)
			for i := range incoming {
				x := -.25
				if positions == 2 && i%2 == 0 {
					x = .25
				}
				incoming[i] = IncomingAtom{i % len(mass), x, 1. / 128}
			}
			var workspace compressionWorkspace
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := compressBin(-.5, .5, mass, incoming, false, &workspace); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
