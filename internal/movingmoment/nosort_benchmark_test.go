package movingmoment

import (
	"fmt"
	"testing"
)

var noSortBenchmarkSink BinCompression

// This isolated compression benchmark is not a trajectory-speed claim. Run
// serially, separately from the frozen-state profile harness.
func BenchmarkCompressionNoSort(b *testing.B) {
	for _, count := range []int{512, 8192} {
		for distinct := 1; distinct <= 3; distinct++ {
			mass := make([]float64, 16)
			for i := range mass {
				mass[i] = 1. / 16
			}
			input := make([]IncomingAtom, count)
			positions := []float64{-.25, .25, .125}
			for i := range input {
				input[i] = IncomingAtom{Source: (i / distinct) % len(mass), X: positions[i%distinct], Prob: float64(len(mass)) / float64(count)}
			}
			for _, method := range []string{"legacy-sort", "candidate"} {
				b.Run(fmt.Sprintf("records=%d/distinct=%d/%s", count, distinct, method), func(b *testing.B) {
					compress := compressBin
					if method == "legacy-sort" {
						compress = legacySortedCompressBin
					}
					var workspace compressionWorkspace
					if _, err := compress(-.5, .5, mass, input, false, &workspace); err != nil {
						b.Fatal(err)
					}
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						var err error
						noSortBenchmarkSink, err = compress(-.5, .5, mass, input, false, &workspace)
						if err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
