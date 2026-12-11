package movingmoment

import (
	"math"
	"reflect"
	"testing"
)

func workspaceCompression(bounds string, left, right float64, mass []float64, incoming []IncomingAtom, workspace *compressionWorkspace) (BinCompression, error) {
	switch bounds {
	case "incoming_hull":
		return compressBin(left, right, mass, incoming, true, workspace)
	case "linear_hull":
		return compressBinLinearHull(left, right, mass, incoming, workspace)
	case "source_mean":
		return compressBinSourceMean(left, right, mass, incoming, workspace)
	default:
		return compressBin(left, right, mass, incoming, false, workspace)
	}
}

func TestCompressionWorkspaceReuseKeepsOwnedResults(t *testing.T) {
	fixtures := []struct {
		mass     []float64
		incoming []IncomingAtom
	}{
		{[]float64{.2, .3, .5}, []IncomingAtom{{0, -.45, .2}, {0, -.12, .3}, {0, .31, .5}, {1, -.3, .4}, {1, .11, .6}, {2, .02, .25}, {2, .42, .75}}},
		{[]float64{.3, .7}, []IncomingAtom{{0, -.2, 1}, {1, .2, 1}}},
		{[]float64{0, 1}, []IncomingAtom{{0, .1, 1}, {1, .1, 1}}},
		{[]float64{math.SmallestNonzeroFloat64, 1}, []IncomingAtom{{0, -.2, .1}, {0, .1, .4}, {0, .2, .5}, {1, .3, 1}}},
		{[]float64{1}, nil},
	}
	for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
		t.Run(bounds, func(t *testing.T) {
			var reused compressionWorkspace
			var retained, saved BinCompression
			for pass := 0; pass < 2; pass++ {
				for index, fixture := range fixtures {
					var fresh compressionWorkspace
					want, err := workspaceCompression(bounds, -.5, .5, fixture.mass, fixture.incoming, &fresh)
					if err != nil {
						t.Fatal(err)
					}
					got, err := workspaceCompression(bounds, -.5, .5, fixture.mass, fixture.incoming, &reused)
					if err != nil {
						t.Fatal(err)
					}
					if !reflect.DeepEqual(got, want) {
						t.Fatalf("pass %d fixture %d retained stale accumulator state", pass, index)
					}
					if pass == 0 && index == 0 {
						retained, saved = got, got
						saved.Entries = append([]CompressionEntry(nil), got.Entries...)
						saved.Residuals = append([]SourceProjectionResidual(nil), got.Residuals...)
					}
				}
			}
			if !reflect.DeepEqual(retained, saved) {
				t.Fatal("workspace reuse mutated a previously returned compression")
			}
		})
	}
}

func TestCompressionWorkerScratchIsBoundedByWorkerCount(t *testing.T) {
	s, err := newFixtureSolver(Config{Bins: 9})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.preparePhysicalPackets(); err != nil {
		t.Fatal(err)
	}
	results, errors := s.collectBinCompressions(2)
	if len(s.compressionWorkspaces) != 2 {
		t.Fatalf("got %d scratch workspaces for two workers", len(s.compressionWorkspaces))
	}
	packets := 0
	for _, incoming := range s.packets {
		packets += len(incoming)
	}
	if len(s.compressionRecords) != packets || cap(s.compressionRecords) != packets {
		t.Fatalf("record arena holds %d/%d entries for %d incoming packets", len(s.compressionRecords), cap(s.compressionRecords), packets)
	}
	for i, err := range errors {
		if err != nil {
			t.Fatalf("bin %d: %v", i, err)
		}
	}
	saved := make([][]CompressionEntry, len(results))
	for i := range results {
		saved[i] = append([]CompressionEntry(nil), results[i].Entries...)
	}
	s.collectBinCompressions(2)
	if cap(s.compressionRecords) != packets {
		t.Fatal("repeated compression grew the arena for unchanged incoming packets")
	}
	for i := range results {
		if !reflect.DeepEqual(results[i].Entries, saved[i]) {
			t.Fatalf("worker scratch overwrote retained bin %d entries", i)
		}
	}
}

func TestCompressionRecordArenaDoesNotAccumulateWorkerPeaks(t *testing.T) {
	s := &Solver{Config: Config{Bins: 3, DomainMin: -1, DomainMax: 1}, H: 2. / 3, Mass: []float64{.5, .5, 0, 0, 0, 0}, packets: make([][]IncomingAtom, 3)}
	const packets = 12
	for _, bin := range []int{0, 2, 1, 0} {
		for i := range s.packets {
			s.packets[i] = nil
		}
		center := s.Config.DomainMin + (float64(bin)+.5)*s.H
		for i := 0; i < packets; i++ {
			s.packets[bin] = append(s.packets[bin], IncomingAtom{Source: i % 2, X: center + float64(i%3-1)*s.H/10, Prob: 1. / 6})
		}
		_, errors := s.collectBinCompressions(2)
		for _, err := range errors {
			if err != nil {
				t.Fatal(err)
			}
		}
		if cap(s.compressionRecords) != packets {
			t.Fatalf("moving packet concentration to bin %d retained %d records, want %d", bin, cap(s.compressionRecords), packets)
		}
	}
}
