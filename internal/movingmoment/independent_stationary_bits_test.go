package movingmoment

// This gate deliberately compares private compensated ledger fields and every
// float bit; JSON parity is not sufficient for stationary replay.
import (
	"fmt"
	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/blas/gonum"
	"math"
	"reflect"
	"smp-meso/numerics"
	"testing"
)

func independentCompareStationaryState(t *testing.T, got, want *Solver, label string) {
	t.Helper()
	for _, pair := range []struct {
		name      string
		got, want any
	}{
		{"X", got.X, want.X}, {"Mass", got.Mass, want.Mass}, {"Edge", got.Edge, want.Edge},
		{"LastLedger", got.LastLedger, want.LastLedger},
		{"LastTransition", *got.LastTransition, *want.LastTransition},
		{"RewiringRoundoff", got.RewiringRoundoff, want.RewiringRoundoff},
	} {
		if d := independentBitDifference(reflect.ValueOf(pair.got), reflect.ValueOf(pair.want), label+"."+pair.name); d != "" {
			t.Fatal(d)
		}
	}
	// Independent of stationaryDiagnostics' hand-maintained field list.
	a, b := reflect.ValueOf(got).Elem(), reflect.ValueOf(want).Elem()
	typ := a.Type()
	for i := 0; i < a.NumField(); i++ {
		if typ.Field(i).PkgPath != "" {
			continue
		}
		switch a.Field(i).Kind() {
		case reflect.Float64, reflect.Int, reflect.Int64, reflect.Uint64:
			if d := independentBitDifference(a.Field(i), b.Field(i), label+"."+typ.Field(i).Name); d != "" {
				t.Fatal(d)
			}
		}
	}
}

func TestIndependentStationaryPrivateBitsAcrossWorkersAndBounds(t *testing.T) {
	selected := blas64.Implementation()
	defer blas64.Use(selected)
	blas64.Use(gonum.Implementation{})
	for _, workers := range []int{1, 2, 4} {
		t.Setenv("MOMENT_COMPRESSION_WORKERS", fmt.Sprint(workers))
		t.Setenv("MOMENT_TRANSPORT_WORKERS", fmt.Sprint(workers))
		for _, bounds := range []string{"", "incoming_hull", "linear_hull", "source_mean"} {
			for _, dynamics := range []string{"hk", "deffuant"} {
				for _, rec := range []string{"random", "opinion_random", "structure_random_l0"} {
					cfg := Config{DomainMin: -1, DomainMax: 1, Bins: 41, NormalQ: 33, NormalRule: "gauss_hermite", Alpha: 0, Epsilon: .2, Degree: 15, Recommendations: 10, Recommender: rec, Steepness: 4, Support: .4, Dynamics: dynamics, Packets: 2, StructureMode: "histogram_l0", CompressionBounds: bounds}
					got, err := NewSolver(cfg)
					if err != nil {
						t.Fatal(err)
					}
					want, err := NewSolver(cfg)
					if err != nil {
						t.Fatal(err)
					}
					replayed := 0
					for step := 0; step < 12; step++ {
						oldCache := got.stationary
						want.stationary = nil
						if err := got.Step(); err != nil {
							t.Fatal(err)
						}
						if err := want.Step(); err != nil {
							t.Fatal(err)
						}
						if oldCache != nil && got.stationary == oldCache {
							replayed++
						}
						independentCompareStationaryState(t, got, want, fmt.Sprintf("w%d/%s/%s/%s/step%d", workers, bounds, dynamics, rec, step))
					}
					if replayed == 0 {
						t.Fatalf("no actual replay w%d/%s/%s/%s", workers, bounds, dynamics, rec)
					}
				}
			}
		}
	}
}

func TestIndependentStationaryCloneRetainsPrivateIEEEPayloads(t *testing.T) {
	negativeZero := math.Copysign(0, -1)
	nan := math.Float64frombits(0x7ff8000000000042)
	ledger := Ledger{PerBin: []BinLedger{{Bin: 3, Mass: negativeZero}}, SourceExpectedFirst: []float64{negativeZero, nan}, SourceExpectedSecond: []float64{math.SmallestNonzeroFloat64}, SourceProjectedFirst: []float64{nan}, SourceProjectedSecond: []float64{negativeZero}}
	ledger.preSums[1] = compensatedMomentSum{sum: negativeZero, correction: nan}
	ledger.postSums[2] = compensatedMomentSum{sum: nan, correction: negativeZero}
	copy := cloneStationaryLedger(ledger)
	if d := independentBitDifference(reflect.ValueOf(copy), reflect.ValueOf(ledger), "ledger"); d != "" {
		t.Fatal(d)
	}
	copy.PerBin[0].Mass = 1
	copy.SourceExpectedFirst[0] = 1
	copy.SourceExpectedSecond[0] = 1
	copy.SourceProjectedFirst[0] = 1
	copy.SourceProjectedSecond[0] = 1
	if !math.Signbit(ledger.PerBin[0].Mass) || !math.Signbit(ledger.SourceExpectedFirst[0]) || ledger.SourceExpectedSecond[0] != math.SmallestNonzeroFloat64 || math.Float64bits(ledger.SourceProjectedFirst[0]) != math.Float64bits(nan) || !math.Signbit(ledger.SourceProjectedSecond[0]) {
		t.Fatal("cached ledger slices alias exported outputs")
	}
	rows := [][]numerics.TransitionEntry{{{Index: 2, Weight: negativeZero}, {Index: 4, Weight: nan}}}
	rowCopy := cloneStationaryRows(rows)
	if d := independentBitDifference(reflect.ValueOf(rowCopy), reflect.ValueOf(rows), "rows"); d != "" {
		t.Fatal(d)
	}
	rowCopy[0][0].Weight = 1
	if !math.Signbit(rows[0][0].Weight) {
		t.Fatal("cached transition rows alias exported outputs")
	}
}
