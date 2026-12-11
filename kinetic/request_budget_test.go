package kinetic

import (
	"encoding/json"
	"math"
	"reflect"
	"smp-meso/numerics"
	"strings"
	"testing"
)

func TestRequestWorkingSetBudget(t *testing.T) {
	for _, method := range []string{"measure", "fokker_planck", "measure_moving"} {
		t.Run(method, func(t *testing.T) {
			r := testRequest("deffuant", method, "random")
			if method == "measure_moving" {
				r = movingRequest("deffuant", "random")
			}
			r.MaxRequestWorkingSetBytes = 1
			if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "limit is 1 bytes") {
				t.Fatalf("lowered budget ignored: %v", err)
			}
			r.OpinionBins = 2000
			if method == "measure_moving" {
				r.OpinionBins = 700
			}
			r.MaxRequestWorkingSetBytes = 0
			if err := r.Validate(); err == nil {
				t.Fatal("large request did not exceed default budget")
			}
			r.MaxRequestWorkingSetBytes = 1 << 30
			data, _ := json.Marshal(r)
			decoded, err := DecodeRequest(data)
			if err != nil || decoded.MaxRequestWorkingSetBytes.Bytes() != 1<<30 {
				t.Fatalf("larger budget rejected or lost: %v", err)
			}
			r.MaxRequestWorkingSetBytes = numerics.WorkingSetBudget(math.MaxInt64)
			r.OpinionBins = math.MaxInt
			if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "overflows") {
				t.Fatalf("larger budget disabled overflow guard: %v", err)
			}
		})
	}
}

func TestAtomicInitializationUsesRequestBudget(t *testing.T) {
	r := movingRequest("deffuant", "random")
	x, mass := []float64{-.2, .2}, []float64{.5, .5}
	r.MaxRequestWorkingSetBytes = 24 // The implicit 2x2 edge alone requires 32 bytes.
	if err := validateAtomicState(x, mass, nil, r); err == nil {
		t.Fatal("atomic initializer ignored lowered request budget")
	}
	r.MaxRequestWorkingSetBytes = 32
	if err := validateAtomicState(x, mass, nil, r); err != nil {
		t.Fatal(err)
	}
}

func TestRequestBudgetChangesAcceptanceOnly(t *testing.T) {
	for _, moving := range []bool{false, true} {
		r := testRequest("deffuant", "measure", "random")
		if moving {
			r = movingRequest("deffuant", "random")
		}
		baseline, err := Run(r)
		if err != nil {
			t.Fatal(err)
		}
		r.MaxRequestWorkingSetBytes = 1 << 30
		larger, err := Run(r)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(baseline.Series, larger.Series) || !reflect.DeepEqual(baseline.Snapshots, larger.Snapshots) || !reflect.DeepEqual(baseline.Summary, larger.Summary) {
			t.Fatal("resource budget changed numerical observations")
		}
	}
}
