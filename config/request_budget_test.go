package config

import (
	"encoding/json"
	"math"
	"smp-meso/numerics"
	"strings"
	"testing"
)

func TestRequestWorkingSetBudget(t *testing.T) {
	r := validRequest()
	if err := r.Validate(); err != nil {
		t.Fatal(err)
	}
	r.MaxRequestWorkingSetBytes = 1
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "limit is 1 bytes") {
		t.Fatalf("lowered request budget ignored: %v", err)
	}
	r.OpinionBins = 2000
	r.MaxRequestWorkingSetBytes = 0
	if err := r.Validate(); err == nil {
		t.Fatal("large lifted request did not exceed default budget")
	}
	r.MaxRequestWorkingSetBytes = 1 << 30
	data, _ := json.Marshal(r)
	decoded, err := DecodeRequest(data)
	if err != nil || decoded.MaxRequestWorkingSetBytes.Bytes() != 1<<30 {
		t.Fatalf("explicit larger budget rejected or lost: %v", err)
	}
	r.MaxRequestWorkingSetBytes = numerics.WorkingSetBudget(math.MaxInt64)
	r.OpinionBins = math.MaxInt
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "overflow") {
		t.Fatalf("larger budget disabled overflow validation: %v", err)
	}
	if err := validRequest().Validate(); err != nil {
		t.Fatalf("another request's default was changed: %v", err)
	}
}
