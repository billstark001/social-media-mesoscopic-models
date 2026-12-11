package paired

import (
	"encoding/json"
	"math"
	"smp-meso/config"
	"smp-meso/numerics"
	"strings"
	"testing"
)

func TestRequestWorkingSetBudgetAndLiftedPropagation(t *testing.T) {
	r := fixture(t).Cases[0].Request
	data, _ := json.Marshal(r)
	if _, err := DecodeRequest(data); err != nil {
		t.Fatalf("omitted optional budget rejected: %v", err)
	}
	r.MaxRequestWorkingSetBytes = 1
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "limit is 1 bytes") {
		t.Fatalf("lowered budget ignored: %v", err)
	}
	if got := r.liftedRequest(config.LayerBase, nil).MaxRequestWorkingSetBytes; got != r.MaxRequestWorkingSetBytes {
		t.Fatal("transfer-to-lifted adapter dropped the budget")
	}
	r.OpinionBins = 1000
	r.Workers = 1
	r.MaxRequestWorkingSetBytes = 0
	if err := r.Validate(); err == nil {
		t.Fatal("large transfer request did not exceed default budget")
	}
	r.MaxRequestWorkingSetBytes = numerics.WorkingSetBudget(math.MaxInt64)
	data, _ = json.Marshal(r)
	if _, err := DecodeRequest(data); err != nil {
		t.Fatalf("larger transfer budget rejected: %v", err)
	}
	r.OpinionBins = math.MaxInt
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "overflow") {
		t.Fatalf("larger budget disabled overflow guard: %v", err)
	}
}
