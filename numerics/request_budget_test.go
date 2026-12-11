package numerics

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestWorkingSetBudgetJSONAndBoundaries(t *testing.T) {
	for _, text := range []string{"0", "-1", "null", "1.5", `"1024"`, "9223372036854775808"} {
		var budget WorkingSetBudget
		if err := json.Unmarshal([]byte(text), &budget); err == nil {
			t.Fatalf("invalid byte budget %s accepted", text)
		}
	}
	for _, limit := range []int64{1, 16, MaxRequestWorkingSetBytes, MaxRequestWorkingSetBytes + 8, math.MaxInt64} {
		budget := WorkingSetBudget(limit)
		data, err := json.Marshal(budget)
		if err != nil {
			t.Fatal(err)
		}
		var decoded WorkingSetBudget
		if err := json.Unmarshal(data, &decoded); err != nil || decoded.Bytes() != limit {
			t.Fatalf("byte limit %d did not round trip: %v", limit, err)
		}
		if err := budget.CheckFloat64Budget("boundary", int(limit/8)); err != nil {
			t.Fatal(err)
		}
		if err := budget.CheckFloat64Budget("boundary", int(limit/8)+1); err == nil {
			t.Fatalf("limit %d allowed the next float64", limit)
		}
		if err := budget.CheckFloat64Budget("negative dimensions", -1); err == nil {
			t.Fatal("negative element count accepted")
		}
	}
	if err := WorkingSetBudget(-1).Validate(); err == nil {
		t.Fatal("negative Go byte budget accepted")
	}
	if WorkingSetBudget(0).Bytes() != 512<<20 {
		t.Fatal("zero-value/default budget changed")
	}
	if err := CheckFloat64Budget("legacy default", int(MaxRequestWorkingSetBytes/8)+1); err == nil || !strings.Contains(err.Error(), "536870912 bytes") {
		t.Fatalf("legacy default check changed: %v", err)
	}
}
