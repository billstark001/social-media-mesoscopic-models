package numerics

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// WorkingSetBudget is a per-request estimated working-set limit in bytes.
// Its Go zero value selects MaxRequestWorkingSetBytes. In JSON, omission
// selects that default; an explicitly supplied value must be a positive int64.
// Copying a request copies its limit, without process-wide mutable state.
type WorkingSetBudget int64

func (budget *WorkingSetBudget) UnmarshalJSON(data []byte) error {
	var value int64
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return fmt.Errorf("max_request_working_set_bytes must be a positive int64 byte count")
	}
	if err := json.Unmarshal(data, &value); err != nil {
		return fmt.Errorf("max_request_working_set_bytes must be a positive int64 byte count: %w", err)
	}
	if value <= 0 {
		return fmt.Errorf("max_request_working_set_bytes must be positive, got %d", value)
	}
	*budget = WorkingSetBudget(value)
	return nil
}

func (budget WorkingSetBudget) Validate() error {
	if budget < 0 {
		return fmt.Errorf("max_request_working_set_bytes must be nonnegative in Go (zero selects the default), got %d", budget)
	}
	return nil
}

// Bytes resolves the Go zero value to the unchanged 512 MiB default.
func (budget WorkingSetBudget) Bytes() int64 {
	if budget == 0 {
		return MaxRequestWorkingSetBytes
	}
	return int64(budget)
}

func (budget WorkingSetBudget) CheckFloat64Budget(name string, elements int) error {
	if err := budget.Validate(); err != nil {
		return err
	}
	limit := budget.Bytes()
	// Divide the limit rather than multiplying elements, so raising the limit
	// to MaxInt64 cannot overflow the byte-count comparison.
	if elements < 0 || int64(elements) > limit/8 {
		return fmt.Errorf("%s requires an estimated %d float64 values; limit is %d bytes", name, elements, limit)
	}
	return nil
}
