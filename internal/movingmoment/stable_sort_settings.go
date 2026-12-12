package movingmoment

import (
	"fmt"
	"os"
	"strconv"
)

// Compression sort settings are immutable after NewSolver. New solvers use
// auto digits by default. Zero-value workspaces
// retain the original indirect prototype's 8-bit digits / 256-record cutoff.
// -1 denotes auto: 8-bit below 4096 records, otherwise 11-bit.
type radixSortSettings struct {
	digitBits   int
	minRecords  int
	sortedCheck bool
}

func readRadixSortSettings() (radixSortSettings, error) {
	settings := radixSortSettings{digitBits: -1, minRecords: 256}
	if text := os.Getenv("MOMENT_RADIX_BITS"); text == "auto" {
		settings.digitBits = -1
	} else if text != "" {
		value, err := strconv.Atoi(text)
		if err != nil || (value != 6 && value != 8 && value != 11) {
			return settings, fmt.Errorf("MOMENT_RADIX_BITS must be auto, 6, 8, or 11")
		}
		settings.digitBits = value
	}
	if text := os.Getenv("MOMENT_RADIX_MIN_RECORDS"); text != "" {
		value, err := strconv.Atoi(text)
		if err != nil || value < 1 {
			return settings, fmt.Errorf("MOMENT_RADIX_MIN_RECORDS must be a positive integer")
		}
		settings.minRecords = value
	}
	if text := os.Getenv("MOMENT_RADIX_SORTED_CHECK"); text != "" {
		if text != "0" && text != "1" {
			return settings, fmt.Errorf("MOMENT_RADIX_SORTED_CHECK must be 0 or 1")
		}
		settings.sortedCheck = text == "1"
	}
	return settings, nil
}

func (settings radixSortSettings) minimum() int {
	if settings.minRecords == 0 {
		return 256
	}
	return settings.minRecords
}

func (settings radixSortSettings) bitsFor(count int) int {
	if settings.digitBits == 0 {
		return 8
	}
	if settings.digitBits == -1 {
		if count < 4096 {
			return 8
		}
		return 11
	}
	return settings.digitBits
}
