package movingmoment

// compressionWorkspace belongs to one compression worker. During solver
// stepping its records are that worker's exclusive slot in one shared arena;
// bins assigned to the worker reuse the slot sequentially. No returned result
// aliases this slot, the index scratch, or the per-source accumulators.
// Standalone compression calls allocate their own records. Accumulators are
// worker-owned. Returned entries and residuals always remain independently
// owned by each BinCompression.
type compressionWorkspace struct {
	records       []scaledIncomingAtom
	sortIndices   []uint32
	sortScratch   []uint32
	sortKeys      []uint64
	sortCounts    []int
	sortSettings  radixSortSettings
	sums          [5][]compensatedMomentSum
	probabilities [2][]float64
}

func (w *compressionWorkspace) incomingRecords(count int) []scaledIncomingAtom {
	// Retain the original clearing accessor for frozen legacy/oracle callers.
	// Production compressors below use the separate overwrite contract.
	if cap(w.records) < count {
		w.records = make([]scaledIncomingAtom, count)
	} else {
		w.records = w.records[:count]
		clear(w.records)
	}
	return w.records
}

func (w *compressionWorkspace) incomingRecordsOverwrite(count int) []scaledIncomingAtom {
	// Both production packet readers initialize every field, including zero
	// scaledMass. Keep this paired with moments.go and linear_hull.go; do not
	// redirect frozen oracle readers here or their baseline becomes polluted.
	if cap(w.records) < count {
		w.records = make([]scaledIncomingAtom, count)
	} else {
		w.records = w.records[:count]
	}
	return w.records
}

func (w *compressionWorkspace) sourceSums(count int) [5][]compensatedMomentSum {
	for i := range w.sums {
		if cap(w.sums[i]) < count {
			w.sums[i] = make([]compensatedMomentSum, count)
		} else {
			w.sums[i] = w.sums[i][:count]
			clear(w.sums[i])
		}
	}
	return w.sums
}

func (w *compressionWorkspace) sourceProbabilities(count int) [2][]float64 {
	for i := range w.probabilities {
		if cap(w.probabilities[i]) < count {
			w.probabilities[i] = make([]float64, count)
		} else {
			w.probabilities[i] = w.probabilities[i][:count]
			clear(w.probabilities[i])
		}
	}
	return w.probabilities
}
