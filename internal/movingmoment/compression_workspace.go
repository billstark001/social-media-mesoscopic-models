package movingmoment

// compressionWorkspace belongs to one compression worker. During solver
// stepping its records are a bin's exclusive slice of the full-step arena;
// standalone compression calls allocate their own records. Accumulators are
// worker-owned. Returned entries and residuals always remain independently
// owned by each BinCompression.
type compressionWorkspace struct {
	records       []scaledIncomingAtom
	sortKeys      []uint64
	sortOrder     []uint32
	sortScratch   []uint32
	sums          [5][]compensatedMomentSum
	probabilities [2][]float64
}

func (w *compressionWorkspace) incomingRecords(count int) []scaledIncomingAtom {
	// Packet readers initialize every record field, including scaledMass for
	// zero-weight atoms; clearing the entire arena would write it twice.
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
