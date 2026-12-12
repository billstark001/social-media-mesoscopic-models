package movingmoment

import (
	"math"
	"math/bits"
	"slices"
)

// recordSortKey has exactly the ordering of finite X comparisons. Both zero
// signs have one key because the reference stable comparator treats them as a
// tie. Record payloads, including the sign of zero, remain unchanged.
func recordSortKey(x float64) uint64 {
	u := math.Float64bits(x)
	if u<<1 == 0 {
		u = 0
	}
	if u>>63 != 0 {
		return ^u
	}
	return u ^ (uint64(1) << 63)
}

func stableRecordCompare(a, b scaledIncomingAtom) int {
	if a.X < b.X {
		return -1
	}
	if a.X > b.X {
		return 1
	}
	return 0
}

// stableSortRecords changes only record order. LSD passes stably sort uint32
// original indices, then one in-place cycle permutation moves each 48-byte
// record once. It returns exactly the reference stable-X sequence, including
// the original order inside equal-X groups. compressBin validates finite X
// before this helper; a direct caller's nonfinite values retain the reference
// comparison-sort behavior too.
//
// Scratch is two uint32 values and one uint64 canonical key (16 bytes) per
// record plus up to 2048 histogram integers per worker; no visited array is
// retained. Keys are indexed by original record index throughout sorting;
// after the cycle they need not match the reordered records. A permutation entry
// becomes its own identity after use. Digit width and the small-bin cutoff are
// solver-local immutable experiment settings, not numerical tolerances.
func (w *compressionWorkspace) stableSortRecords(records []scaledIncomingAtom) {
	n := len(records)
	if n < w.sortSettings.minimum() || uint64(n) > uint64(math.MaxUint32) {
		slices.SortStableFunc(records, stableRecordCompare)
		return
	}
	if cap(w.sortKeys) < n {
		w.sortKeys = make([]uint64, n)
	} else {
		w.sortKeys = w.sortKeys[:n]
	}
	first := recordSortKey(records[0].X)
	var varying uint64
	ordered, previous := true, first
	for index, r := range records {
		if math.IsNaN(r.X) || math.IsInf(r.X, 0) {
			slices.SortStableFunc(records, stableRecordCompare)
			return
		}
		key := recordSortKey(r.X)
		w.sortKeys[index] = key // fully refreshed for every valid actual record
		varying |= key ^ first
		if w.sortSettings.sortedCheck {
			ordered = ordered && previous <= key
			previous = key
		}
	}
	if varying == 0 || w.sortSettings.sortedCheck && ordered {
		return
	}
	if cap(w.sortIndices) < n {
		w.sortIndices = make([]uint32, n)
	} else {
		w.sortIndices = w.sortIndices[:n]
	}
	if cap(w.sortScratch) < n {
		w.sortScratch = make([]uint32, n)
	} else {
		w.sortScratch = w.sortScratch[:n]
	}
	for i := range w.sortIndices {
		w.sortIndices[i] = uint32(i)
	}
	order, scratch := w.sortIndices, w.sortScratch
	digitBits := w.sortSettings.bitsFor(n)
	if cap(w.sortCounts) < 1<<digitBits {
		w.sortCounts = make([]int, 1<<digitBits)
	}
	for shift, width := 0, bits.Len64(varying); shift < width; shift += digitBits {
		currentBits := min(digitBits, width-shift)
		mask := uint64(1)<<currentBits - 1
		if varying>>shift&mask == 0 {
			continue
		}
		next := w.sortCounts[:1<<currentBits]
		clear(next)
		for _, i := range order {
			next[w.sortKeys[i]>>shift&mask]++
		}
		total := 0
		for i, count := range next {
			next[i], total = total, total+count
		}
		for _, i := range order {
			bucket := w.sortKeys[i] >> shift & mask
			scratch[next[bucket]] = i
			next[bucket]++
		}
		order, scratch = scratch, order
	}
	// order[destination] is the old source index. Marking a completed cycle by
	// identity is safe because every original index occurs exactly once.
	for start := 0; start < n; start++ {
		if order[start] == uint32(start) {
			continue
		}
		saved := records[start]
		for current := start; ; {
			from := int(order[current])
			order[current] = uint32(current)
			if from == start {
				records[current] = saved
				break
			}
			records[current] = records[from]
			current = from
		}
	}
}
