package movingmoment

import (
	"math"
	"math/bits"
	"slices"
)

// sortIncomingRecords preserves the exact order of a stable position sort.
// Sorting 32-bit indices avoids repeatedly moving 48-byte packet records.
// Stable MSD buckets consume only differing key bits; already sorted input
// and buckets retain their original order. Positions have been validated finite.
func (w *compressionWorkspace) sortIncomingRecords(records []scaledIncomingAtom) {
	n := len(records)
	ordered := true
	for i := 1; i < n; i++ {
		if records[i].X < records[i-1].X {
			ordered = false
			break
		}
	}
	if ordered {
		return
	}
	if n <= 32 {
		for i := 1; i < n; i++ {
			value, j := records[i], i
			for j > 0 && value.X < records[j-1].X {
				records[j] = records[j-1]
				j--
			}
			records[j] = value
		}
		return
	}
	if uint64(n) > uint64(^uint32(0)) {
		// The standalone compressor has no request budget. Retain a bounded
		// in-place fallback when its record count cannot use 32-bit indices.
		slices.SortStableFunc(records, func(a, b scaledIncomingAtom) int {
			if a.X < b.X {
				return -1
			}
			if a.X > b.X {
				return 1
			}
			return 0
		})
		return
	}
	if cap(w.sortKeys) < n {
		w.sortKeys = make([]uint64, n)
	} else {
		w.sortKeys = w.sortKeys[:n]
	}
	if cap(w.sortOrder) < n {
		w.sortOrder = make([]uint32, n)
	} else {
		w.sortOrder = w.sortOrder[:n]
	}
	if cap(w.sortScratch) < n {
		w.sortScratch = make([]uint32, n)
	} else {
		w.sortScratch = w.sortScratch[:n]
	}
	keys, order := w.sortKeys, w.sortOrder
	first, variation := incomingPositionKey(records[0].X), uint64(0)
	for i, record := range records {
		key := incomingPositionKey(record.X)
		keys[i], order[i] = key, uint32(i)
		variation |= key ^ first
	}
	sortIncomingIndices(order, w.sortScratch, keys, variation)
	// Apply the destination->old-index permutation by cycles. n is outside
	// the valid index range, so the consumed order itself marks visited slots.
	marker := uint32(n)
	for i := range records {
		if order[i] == marker {
			continue
		}
		current, saved := i, records[i]
		for {
			next := order[current]
			order[current] = marker
			if next == uint32(i) {
				records[current] = saved
				break
			}
			records[current] = records[next]
			current = int(next)
		}
	}
}

func incomingPositionKey(x float64) uint64 {
	// Numerical comparison treats both signs of zero as a tie. Canonicalize
	// only the key; the original record (including its sign bit) is retained.
	if x == 0 {
		return 1 << 63
	}
	key := math.Float64bits(x)
	if key>>63 != 0 {
		return ^key
	}
	return key ^ (1 << 63)
}

func sortIncomingIndices(order, scratch []uint32, keys []uint64, variation uint64) {
	if len(order) <= 32 {
		for i := 1; i < len(order); i++ {
			value, j := order[i], i
			for j > 0 && keys[value] < keys[order[j-1]] {
				order[j] = order[j-1]
				j--
			}
			order[j] = value
		}
		return
	}
	if variation == 0 {
		return
	}
	shift := max(0, bits.Len64(variation)-8)
	var counts [256]uint32
	for _, index := range order {
		counts[(keys[index]>>shift)&255]++
	}
	total := uint32(0)
	for i, count := range counts {
		counts[i], total = total, total+count
	}
	for _, index := range order {
		bucket := (keys[index] >> shift) & 255
		scratch[counts[bucket]] = index
		counts[bucket]++
	}
	copy(order, scratch)
	first := 0
	for _, end := range counts {
		last := int(end)
		if last-first > 1 {
			key, previous := keys[order[first]], keys[order[first]]
			vary, ordered := uint64(0), true
			for _, index := range order[first+1 : last] {
				next := keys[index]
				vary |= next ^ key
				if next < previous {
					ordered = false
				}
				previous = next
			}
			if !ordered {
				sortIncomingIndices(order[first:last], scratch[first:last], keys, vary)
			}
		}
		first = last
	}
}
