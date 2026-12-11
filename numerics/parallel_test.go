package numerics

import "testing"

func TestForRangesOwnsEveryElement(t *testing.T) {
	for _, size := range []int{0, 1, 2, 3, 7, 81} {
		for _, workers := range []int{0, 1, 2, 4, 100} {
			visits := make([]int, size)
			ForRanges(size, workers, func(first, last int) {
				if first < 0 || last > size || first > last {
					t.Errorf("invalid range [%d,%d) size %d", first, last, size)
				}
				for i := first; i < last; i++ {
					visits[i]++
				}
			})
			for i, count := range visits {
				if count != 1 {
					t.Fatalf("size %d workers %d index %d visits %d", size, workers, i, count)
				}
			}
		}
	}
}
