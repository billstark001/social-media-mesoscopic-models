package numerics

import "sync"

// ForRanges runs work on disjoint, contiguous ranges of [0,size), then waits
// for all ranges. Each output element must have one owner; reductions within
// an element belong to work and are never split across workers. The caller
// executes range zero. Empty input invokes work once with (0,0).
func ForRanges(size, workers int, work func(first, last int)) {
	workers = min(size, max(1, workers))
	if workers <= 1 {
		work(0, size)
		return
	}
	var joined sync.WaitGroup
	joined.Add(workers - 1)
	for worker := 1; worker < workers; worker++ {
		first, last := worker*size/workers, (worker+1)*size/workers
		go func() {
			defer joined.Done()
			work(first, last)
		}()
	}
	work(0, size/workers)
	joined.Wait()
}
