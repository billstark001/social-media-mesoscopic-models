package movingmoment

import (
	"slices"
	"sync"
)

func compressionIntBuffer(values []int, count int) []int {
	if cap(values) < count {
		return make([]int, count)
	}
	values = values[:count]
	clear(values)
	return values
}

// planCompressionSlots reserves the W largest bins as distinct worker slots.
// Every remaining bin is no larger than even the smallest slot and can be
// handled by any worker. W=1 retains the original ascending-bin schedule.
// Multi-worker ties in the descending schedule use ascending bin numbers.
func (s *Solver) planCompressionSlots(workers int) int {
	bins := s.Config.Bins
	s.compressionBinOrder = compressionIntBuffer(s.compressionBinOrder, bins)
	s.compressionBinWorkers = compressionIntBuffer(s.compressionBinWorkers, bins)
	s.compressionWorkerLoads = compressionIntBuffer(s.compressionWorkerLoads, workers)
	s.compressionWorkerMaxima = compressionIntBuffer(s.compressionWorkerMaxima, workers)
	s.compressionSlotOffsets = compressionIntBuffer(s.compressionSlotOffsets, workers+1)
	for bin := 0; bin < bins; bin++ {
		s.compressionBinOrder[bin] = bin
	}
	if workers > 1 {
		slices.SortFunc(s.compressionBinOrder, func(a, b int) int {
			na, nb := len(s.packets[a]), len(s.packets[b])
			if na > nb {
				return -1
			}
			if na < nb {
				return 1
			}
			if a < b {
				return -1
			}
			if a > b {
				return 1
			}
			return 0
		})
	}
	if workers == 1 {
		for bin := 0; bin < bins; bin++ {
			s.compressionWorkerMaxima[0] = max(s.compressionWorkerMaxima[0], len(s.packets[bin]))
		}
	} else {
		for bin := 0; bin < bins; bin++ {
			s.compressionBinWorkers[bin] = -1 // dynamic owner is recorded at execution
		}
		for worker := 0; worker < workers; worker++ {
			bin := s.compressionBinOrder[worker]
			s.compressionBinWorkers[bin] = worker
			s.compressionWorkerMaxima[worker] = len(s.packets[bin])
		}
	}
	for worker, count := range s.compressionWorkerMaxima {
		s.compressionSlotOffsets[worker+1] = s.compressionSlotOffsets[worker] + count
	}
	return s.compressionSlotOffsets[workers]
}

// Each bin has exclusive returned output. Its immutable packet slice and
// source masses are only read. A worker owns one arena slot and reuses it
// after a complete compression returns; returned values/Entries/Residuals do
// not point into records, index scratch or accumulators. The caller folds
// results and reports errors in ascending bin order after all workers finish.
func (s *Solver) collectBinCompressions(workers int) ([]BinCompression, []error) {
	bins := s.Config.Bins
	workers = max(1, min(workers, bins))
	if len(s.compressionWorkspaces) < workers {
		s.compressionWorkspaces = make([]compressionWorkspace, workers)
	}
	total := s.planCompressionSlots(workers)
	// Slot maxima are the top-W distinct bin lengths, so their sum <= P.
	// One global arena caps retention at a historical slot sum, hence <= past
	// Pmax, instead of accumulating each worker's unrelated historical peak.
	if cap(s.compressionRecords) < total {
		for i := range s.compressionWorkspaces {
			s.compressionWorkspaces[i].records = nil
		}
		s.compressionRecords = make([]scaledIncomingAtom, total)
	} else {
		s.compressionRecords = s.compressionRecords[:total]
	}
	if cap(s.compressionSortIndices) < total || cap(s.compressionSortScratch) < total {
		for i := range s.compressionWorkspaces {
			s.compressionWorkspaces[i].sortIndices = nil
			s.compressionWorkspaces[i].sortScratch = nil
		}
		s.compressionSortIndices = make([]uint32, total)
		s.compressionSortScratch = make([]uint32, total)
	} else {
		s.compressionSortIndices = s.compressionSortIndices[:total]
		s.compressionSortScratch = s.compressionSortScratch[:total]
	}
	if cap(s.compressionSortKeys) < total {
		for i := range s.compressionWorkspaces {
			s.compressionWorkspaces[i].sortKeys = nil
		}
		s.compressionSortKeys = make([]uint64, total)
	} else {
		s.compressionSortKeys = s.compressionSortKeys[:total]
	}
	// Establish current views even for empty/idle workers that will not call
	// compute. Inactive workers must not retain a previous slot partition.
	for worker := range s.compressionWorkspaces {
		workspace := &s.compressionWorkspaces[worker]
		workspace.records, workspace.sortIndices, workspace.sortScratch = nil, nil, nil
		workspace.sortKeys = nil
		if worker < workers {
			first, last := s.compressionSlotOffsets[worker], s.compressionSlotOffsets[worker+1]
			workspace.records = s.compressionRecords[first:last:last]
			workspace.sortIndices = s.compressionSortIndices[first:last:last]
			workspace.sortScratch = s.compressionSortScratch[first:last:last]
			workspace.sortKeys = s.compressionSortKeys[first:last:last]
			workspace.sortSettings = s.compressionSortSettings
		}
	}
	results := make([]BinCompression, bins)
	errors := make([]error, bins)
	compute := func(bin, worker int, workspace *compressionWorkspace) {
		// Each bin reaches compute exactly once: either as an initial top-W
		// bin or from the remaining queue. Ownership writes are disjoint.
		s.compressionBinWorkers[bin] = worker
		first, last := s.compressionSlotOffsets[worker], s.compressionSlotOffsets[worker+1]
		// Restore the entire worker slot before each bin. The preceding bin
		// may have shortened a workspace slice; its length/cap must not force
		// a new private allocation for the next, longer bin in this slot.
		workspace.records = s.compressionRecords[first:last:last]
		workspace.sortIndices = s.compressionSortIndices[first:last:last]
		workspace.sortScratch = s.compressionSortScratch[first:last:last]
		workspace.sortKeys = s.compressionSortKeys[first:last:last]
		workspace.sortSettings = s.compressionSortSettings
		left := s.Config.DomainMin + float64(bin)*s.H
		right := s.Config.DomainMin + float64(bin+1)*s.H
		if s.Config.CompressionBounds == "source_mean" {
			results[bin], errors[bin] = compressBinSourceMean(left, right, s.Mass, s.packets[bin], workspace)
		} else if s.Config.CompressionBounds == "linear_hull" {
			results[bin], errors[bin] = compressBinLinearHull(left, right, s.Mass, s.packets[bin], workspace)
		} else if s.Config.CompressionBounds == "incoming_hull" {
			results[bin], errors[bin] = compressBin(left, right, s.Mass, s.packets[bin], true, workspace)
		} else {
			results[bin], errors[bin] = compressBin(left, right, s.Mass, s.packets[bin], false, workspace)
		}
	}
	if workers <= 1 || bins <= 1 {
		load := 0
		for bin := 0; bin < bins; bin++ {
			compute(bin, 0, &s.compressionWorkspaces[0])
			load += len(s.packets[bin])
		}
		s.compressionWorkerLoads[0] = load
		return results, errors
	}
	jobs := make(chan int, workers)
	var barrier sync.WaitGroup
	barrier.Add(workers)
	for worker := 0; worker < workers; worker++ {
		go func(worker int, workspace *compressionWorkspace) {
			defer barrier.Done()
			bin := s.compressionBinOrder[worker]
			compute(bin, worker, workspace)
			load := len(s.packets[bin])
			for bin := range jobs {
				compute(bin, worker, workspace)
				load += len(s.packets[bin])
			}
			s.compressionWorkerLoads[worker] = load
		}(worker, &s.compressionWorkspaces[worker])
	}
	for _, bin := range s.compressionBinOrder[workers:] {
		jobs <- bin
	}
	close(jobs)
	barrier.Wait()
	return results, errors
}
