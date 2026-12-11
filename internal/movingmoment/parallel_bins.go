package movingmoment

import "sync"

// Each bin has exclusive output storage. CompressBin reads only source masses
// and its own immutable packet slice; its temporary records are private.
// The caller folds these results in the original ascending bin order after
// all workers finish, including reporting the first error in that order.
func (s *Solver) collectBinCompressions(workers int) ([]BinCompression, []error) {
	bins := s.Config.Bins
	workers = max(1, min(workers, bins))
	if len(s.compressionWorkspaces) < workers {
		s.compressionWorkspaces = make([]compressionWorkspace, workers)
	}
	if cap(s.compressionOffsets) < bins+1 {
		s.compressionOffsets = make([]int, bins+1)
	} else {
		s.compressionOffsets = s.compressionOffsets[:bins+1]
	}
	s.compressionOffsets[0] = 0
	for bin := 0; bin < bins; bin++ {
		s.compressionOffsets[bin+1] = s.compressionOffsets[bin] + len(s.packets[bin])
	}
	total := s.compressionOffsets[bins]
	// Keep records bounded by the full step's incoming packet count. Separate
	// per-worker maxima could retain several former full-step peaks at once.
	if cap(s.compressionRecords) < total {
		for i := range s.compressionWorkspaces {
			s.compressionWorkspaces[i].records = nil
		}
		s.compressionRecords = make([]scaledIncomingAtom, total)
	} else {
		s.compressionRecords = s.compressionRecords[:total]
	}
	results := make([]BinCompression, bins)
	errors := make([]error, bins)
	compute := func(bin int, workspace *compressionWorkspace) {
		first, last := s.compressionOffsets[bin], s.compressionOffsets[bin+1]
		workspace.records = s.compressionRecords[first:last:last]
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
		for bin := 0; bin < bins; bin++ {
			compute(bin, &s.compressionWorkspaces[0])
		}
		return results, errors
	}
	jobs := make(chan int, workers)
	var barrier sync.WaitGroup
	barrier.Add(workers)
	for worker := 0; worker < workers; worker++ {
		go func(workspace *compressionWorkspace) {
			defer barrier.Done()
			for bin := range jobs {
				compute(bin, workspace)
			}
		}(&s.compressionWorkspaces[worker])
	}
	for bin := 0; bin < bins; bin++ {
		jobs <- bin
	}
	close(jobs)
	barrier.Wait()
	return results, errors
}
