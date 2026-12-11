package movingmoment

import "sync"

// Each bin has exclusive output storage. CompressBin reads only source masses
// and its own immutable packet slice; its temporary records are private.
// The caller folds these results in the original ascending bin order after
// all workers finish, including reporting the first error in that order.
func (s *Solver) collectBinCompressions(workers int) ([]BinCompression, []error) {
	bins := s.Config.Bins
	results := make([]BinCompression, bins)
	errors := make([]error, bins)
	compute := func(bin int) {
		left := s.Config.DomainMin + float64(bin)*s.H
		right := s.Config.DomainMin + float64(bin+1)*s.H
		if s.Config.CompressionBounds == "source_mean" {
			results[bin], errors[bin] = CompressBinSourceMean(left, right, s.Mass, s.packets[bin])
		} else if s.Config.CompressionBounds == "linear_hull" {
			results[bin], errors[bin] = CompressBinLinearHull(left, right, s.Mass, s.packets[bin])
		} else if s.Config.CompressionBounds == "incoming_hull" {
			results[bin], errors[bin] = CompressBinHull(left, right, s.Mass, s.packets[bin])
		} else {
			results[bin], errors[bin] = CompressBin(left, right, s.Mass, s.packets[bin])
		}
	}
	if workers <= 1 || bins <= 1 {
		for bin := 0; bin < bins; bin++ {
			compute(bin)
		}
		return results, errors
	}
	workers = min(workers, bins)
	jobs := make(chan int, workers)
	var barrier sync.WaitGroup
	barrier.Add(workers)
	for worker := 0; worker < workers; worker++ {
		go func() {
			defer barrier.Done()
			for bin := range jobs {
				compute(bin)
			}
		}()
	}
	for bin := 0; bin < bins; bin++ {
		jobs <- bin
	}
	close(jobs)
	barrier.Wait()
	return results, errors
}
