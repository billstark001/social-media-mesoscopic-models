package movingmoment

import (
	"fmt"
	"math"
)

// CompressInitialDomainBounds applies one common positive rectangular map to
// supplied atomic nodes and both edge endpoints when input exceeds native
// capacity. The selected representation and its compression errors are explicit.
func CompressInitialDomainBounds(bins int, lower, upper float64, x, mass, edge []float64, bounds string) ([]float64, []float64, []float64, Ledger, error) {
	if bounds != "" && bounds != "incoming_hull" && bounds != "linear_hull" && bounds != "source_mean" {
		return nil, nil, nil, Ledger{}, fmt.Errorf("unsupported compression bounds")
	}
	m, n := len(mass), 2*bins
	ledger := Ledger{Before: nodeTotals(x, mass), Postclip: nodeTotals(x, mass), Preclip: nodeTotals(x, mass)}
	if bins < 1 || len(x) != m || len(edge) != m*m {
		return nil, nil, nil, ledger, fmt.Errorf("initial compression dimensions")
	}
	h := (upper - lower) / float64(bins)
	incoming := make([][]IncomingAtom, bins)
	for i, w := range mass {
		if w == 0 {
			continue
		}
		b := targetPhysicalBin(x[i], lower, h, bins, bounds == "linear_hull")
		incoming[b] = append(incoming[b], IncomingAtom{Source: i, X: x[i], Prob: 1})
	}
	nx, nm, ne := make([]float64, n), make([]float64, n), make([]float64, n*n)
	rows := make([][]CompressionEntry, m)
	ledger.PerBin = make([]BinLedger, bins)
	ledger.SourceExpectedFirst = append([]float64(nil), x...)
	ledger.SourceExpectedSecond = make([]float64, m)
	ledger.SourceProjectedFirst = make([]float64, m)
	ledger.SourceProjectedSecond = make([]float64, m)
	for i, v := range x {
		ledger.SourceExpectedSecond[i] = v * v
	}
	for b := 0; b < bins; b++ {
		compress := CompressBin
		if bounds == "incoming_hull" {
			compress = CompressBinHull
		} else if bounds == "linear_hull" {
			compress = CompressBinLinearHull
		} else if bounds == "source_mean" {
			compress = CompressBinSourceMean
		}
		c, err := compress(lower+float64(b)*h, lower+float64(b+1)*h, mass, incoming[b])
		if err != nil {
			return nil, nil, nil, ledger, err
		}
		nx[2*b], nx[2*b+1] = c.Positions[0], c.Positions[1]
		ledger.PerBin[b] = BinLedger{Bin: b, Mass: c.Mass, Mean: c.Mean, Variance: c.Variance, Positions: c.Positions, Masses: c.Masses, NodeMomentResidual: c.NodeMomentResidual}
		for _, e := range c.Entries {
			e.Slot += 2 * b
			rows[e.Source] = append(rows[e.Source], e)
		}
		for k := 0; k < 3; k++ {
			v := math.Abs(c.NodeMomentResidual[k])
			if k == 0 {
				ledger.MaxBinMassResidual = max(ledger.MaxBinMassResidual, v)
			}
			if k == 1 {
				ledger.MaxBinFirstResidual = max(ledger.MaxBinFirstResidual, v)
			}
			if k == 2 {
				ledger.MaxBinSecondResidual = max(ledger.MaxBinSecondResidual, v)
			}
		}
	}
	// Apply T^T m and E T, then T^T (E T); deterministic source order.
	tmp := make([]float64, m*n)
	for i, w := range mass {
		for _, e := range rows[i] {
			nm[e.Slot] += w * e.Prob
			ledger.SourceProjectedFirst[i] += e.Prob * nx[e.Slot]
			ledger.SourceProjectedSecond[i] += e.Prob * nx[e.Slot] * nx[e.Slot]
		}
		for j, v := range edge[i*m : (i+1)*m] {
			for _, e := range rows[j] {
				tmp[i*n+e.Slot] += v * e.Prob
			}
		}
	}
	for i := 0; i < m; i++ {
		for _, e := range rows[i] {
			for j, v := range tmp[i*n : (i+1)*n] {
				ne[e.Slot*n+j] += e.Prob * v
			}
		}
	}
	for i, w := range mass {
		r1 := math.Abs(ledger.SourceProjectedFirst[i] - x[i])
		r2 := math.Abs(ledger.SourceProjectedSecond[i] - x[i]*x[i])
		ledger.WeightedAbsRowMeanResidual += w * r1
		ledger.WeightedAbsRowSecondResidual += w * r2
		ledger.MaxRowMeanResidual = max(ledger.MaxRowMeanResidual, r1)
		ledger.MaxRowSecondResidual = max(ledger.MaxRowSecondResidual, r2)
	}
	ledger.Compressed = nodeTotals(nx, nm)
	return nx, nm, ne, ledger, nil
}
