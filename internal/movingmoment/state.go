package movingmoment

import (
	"fmt"
	"math"
	"os"
	"smp-meso/numerics"
	"strconv"
)

// Config is the explicit numerical-engine input. Public request defaults and
// fixture conveniences belong to their respective adapters, not this engine.
type Config struct {
	DomainMin, DomainMax float64
	RewiringProbability  float64
	RandomRatio          float64
	Bins                 int
	NormalQ              int
	NormalRule           string
	Alpha                float64
	Epsilon              float64
	Degree               int
	Recommendations      int
	Recommender          string
	Steepness            float64
	Support              float64
	Dynamics             string
	Packets              int
	InitialPositions     []float64
	InitialMasses        []float64
	InitialEdges         []float64
	StructureMode        string
	CompressionBounds    string
}

type MomentTotals struct {
	Mass     float64 `json:"mass"`
	First    float64 `json:"first"`
	Second   float64 `json:"second"`
	Mean     float64 `json:"mean"`
	Variance float64 `json:"variance"`
}
type BinLedger struct {
	Bin                       int        `json:"bin"`
	Mass                      float64    `json:"mass"`
	Mean                      float64    `json:"mean"`
	Variance                  float64    `json:"variance"`
	Positions                 [2]float64 `json:"positions"`
	Masses                    [2]float64 `json:"masses"`
	NodeMomentResidual        [3]float64 `json:"node_moment_residual"`
	WeightedProductUnderflows int        `json:"weighted_product_underflows"`
	ScaledWeightUnderflows    int        `json:"scaled_weight_underflows"`
}
type Ledger struct {
	RewiringRoundoff RewiringRoundoffLedger `json:"rewiring_roundoff"`

	Before                                   MomentTotals `json:"before"`
	Preclip                                  MomentTotals `json:"preclip"`
	Postclip                                 MomentTotals `json:"postclip"`
	Compressed                               MomentTotals `json:"compressed"`
	PerBin                                   []BinLedger  `json:"per_bin"`
	WeightedAbsRowMeanResidual               float64      `json:"weighted_abs_row_mean_residual"`
	MaxRowMeanResidual                       float64      `json:"max_row_mean_residual"`
	WeightedAbsRowSecondResidual             float64      `json:"weighted_abs_row_second_residual"`
	MaxRowSecondResidual                     float64      `json:"max_row_second_residual"`
	MaxBinMassResidual                       float64      `json:"max_bin_mass_residual"`
	MaxBinFirstResidual                      float64      `json:"max_bin_first_residual"`
	MaxBinSecondResidual                     float64      `json:"max_bin_second_residual"`
	MaxProbabilityNormalization              float64      `json:"max_probability_normalization"`
	ClippingFirstChange                      float64      `json:"clipping_first_change"`
	ClippingSecondChange                     float64      `json:"clipping_second_change"`
	ClippingAbsFirstChange                   float64      `json:"clipping_abs_moment_change"`
	ClippingAbsoluteDisplacement             float64      `json:"clipping_absolute_displacement"`
	SourceExpectedFirst                      []float64    `json:"source_expected_first,omitempty"`
	SourceExpectedSecond                     []float64    `json:"source_expected_second,omitempty"`
	SourceProjectedFirst                     []float64    `json:"source_projected_first,omitempty"`
	SourceProjectedSecond                    []float64    `json:"source_projected_second,omitempty"`
	ExactDuplicatesMerged                    int          `json:"exact_duplicates_merged"`
	ProbabilityUnderflows                    int          `json:"probability_underflows"`
	WeightedProductUnderflows                int          `json:"weighted_product_underflows"`
	ScaledWeightUnderflows                   int          `json:"scaled_weight_underflows"`
	ZeroNodeMassColumnsMerged                int          `json:"zero_node_mass_columns_merged"`
	ZeroNodeMassMergedConditionalProbability float64      `json:"zero_node_mass_merged_conditional_probability"`
	ZeroNodeMassWeightedMassUpperBound       float64      `json:"zero_node_mass_weighted_mass_upper_bound"`
	ZeroNodeMassFirstMomentUpperBound        float64      `json:"zero_node_mass_first_moment_upper_bound"`
	ZeroNodeMassSecondMomentUpperBound       float64      `json:"zero_node_mass_second_moment_upper_bound"`
	ZeroNodeMassMaxDistance                  float64      `json:"zero_node_mass_max_distance"`
	ZeroNodeMassSourceEdgeDisplacement       float64      `json:"zero_node_mass_source_edge_displacement"`
	ZeroNodeMassTargetEdgeDisplacement       float64      `json:"zero_node_mass_target_edge_displacement"`
	preSums, postSums                        [3]compensatedMomentSum
}

type rawAtom struct{ X, UnclippedX, Prob float64 }
type Solver struct {
	RewiringRoundoff RewiringRoundoffLedger
	stationary       *stationaryStep

	structureReady                                                         bool
	structureHistogram, structureScores                                    []float64
	compressionWorkers                                                     int
	compressionSortSettings                                                radixSortSettings
	transportWorkers                                                       int
	Config                                                                 Config
	X, Mass, Edge                                                          []float64
	LastLedger                                                             Ledger
	Quadrature                                                             numerics.NormalQuadrature
	H                                                                      float64
	MaxMassResidual, MaxDegreeResidual                                     float64
	MaxNodeFirstResidual, MaxNodeSecondResidual                            float64
	MaxWeightedRowMeanResidual, MaxRowMeanResidual                         float64
	MaxWeightedRowSecondResidual, MaxRowSecondResidual                     float64
	ProbabilityUnderflows                                                  int
	WeightedProductUnderflows, ScaledWeightUnderflows                      int
	ZeroNodeMassColumnsMerged                                              int
	ZeroNodeMassMergedConditionalProbability                               float64
	ZeroNodeMassWeightedMassUpperBound                                     float64
	ZeroNodeMassFirstMomentUpperBound, ZeroNodeMassSecondMomentUpperBound  float64
	ZeroNodeMassMaxDistance                                                float64
	ZeroNodeMassSourceEdgeDisplacement, ZeroNodeMassTargetEdgeDisplacement float64
	MaxProbabilityNormalization                                            float64
	packets                                                                [][]IncomingAtom
	rowPackets                                                             []rawAtom
	neighbor, rec                                                          []float64
	edgeNext, massNext                                                     []float64
	transportWorkspace                                                     numerics.PositiveTransportWorkspace
	transitionDense                                                        []float64
	LastTransition                                                         *numerics.SparseTransition
	compressionWorkspaces                                                  []compressionWorkspace
	compressionRecords                                                     []scaledIncomingAtom
	compressionSortIndices, compressionSortScratch                         []uint32
	compressionSortKeys                                                    []uint64
	compressionBinOrder, compressionBinWorkers                             []int
	compressionWorkerLoads, compressionWorkerMaxima                        []int
	compressionSlotOffsets                                                 []int
	rewired                                                                []float64
	neighborCounts, recommendationCounts                                   []float64
}

func NewSolver(cfg Config) (*Solver, error) {
	if math.IsNaN(cfg.DomainMin) || math.IsNaN(cfg.DomainMax) || math.IsInf(cfg.DomainMin, 0) || math.IsInf(cfg.DomainMax, 0) || cfg.DomainMax <= cfg.DomainMin {
		return nil, fmt.Errorf("invalid opinion domain")
	}
	if cfg.Bins < 1 || cfg.NormalQ < 1 || cfg.Degree < 1 || cfg.Recommendations < 1 {
		return nil, fmt.Errorf("invalid positive sizes")
	}
	if cfg.Packets != 1 && cfg.Packets != 2 {
		return nil, fmt.Errorf("packets must be 1 (diagnostic) or 2")
	}
	if cfg.CompressionBounds != "" && cfg.CompressionBounds != "incoming_hull" && cfg.CompressionBounds != "linear_hull" && cfg.CompressionBounds != "source_mean" {
		return nil, fmt.Errorf("unsupported compression bounds")
	}
	if cfg.Dynamics != "hk" && cfg.Dynamics != "deffuant" {
		return nil, fmt.Errorf("only HK and Deffuant are implemented")
	}
	if cfg.Recommender != "random" && cfg.Recommender != "opinion_random" && cfg.Recommender != "structure_random_l0" {
		return nil, fmt.Errorf("only Random, Opinion and histogram-L0 Structure are implemented")
	}
	if cfg.StructureMode != "histogram_l0" {
		return nil, fmt.Errorf("structure_mode must be histogram_l0")
	}
	for _, parameter := range []struct {
		name  string
		value float64
	}{{"alpha", cfg.Alpha}, {"rewiring probability", cfg.RewiringProbability}, {"random ratio", cfg.RandomRatio}} {
		if err := numerics.CheckUnit(parameter.name, parameter.value); err != nil {
			return nil, err
		}
	}
	for _, parameter := range []struct {
		name  string
		value float64
	}{{"epsilon", cfg.Epsilon}, {"support", cfg.Support}, {"steepness", cfg.Steepness}} {
		if err := numerics.CheckFinite(parameter.name, parameter.value); err != nil {
			return nil, err
		}
		if parameter.value <= 0 {
			return nil, fmt.Errorf("%s must be positive", parameter.name)
		}
	}
	q, err := numerics.NewNormalQuadrature(cfg.NormalRule, cfg.NormalQ)
	if err != nil {
		return nil, err
	}
	workers := 1
	if text := os.Getenv("MOMENT_TRANSPORT_WORKERS"); text != "" {
		var err error
		workers, err = strconv.Atoi(text)
		if err != nil || workers < 1 {
			return nil, fmt.Errorf("MOMENT_TRANSPORT_WORKERS must be a positive integer")
		}
	}
	compressionWorkers := 1
	if text := os.Getenv("MOMENT_COMPRESSION_WORKERS"); text != "" {
		var err error
		compressionWorkers, err = strconv.Atoi(text)
		if err != nil || compressionWorkers < 1 {
			return nil, fmt.Errorf("MOMENT_COMPRESSION_WORKERS must be a positive integer")
		}
	}
	sortSettings, err := readRadixSortSettings()
	if err != nil {
		return nil, err
	}
	n := 2 * cfg.Bins
	s := &Solver{compressionSortSettings: sortSettings, compressionWorkers: compressionWorkers, transportWorkers: workers, Config: cfg, H: (cfg.DomainMax - cfg.DomainMin) / float64(cfg.Bins), X: make([]float64, n), Mass: make([]float64, n), Edge: make([]float64, n*n), Quadrature: q, packets: make([][]IncomingAtom, cfg.Bins), neighbor: make([]float64, n), rec: make([]float64, n), edgeNext: make([]float64, n*n), massNext: make([]float64, n), transitionDense: make([]float64, n*n)}
	for i := range s.X {
		s.X[i] = cfg.DomainMin + (float64(i/2)+.5)*s.H
	}
	if len(cfg.InitialPositions) > 0 || len(cfg.InitialMasses) > 0 {
		m := len(cfg.InitialPositions)
		if m < 1 || m > n || len(cfg.InitialMasses) != m {
			return nil, fmt.Errorf("initial positions/masses dimensions")
		}
		copy(s.X, cfg.InitialPositions)
		copy(s.Mass, cfg.InitialMasses)
		if len(cfg.InitialEdges) > 0 {
			if len(cfg.InitialEdges) != m*m {
				return nil, fmt.Errorf("initial edge dimensions")
			}
			for i := 0; i < m; i++ {
				copy(s.Edge[i*n:i*n+m], cfg.InitialEdges[i*m:(i+1)*m])
			}
		} else {
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					s.Edge[i*n+j] = float64(cfg.Degree) * s.Mass[i] * s.Mass[j]
				}
			}
		}
	} else {
		if len(cfg.InitialEdges) > 0 {
			return nil, fmt.Errorf("initial edge needs explicit positions/masses")
		}
		for i := 0; i < n/2; i++ {
			center := cfg.DomainMin + (float64(i/2)+.5)*s.H
			offset := s.H / (2 * math.Sqrt(3))
			x := center - offset
			if i%2 == 1 {
				x = center + offset
			}
			s.X[i], s.X[n-1-i] = x, (cfg.DomainMin+cfg.DomainMax)-x
		}
		for i := range s.Mass {
			s.Mass[i] = 1 / float64(n)
		}
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				s.Edge[i*n+j] = float64(cfg.Degree) * s.Mass[i] * s.Mass[j]
			}
		}
	}
	if err := s.Validate(); err != nil {
		return nil, err
	}
	s.mergeInitialDuplicates()
	if err := s.Validate(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Solver) Validate() error {
	n := len(s.Mass)
	total := 0.
	badIncomingCol := n
	// Preserve the original scalar error/panic order for externally truncated
	// edge slices. Constructor-owned states take the sparse block path.
	completeRows := n == 0 || len(s.Edge)/n >= n
	for i, m := range s.Mass {
		if m < 0 || math.IsNaN(m) || math.IsInf(m, 0) || math.IsNaN(s.X[i]) || math.IsInf(s.X[i], 0) || s.X[i] < s.Config.DomainMin || s.X[i] > s.Config.DomainMax {
			return fmt.Errorf("invalid node %d", i)
		}
		total += m
		row := 0.
		if !completeRows {
			for j := 0; j < n; j++ {
				v := s.Edge[i*n+j]
				if v == 0 {
					continue
				}
				if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
					return fmt.Errorf("invalid edge %d,%d", i, j)
				}
				if m == 0 && v > 0 {
					return fmt.Errorf("zero-mass node %d has outgoing edge mass", i)
				}
				row += v
				if s.Mass[j] == 0 && j < badIncomingCol {
					badIncomingCol = j
				}
			}
		} else {
			edges := s.Edge[i*n : (i+1)*n]
			if m == 0 {
				// No nonzero value can be valid in an inactive source row.
				// Locate its first nonzero without assuming the row is empty.
				j := 0
				for j+8 <= n && zeroValidationBlock(edges[j:j+8]) {
					j += 8
				}
				for ; j < n; j++ {
					v := edges[j]
					if v == 0 {
						continue
					}
					if math.Float64bits(v) >= 0x7ff0000000000000 {
						return fmt.Errorf("invalid edge %d,%d", i, j)
					}
					return fmt.Errorf("zero-mass node %d has outgoing edge mass", i)
				}
			} else {
				for j, v := range edges {
					// Both signs of zero leave the original nonnegative row sum bits.
					if v == 0 {
						continue
					}
					if math.Float64bits(v) >= 0x7ff0000000000000 {
						return fmt.Errorf("invalid edge %d,%d", i, j)
					}
					row += v
					// Defer incoming-edge errors until all original earlier checks pass;
					// the smallest column retains the original column-major error order.
					if s.Mass[j] == 0 && j < badIncomingCol {
						badIncomingCol = j
					}
				}
			}
		}
		res := math.Abs(row - float64(s.Config.Degree)*m)
		s.MaxDegreeResidual = max(s.MaxDegreeResidual, res)
		if res > 2e-9 {
			return fmt.Errorf("degree residual %g at %d", res, i)
		}
	}
	s.MaxMassResidual = max(s.MaxMassResidual, math.Abs(total-1))
	if math.Abs(total-1) > 2e-9 {
		return fmt.Errorf("node mass %g", total)
	}
	if badIncomingCol < n {
		return fmt.Errorf("zero-mass node %d has incoming edge mass", badIncomingCol)
	}
	return nil
}

// Both zero signs are valid and do not change a nonnegative row reduction.
// Check whole sparse blocks before paying the per-edge validation costs.
func zeroValidationBlock(v []float64) bool {
	return (math.Float64bits(v[7])|math.Float64bits(v[0])|math.Float64bits(v[1])|
		math.Float64bits(v[2])|math.Float64bits(v[3])|
		math.Float64bits(v[4])|math.Float64bits(v[5])|
		math.Float64bits(v[6]))<<1 == 0
}

func (s *Solver) mergeInitialDuplicates() {
	n := len(s.Mass)
	alias := make([]int, n)
	seen := map[float64]int{}
	changed := false
	for i, m := range s.Mass {
		alias[i] = i
		if m == 0 {
			continue
		}
		if j, ok := seen[s.X[i]]; ok {
			alias[i] = j
			changed = true
		} else {
			seen[s.X[i]] = i
		}
	}
	if !changed {
		return
	}
	mass, edge := make([]float64, n), make([]float64, n*n)
	for i, m := range s.Mass {
		mass[alias[i]] += m
		for j, v := range s.Edge[i*n : (i+1)*n] {
			edge[alias[i]*n+alias[j]] += v
		}
	}
	s.Mass, s.Edge = mass, edge
}

func nodeTotals(x, mass []float64) MomentTotals {
	var m, f, second compensatedMomentSum
	for i, w := range mass {
		m.Add(w)
		f.Add(w * x[i])
		second.Add(w * x[i] * x[i])
	}
	out := MomentTotals{Mass: m.Value(), First: f.Value(), Second: second.Value()}
	if out.Mass > 0 {
		out.Mean = out.First / out.Mass
		var variance compensatedMomentSum
		for i, w := range mass {
			variance.Add(w * (x[i] - out.Mean) * (x[i] - out.Mean))
		}
		out.Variance = variance.Value() / out.Mass
	}
	return out
}
