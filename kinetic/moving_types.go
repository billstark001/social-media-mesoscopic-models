package kinetic

import "smp-meso/internal/movingmoment"

// MovingMomentTotals describes node moments at one stage of a moving step.
type MovingMomentTotals struct {
	Mass     float64 `json:"mass"`
	First    float64 `json:"first"`
	Second   float64 `json:"second"`
	Mean     float64 `json:"mean"`
	Variance float64 `json:"variance"`
}

// MovingBinLedger records the two-support compression of one physical cell.
type MovingBinLedger struct {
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

// MovingLedger is an owned public description of one compression step.
type MovingLedger struct {
	Before                                   MovingMomentTotals `json:"before"`
	Preclip                                  MovingMomentTotals `json:"preclip"`
	Postclip                                 MovingMomentTotals `json:"postclip"`
	Compressed                               MovingMomentTotals `json:"compressed"`
	PerBin                                   []MovingBinLedger  `json:"per_bin"`
	WeightedAbsRowMeanResidual               float64            `json:"weighted_abs_row_mean_residual"`
	MaxRowMeanResidual                       float64            `json:"max_row_mean_residual"`
	WeightedAbsRowSecondResidual             float64            `json:"weighted_abs_row_second_residual"`
	MaxRowSecondResidual                     float64            `json:"max_row_second_residual"`
	MaxBinMassResidual                       float64            `json:"max_bin_mass_residual"`
	MaxBinFirstResidual                      float64            `json:"max_bin_first_residual"`
	MaxBinSecondResidual                     float64            `json:"max_bin_second_residual"`
	MaxProbabilityNormalization              float64            `json:"max_probability_normalization"`
	ClippingFirstChange                      float64            `json:"clipping_first_change"`
	ClippingSecondChange                     float64            `json:"clipping_second_change"`
	ClippingAbsFirstChange                   float64            `json:"clipping_abs_moment_change"`
	ClippingAbsoluteDisplacement             float64            `json:"clipping_absolute_displacement"`
	SourceExpectedFirst                      []float64          `json:"source_expected_first,omitempty"`
	SourceExpectedSecond                     []float64          `json:"source_expected_second,omitempty"`
	SourceProjectedFirst                     []float64          `json:"source_projected_first,omitempty"`
	SourceProjectedSecond                    []float64          `json:"source_projected_second,omitempty"`
	ExactDuplicatesMerged                    int                `json:"exact_duplicates_merged"`
	ProbabilityUnderflows                    int                `json:"probability_underflows"`
	WeightedProductUnderflows                int                `json:"weighted_product_underflows"`
	ScaledWeightUnderflows                   int                `json:"scaled_weight_underflows"`
	ZeroNodeMassColumnsMerged                int                `json:"zero_node_mass_columns_merged"`
	ZeroNodeMassMergedConditionalProbability float64            `json:"zero_node_mass_merged_conditional_probability"`
	ZeroNodeMassWeightedMassUpperBound       float64            `json:"zero_node_mass_weighted_mass_upper_bound"`
	ZeroNodeMassFirstMomentUpperBound        float64            `json:"zero_node_mass_first_moment_upper_bound"`
	ZeroNodeMassSecondMomentUpperBound       float64            `json:"zero_node_mass_second_moment_upper_bound"`
	ZeroNodeMassMaxDistance                  float64            `json:"zero_node_mass_max_distance"`
	ZeroNodeMassSourceEdgeDisplacement       float64            `json:"zero_node_mass_source_edge_displacement"`
	ZeroNodeMassTargetEdgeDisplacement       float64            `json:"zero_node_mass_target_edge_displacement"`
}

type MovingDiagnostics struct {
	MovingConfig
	PhysicalBins              int           `json:"physical_bins"`
	NativeSupports            int           `json:"native_supports"`
	ActiveOpinionKernel       string        `json:"active_opinion_kernel"`
	NormalQuadratureUsed      bool          `json:"normal_quadrature_used"`
	Initialization            string        `json:"initialization"`
	InitialCompressionLedger  *MovingLedger `json:"initial_compression_ledger,omitempty"`
	LastStepLedger            MovingLedger  `json:"last_step_ledger"`
	MaxNodeFirstResidual      float64       `json:"max_node_first_residual"`
	MaxNodeSecondResidual     float64       `json:"max_node_second_residual"`
	ProbabilityUnderflows     int           `json:"probability_underflows"`
	WeightedProductUnderflows int           `json:"weighted_product_underflows"`
	ScaledWeightUnderflows    int           `json:"scaled_weight_underflows"`
	ZeroNodeMassColumnsMerged int           `json:"zero_node_mass_columns_merged"`
	ObservationReference      string        `json:"observation_reference"`
	Projection                string        `json:"projection"`
}

func exportMovingMoments(m movingmoment.MomentTotals) MovingMomentTotals {
	return MovingMomentTotals{Mass: m.Mass, First: m.First, Second: m.Second, Mean: m.Mean, Variance: m.Variance}
}

// Exported diagnostics own their slices and omit the engine's private summation
// state. Neither continued evolution nor callers can mutate another result.
func exportMovingLedger(l movingmoment.Ledger) MovingLedger {
	out := MovingLedger{
		Before: exportMovingMoments(l.Before), Preclip: exportMovingMoments(l.Preclip),
		Postclip: exportMovingMoments(l.Postclip), Compressed: exportMovingMoments(l.Compressed),
		WeightedAbsRowMeanResidual: l.WeightedAbsRowMeanResidual, MaxRowMeanResidual: l.MaxRowMeanResidual,
		WeightedAbsRowSecondResidual: l.WeightedAbsRowSecondResidual, MaxRowSecondResidual: l.MaxRowSecondResidual,
		MaxBinMassResidual: l.MaxBinMassResidual, MaxBinFirstResidual: l.MaxBinFirstResidual,
		MaxBinSecondResidual: l.MaxBinSecondResidual, MaxProbabilityNormalization: l.MaxProbabilityNormalization,
		ClippingFirstChange: l.ClippingFirstChange, ClippingSecondChange: l.ClippingSecondChange,
		ClippingAbsFirstChange: l.ClippingAbsFirstChange, ClippingAbsoluteDisplacement: l.ClippingAbsoluteDisplacement,
		SourceExpectedFirst:   append([]float64(nil), l.SourceExpectedFirst...),
		SourceExpectedSecond:  append([]float64(nil), l.SourceExpectedSecond...),
		SourceProjectedFirst:  append([]float64(nil), l.SourceProjectedFirst...),
		SourceProjectedSecond: append([]float64(nil), l.SourceProjectedSecond...),
		ExactDuplicatesMerged: l.ExactDuplicatesMerged, ProbabilityUnderflows: l.ProbabilityUnderflows,
		WeightedProductUnderflows: l.WeightedProductUnderflows, ScaledWeightUnderflows: l.ScaledWeightUnderflows,
		ZeroNodeMassColumnsMerged:                l.ZeroNodeMassColumnsMerged,
		ZeroNodeMassMergedConditionalProbability: l.ZeroNodeMassMergedConditionalProbability,
		ZeroNodeMassWeightedMassUpperBound:       l.ZeroNodeMassWeightedMassUpperBound,
		ZeroNodeMassFirstMomentUpperBound:        l.ZeroNodeMassFirstMomentUpperBound,
		ZeroNodeMassSecondMomentUpperBound:       l.ZeroNodeMassSecondMomentUpperBound,
		ZeroNodeMassMaxDistance:                  l.ZeroNodeMassMaxDistance,
		ZeroNodeMassSourceEdgeDisplacement:       l.ZeroNodeMassSourceEdgeDisplacement,
		ZeroNodeMassTargetEdgeDisplacement:       l.ZeroNodeMassTargetEdgeDisplacement,
	}
	if len(l.PerBin) > 0 {
		out.PerBin = make([]MovingBinLedger, len(l.PerBin))
		for i, b := range l.PerBin {
			out.PerBin[i] = MovingBinLedger{Bin: b.Bin, Mass: b.Mass, Mean: b.Mean, Variance: b.Variance,
				Positions: b.Positions, Masses: b.Masses, NodeMomentResidual: b.NodeMomentResidual,
				WeightedProductUnderflows: b.WeightedProductUnderflows, ScaledWeightUnderflows: b.ScaledWeightUnderflows}
		}
	}
	return out
}
