package movingmoment

import "testing"

func TestLinearHullBinningUsesPhysicalHalfOpenFaces(t *testing.T) {
	const x = -.009345794392523503
	h := 2. / 321
	if targetPhysicalBin(x, -1, h, 321, false) != 159 {
		t.Fatal("frozen floor control changed")
	}
	b := targetPhysicalBin(x, -1, h, 321, true)
	if b != 158 || x < -1+float64(b)*h || x >= -1+float64(b+1)*h {
		t.Fatal("wrong physical cell")
	}
	face := -1 + 159*h
	if targetPhysicalBin(face, -1, h, 321, true) != 159 {
		t.Fatal("half-open face belongs to right cell")
	}
	if targetPhysicalBin(1, -1, h, 321, true) != 320 {
		t.Fatal("domain maximum must stay in last cell")
	}
}

func TestLinearHullPacketCollectorUsesPhysicalFaces(t *testing.T) {
	const x = -.009345794392523503
	s, err := newFixtureSolver(Config{Bins: 321, CompressionBounds: "linear_hull", InitialPositions: []float64{x}, InitialMasses: []float64{1}})
	if err != nil {
		t.Fatal(err)
	}
	s.rowPackets = []rawAtom{{X: x, UnclippedX: x, Prob: 1}}
	ledger := Ledger{SourceExpectedFirst: make([]float64, len(s.Mass)), SourceExpectedSecond: make([]float64, len(s.Mass))}
	if err := s.collectSourcePackets(0, &ledger); err != nil {
		t.Fatal(err)
	}
	if len(s.packets[158]) != 1 || len(s.packets[159]) != 0 {
		t.Fatal("physical packet uses stale quotient bin")
	}
	if _, err := CompressBinLinearHull(-1+158*s.H, -1+159*s.H, s.Mass, s.packets[158]); err != nil {
		t.Fatal(err)
	}
}
