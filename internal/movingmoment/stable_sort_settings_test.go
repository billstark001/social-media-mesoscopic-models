package movingmoment

import "testing"

func TestTunedRadixSettings(t *testing.T) {
	t.Setenv("MOMENT_RADIX_MIN_RECORDS", "512")
	t.Setenv("MOMENT_RADIX_SORTED_CHECK", "1")
	for text, want := range map[string]int{"": -1, "6": 6, "8": 8, "11": 11, "auto": -1} {
		t.Setenv("MOMENT_RADIX_BITS", text)
		got, err := readRadixSortSettings()
		if err != nil || got.digitBits != want || got.minRecords != 512 || !got.sortedCheck {
			t.Fatalf("bits=%q got=%+v err=%v", text, got, err)
		}
	}
	t.Setenv("MOMENT_RADIX_BITS", "auto")
	auto, err := readRadixSortSettings()
	if err != nil || auto.bitsFor(4095) != 8 || auto.bitsFor(4096) != 11 {
		t.Fatal("automatic width boundary", auto, err)
	}
	for _, text := range []string{"0", "7", "12", "-1", "bad"} {
		t.Setenv("MOMENT_RADIX_BITS", text)
		if _, err := readRadixSortSettings(); err == nil {
			t.Fatalf("accepted bits %q", text)
		}
	}
	t.Setenv("MOMENT_RADIX_BITS", "8")
	for _, text := range []string{"0", "-1", "bad"} {
		t.Setenv("MOMENT_RADIX_MIN_RECORDS", text)
		if _, err := readRadixSortSettings(); err == nil {
			t.Fatalf("accepted minimum %q", text)
		}
	}
	t.Setenv("MOMENT_RADIX_MIN_RECORDS", "256")
	for _, text := range []string{"2", "true", "bad"} {
		t.Setenv("MOMENT_RADIX_SORTED_CHECK", text)
		if _, err := readRadixSortSettings(); err == nil {
			t.Fatalf("accepted sorted check %q", text)
		}
	}
	t.Setenv("MOMENT_RADIX_BITS", "")
	t.Setenv("MOMENT_RADIX_MIN_RECORDS", "")
	t.Setenv("MOMENT_RADIX_SORTED_CHECK", "")
	defaults, err := readRadixSortSettings()
	if err != nil || defaults.digitBits != -1 || defaults.minRecords != 256 || defaults.sortedCheck {
		t.Fatal("default settings changed", defaults, err)
	}
}
