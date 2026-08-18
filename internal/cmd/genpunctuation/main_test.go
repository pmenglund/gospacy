package main

import "testing"

func TestNormalizePattern(t *testing.T) {
	got := normalizePattern("a\\U0001F200-z\\U0002FA1F")
	want := "a🈀-z𯨟"
	if got != want {
		t.Fatalf("normalizePattern() = %q, want %q", got, want)
	}
}

func TestNormalizePatternLeavesMalformedEscape(t *testing.T) {
	const want = "a\\U000XYZ"
	if got := normalizePattern(want); got != want {
		t.Fatalf("normalizePattern() = %q, want %q", got, want)
	}
}
