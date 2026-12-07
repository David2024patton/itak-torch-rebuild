package engine

import (
	"bufio"
	"bytes"
	"errors"
	"strings"
	"testing"
)

// fragmentingReader returns a bufio.Reader with a small buffer
// over the frame, so ReadSlice hands the frame back in many
// ErrBufferFull fragments: the assembly path is what is measured.
func fragmentingReader(frame []byte) *bufio.Reader {
	return bufio.NewReaderSize(bytes.NewReader(frame), 4096)
}

// TestReadFrameAssemblesFragmentedFrame is the G247 correctness
// proof: a 1 MiB single-line frame delivered in 4 KiB fragments
// assembles byte-identically.
func TestReadFrameAssemblesFragmentedFrame(t *testing.T) {
	frame := []byte(strings.Repeat("a", 1<<20) + "\n")
	got, complete, err := readFrame(fragmentingReader(frame))
	if err != nil {
		t.Fatalf("readFrame: %v", err)
	}
	if !complete {
		t.Fatal("readFrame: complete = false, want true")
	}
	if !bytes.Equal(got, frame) {
		t.Fatalf("assembled frame differs: got %d bytes, want %d identical", len(got), len(frame))
	}
}

// TestReadFrameAcceptsExactlyCapSizedBody is the R28-4 boundary
// proof: the cap is on the frame body, and the trailing newline is
// framing, so a body of exactly maxFrameBytes plus its newline
// assembles complete and byte-identical instead of refusing.
func TestReadFrameAcceptsExactlyCapSizedBody(t *testing.T) {
	frame := []byte(strings.Repeat("a", maxFrameBytes) + "\n")
	got, complete, err := readFrame(fragmentingReader(frame))
	if err != nil {
		t.Fatalf("readFrame: %v", err)
	}
	if !complete {
		t.Fatal("readFrame: complete = false, want true")
	}
	if !bytes.Equal(got, frame) {
		t.Fatalf("assembled frame differs: got %d bytes, want %d identical", len(got), len(frame))
	}
}

// TestReadFrameRefusesBodyOneByteOverCap is the other half of the
// R28-4 boundary: a body of maxFrameBytes+1 still refuses with
// ErrFrameTooLarge.
func TestReadFrameRefusesBodyOneByteOverCap(t *testing.T) {
	frame := []byte(strings.Repeat("a", maxFrameBytes+1) + "\n")
	_, _, err := readFrame(fragmentingReader(frame))
	if !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("readFrame: err = %v, want ErrFrameTooLarge", err)
	}
}

// BenchmarkReadFrame1MiB measures assembling one 1 MiB frame from
// 4 KiB fragments. Before the G247 fix (append-per-fragment) the
// assembly copied quadratically; after it (fragment list joined
// once) it is linear.
func BenchmarkReadFrame1MiB(b *testing.B) {
	frame := []byte(strings.Repeat("a", 1<<20) + "\n")
	b.SetBytes(int64(len(frame)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		got, _, err := readFrame(fragmentingReader(frame))
		if err != nil {
			b.Fatal(err)
		}
		if len(got) != len(frame) {
			b.Fatalf("got %d bytes, want %d", len(got), len(frame))
		}
	}
}
