package seq

import (
	"math"
	"testing"

	"unnamed/internal/substrate"
)

func TestCharLMFiniteDifferenceGradients(t *testing.T) {
	vocab := NewVocab("abcdef ")
	m, err := NewCharLM(vocab.Size(), 3, 2, []int{4}, substrate.EdgeAdaptive, 42)
	if err != nil {
		t.Fatal(err)
	}
	// Mix degrees 0, 1, 2, 3 across layers.
	for li, l := range m.Net.Layers {
		for idx := range l.Degree {
			deg := uint8((idx + li) % 4)
			l.Degree[idx] = deg
			if deg == 3 {
				l.C[idx] = 0.07 * float64((idx%5)-2)
			}
		}
		for o := 0; o < l.OutDim; o++ {
			l.Degree[o*l.InDim] = 2
		}
		l.RebuildIndex()
	}

	ids := vocab.Encode("abc def cab fed")
	batch := BuildWindows(ids, 3)[:4]

	if _, _, err := m.ComputeBatchGradients(batch); err != nil {
		t.Fatal(err)
	}
	gotEmb := append([]float64(nil), m.gEmbed...)

	const eps = 1e-6
	const tol = 1e-5

	// Check every embedding parameter against central finite difference.
	for i := range m.Embed {
		orig := m.Embed[i]
		m.Embed[i] = orig + eps
		lp, _, _, _ := m.Evaluate(batch)
		m.Embed[i] = orig - eps
		lm, _, _, _ := m.Evaluate(batch)
		m.Embed[i] = orig
		fd := (lp - lm) / (2 * eps)
		if math.Abs(gotEmb[i]-fd) > tol {
			t.Fatalf("embed[%d]: got %.8f, fd %.8f", i, gotEmb[i], fd)
		}
	}
}

func TestCharLMGenerateAndReproducibility(t *testing.T) {
	vocab := NewVocab("the quick brown fox jumps over the lazy dog ")
	m, err := NewCharLM(vocab.Size(), 4, 3, []int{6}, substrate.EdgeAdaptive, 7)
	if err != nil {
		t.Fatal(err)
	}
	ids := vocab.Encode("the quick brown fox jumps over the lazy dog ")
	wins := BuildWindows(ids, 4)
	if err := m.TrainSteps(wins, 10, substrate.TrainConfig{LearningRate: 0.01, BatchSize: 8}); err != nil {
		t.Fatal(err)
	}

	out1, tr1 := m.Generate(vocab, "the ", 12, 0.8, 5, 99)
	out2, tr2 := m.Generate(vocab, "the ", 12, 0.8, 5, 99)
	if out1 != out2 || len(tr1) != 12 || len(tr2) != 12 {
		t.Fatalf("non-deterministic generation: %q vs %q (lens %d, %d)", out1, out2, len(tr1), len(tr2))
	}
}
