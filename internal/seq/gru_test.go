package seq

import (
	"math"
	"testing"

	"unnamed/internal/substrate"
)

func TestPolyGRUBPTTFiniteDifferenceGradients(t *testing.T) {
	vocab := NewVocab("abcde ")
	g, err := NewPolyGRU(vocab.Size(), 3, 4, substrate.EdgeAdaptive, 42)
	if err != nil {
		t.Fatal(err)
	}
	// Mix degrees 0, 1, 2, 3 across Cand and Out.
	for li, l := range []*substrate.PolyLayer{g.Cand, g.Out} {
		for idx := range l.Degree {
			deg := uint8((idx + li) % 4)
			l.Degree[idx] = deg
			if deg == 3 {
				l.C[idx] = 0.08 * float64((idx%5)-2)
			}
		}
		for o := 0; o < l.OutDim; o++ {
			l.Degree[o*l.InDim] = 2
			l.Bias[o] = 0.07 * float64(o-1)
		}
		l.RebuildIndex()
	}
	for j := range g.Bz {
		g.Bz[j] = 0.1 * float64(j-1)
	}

	chunk := vocab.Encode("abc d") // T = 4 steps
	if _, _, err := g.ComputeChunkGradients(chunk); err != nil {
		t.Fatal(err)
	}

	gotEmb := append([]float64(nil), g.gEmbed...)
	gotWz := append([]float64(nil), g.gWz...)
	gotBz := append([]float64(nil), g.gBz...)

	const eps = 1e-6
	const tol = 1e-5

	checkSlice := func(name string, w, got []float64) {
		for i := range w {
			orig := w[i]
			w[i] = orig + eps
			lp, _, _, _ := g.Evaluate(chunk)
			w[i] = orig - eps
			lm, _, _, _ := g.Evaluate(chunk)
			w[i] = orig
			fd := (lp - lm) / (2 * eps)
			if math.Abs(got[i]-fd) > tol {
				t.Fatalf("%s[%d]: got %.8f, fd %.8f", name, i, got[i], fd)
			}
		}
	}

	checkSlice("Embed", g.Embed, gotEmb)
	checkSlice("Wz", g.Wz, gotWz)
	checkSlice("Bz", g.Bz, gotBz)
}

func TestPolyGRUGenerateDeterministic(t *testing.T) {
	vocab := NewVocab("a learning system refines its structure ")
	g, err := NewPolyGRU(vocab.Size(), 4, 8, substrate.EdgeAdaptive, 7)
	if err != nil {
		t.Fatal(err)
	}
	ids := vocab.Encode("a learning system refines its structure ")
	if _, _, err := g.TrainBudget(ids, ids, 200000, 8, 20, 0.01, nil, substrate.DefaultEvolveConfig()); err != nil {
		t.Fatal(err)
	}
	s1, tr1 := g.Generate(vocab, "a ", 12, 0.8, 5, 99)
	s2, tr2 := g.Generate(vocab, "a ", 12, 0.8, 5, 99)
	if s1 != s2 || len(tr1) != 12 || len(tr2) != 12 {
		t.Fatalf("non-deterministic PolyGRU generation: %q vs %q", s1, s2)
	}
}
