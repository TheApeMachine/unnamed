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
	cA, cB, cC, cBi := g.Cand.Grads()
	gotCA := append([]float64(nil), cA...)
	gotCB := append([]float64(nil), cB...)
	gotCC := append([]float64(nil), cC...)
	gotCBi := append([]float64(nil), cBi...)
	oA, oB, oC, oBi := g.Out.Grads()
	gotOA := append([]float64(nil), oA...)
	gotOB := append([]float64(nil), oB...)
	gotOC := append([]float64(nil), oC...)
	gotOBi := append([]float64(nil), oBi...)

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

	checkLayer := func(name string, l *substrate.PolyLayer, gA, gB, gC, gBi []float64) {
		for i, deg := range l.Degree {
			if deg == 0 {
				if gA[i] != 0 || gB[i] != 0 || gC[i] != 0 {
					t.Fatalf("%s deg0 edge %d has non-zero grad", name, i)
				}
				continue
			}
			origA := l.A[i]
			l.A[i] = origA + eps
			lp, _, _, _ := g.Evaluate(chunk)
			l.A[i] = origA - eps
			lm, _, _, _ := g.Evaluate(chunk)
			l.A[i] = origA
			if math.Abs(gA[i]-(lp-lm)/(2*eps)) > tol {
				t.Fatalf("%s.A[%d]: got %.8f, fd %.8f", name, i, gA[i], (lp-lm)/(2*eps))
			}
			if deg >= 2 {
				origB := l.B[i]
				l.B[i] = origB + eps
				lp, _, _, _ = g.Evaluate(chunk)
				l.B[i] = origB - eps
				lm, _, _, _ = g.Evaluate(chunk)
				l.B[i] = origB
				if math.Abs(gB[i]-(lp-lm)/(2*eps)) > tol {
					t.Fatalf("%s.B[%d]: got %.8f, fd %.8f", name, i, gB[i], (lp-lm)/(2*eps))
				}
			}
			if deg >= 3 {
				origC := l.C[i]
				l.C[i] = origC + eps
				lp, _, _, _ = g.Evaluate(chunk)
				l.C[i] = origC - eps
				lm, _, _, _ = g.Evaluate(chunk)
				l.C[i] = origC
				if math.Abs(gC[i]-(lp-lm)/(2*eps)) > tol {
					t.Fatalf("%s.C[%d]: got %.8f, fd %.8f", name, i, gC[i], (lp-lm)/(2*eps))
				}
			}
		}
		checkSlice(name+".Bias", l.Bias, gBi)
	}

	checkSlice("Embed", g.Embed, gotEmb)
	checkSlice("Wz", g.Wz, gotWz)
	checkSlice("Bz", g.Bz, gotBz)
	checkLayer("Cand", g.Cand, gotCA, gotCB, gotCC, gotCBi)
	checkLayer("Out", g.Out, gotOA, gotOB, gotOC, gotOBi)
}

func TestPolyGRUProgressiveGrowPreservesFunction(t *testing.T) {
	vocab := NewVocab("once upon a time there was a little bird ")
	g, err := NewPolyGRUWithInit(vocab.Size(), 4, 8, 4, substrate.EdgeAdaptive, 13)
	if err != nil {
		t.Fatal(err)
	}
	ids := vocab.Encode("once upon a time there was a little bird ")
	// Train a few steps at H=4 first.
	if _, _, err := g.ComputeChunkGradients(ids[:12]); err != nil {
		t.Fatal(err)
	}
	g.applyAdam(0.01)

	beforeCE, _, _, _ := g.Evaluate(ids)
	added := g.GrowHidden(2)
	if added != 2 || g.ActiveHidden != 6 {
		t.Fatalf("expected ActiveHidden=6 (+2), got %d (+%d)", g.ActiveHidden, added)
	}
	afterCE, _, _, _ := g.Evaluate(ids)
	if math.Abs(afterCE-beforeCE) > 1e-12 {
		t.Fatalf("GrowHidden was not function-preserving: before=%.12f after=%.12f", beforeCE, afterCE)
	}

	// Verify newly grown hidden units (4, 5) immediately receive non-zero Out updates on step 1.
	if _, _, err := g.ComputeChunkGradients(ids[:12]); err != nil {
		t.Fatal(err)
	}
	g.applyAdam(0.01)
	nonZero := false
	for o := 0; o < g.VocabSize; o++ {
		if g.Out.A[o*g.HiddenDim+4] != 0 {
			nonZero = true
			break
		}
	}
	if !nonZero {
		t.Fatal("newly grown hidden unit 4 remained stuck at 0 after BPTT step")
	}
}

func TestPolyGRUParallelBPTTDeterministic(t *testing.T) {
	vocab := NewVocab("the quick brown fox jumps over the lazy dog ")
	ids := vocab.Encode("the quick brown fox jumps over the lazy dog ")
	chunks := [][]int{ids[0:9], ids[4:13], ids[8:17], ids[12:21]}

	g1, _ := NewPolyGRU(vocab.Size(), 4, 6, substrate.EdgeAdaptive, 77)
	g2, _ := NewPolyGRU(vocab.Size(), 4, 6, substrate.EdgeAdaptive, 77)

	l1, o1, err := g1.ComputeBatchChunkGradients(chunks)
	if err != nil {
		t.Fatal(err)
	}
	l2, o2, err := g2.ComputeBatchChunkGradients(chunks)
	if err != nil {
		t.Fatal(err)
	}
	if l1 != l2 || o1 != o2 {
		t.Fatalf("non-deterministic parallel BPTT: (%v,%d) vs (%v,%d)", l1, o1, l2, o2)
	}
	for i := range g1.gEmbed {
		if g1.gEmbed[i] != g2.gEmbed[i] {
			t.Fatalf("gEmbed[%d] diverged: %v vs %v", i, g1.gEmbed[i], g2.gEmbed[i])
		}
	}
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
