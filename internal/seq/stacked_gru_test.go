package seq

import (
	"math"
	"testing"

	"unnamed/internal/substrate"
)

func TestStackedPolyGRUBPTTFiniteDifferenceGradients(t *testing.T) {
	vocab := NewVocab("abcde ")
	g, err := NewStackedPolyGRU(vocab.Size(), 3, 4, 4, substrate.EdgeAdaptive, 42)
	if err != nil {
		t.Fatal(err)
	}
	for li, l := range []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out} {
		for idx := range l.Degree {
			deg := uint8((idx + li) % 4)
			l.Degree[idx] = deg
			if deg == 3 {
				l.C[idx] = 0.07 * float64((idx%5)-2)
			}
		}
		for o := 0; o < l.OutDim; o++ {
			l.Degree[o*l.InDim] = 2
			l.Bias[o] = 0.06 * float64(o-1)
		}
		l.RebuildIndex()
	}
	for j := range g.L0.Bz {
		g.L0.Bz[j] = 0.1 * float64(j-1)
		g.L1.Bz[j] = -0.08 * float64(j-1)
	}

	chunk := vocab.Encode("abc d")
	if _, _, err := g.ComputeBatchChunkGradients([][]int{chunk}); err != nil {
		t.Fatal(err)
	}

	gotEmb := append([]float64(nil), g.gEmbed...)
	gotL0Wz := append([]float64(nil), g.L0.gWz...)
	gotL0Bz := append([]float64(nil), g.L0.gBz...)
	gotL1Wz := append([]float64(nil), g.L1.gWz...)
	gotL1Bz := append([]float64(nil), g.L1.gBz...)
	l0A, l0B, l0C, l0Bi := g.L0.Cand.Grads()
	gotL0A, gotL0B, gotL0C, gotL0Bi := append([]float64(nil), l0A...), append([]float64(nil), l0B...), append([]float64(nil), l0C...), append([]float64(nil), l0Bi...)
	l1A, l1B, l1C, l1Bi := g.L1.Cand.Grads()
	gotL1A, gotL1B, gotL1C, gotL1Bi := append([]float64(nil), l1A...), append([]float64(nil), l1B...), append([]float64(nil), l1C...), append([]float64(nil), l1Bi...)
	oA, oB, oC, oBi := g.Out.Grads()
	gotOA, gotOB, gotOC, gotOBi := append([]float64(nil), oA...), append([]float64(nil), oB...), append([]float64(nil), oC...), append([]float64(nil), oBi...)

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
	checkSlice("L0.Wz", g.L0.Wz, gotL0Wz)
	checkSlice("L0.Bz", g.L0.Bz, gotL0Bz)
	checkSlice("L1.Wz", g.L1.Wz, gotL1Wz)
	checkSlice("L1.Bz", g.L1.Bz, gotL1Bz)
	checkLayer("L0.Cand", g.L0.Cand, gotL0A, gotL0B, gotL0C, gotL0Bi)
	checkLayer("L1.Cand", g.L1.Cand, gotL1A, gotL1B, gotL1C, gotL1Bi)
	checkLayer("Out", g.Out, gotOA, gotOB, gotOC, gotOBi)
}

func TestStackedPolyGRUGrowPreservesFunction(t *testing.T) {
	vocab := NewVocab("once upon a time there was a little bird ")
	g, err := NewStackedPolyGRU(vocab.Size(), 4, 8, 4, substrate.EdgeAdaptive, 13)
	if err != nil {
		t.Fatal(err)
	}
	ids := vocab.Encode("once upon a time there was a little bird ")
	if _, _, err := g.ComputeBatchChunkGradients([][]int{ids[:12]}); err != nil {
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
		t.Fatalf("StackedPolyGRU GrowHidden was not function-preserving: before=%.12f after=%.12f", beforeCE, afterCE)
	}
}

func TestStackedPolyGRUEvolvePreservesTolerance(t *testing.T) {
	vocab := NewVocab("once upon a time there was a little bird that loved to sing ")
	g, err := NewStackedPolyGRU(vocab.Size(), 4, 6, 6, substrate.EdgeAdaptive, 21)
	if err != nil {
		t.Fatal(err)
	}
	ids := vocab.Encode("once upon a time there was a little bird that loved to sing ")
	if _, _, err := g.ComputeBatchChunkGradients([][]int{ids[:16]}); err != nil {
		t.Fatal(err)
	}
	g.applyAdam(0.01)

	baseline, _, _, _ := g.Evaluate(ids)
	ecfg := substrate.EvolveConfig{
		RelTolerance:     0.01,
		MaxPruneFraction: 0.15,
		AllowPrune:       true,
		AllowRegrow:      true,
		Reallocate:       true,
	}
	_ = g.Evolve(ids, ecfg)
	after, _, _, _ := g.Evaluate(ids)
	if after > baseline*(1.0+ecfg.RelTolerance)+1e-12 {
		t.Fatalf("StackedPolyGRU.Evolve exceeded tolerance: before=%.6f after=%.6f", baseline, after)
	}
}
