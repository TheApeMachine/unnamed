package seq

import (
	"math"
	"testing"
)

func TestSparseStackedTrueGRUBPTTFiniteDifferenceGradients(t *testing.T) {
	vocab := NewVocab("abcde ")
	g, err := NewSparseStackedTrueGRU(vocab.Size(), 3, 5, 0.50, 77)
	if err != nil {
		t.Fatal(err)
	}
	for j := 0; j < 5; j++ {
		g.L0.Bz[j] = 0.06 * float64(j-2)
		g.L0.Br[j] = -0.05 * float64(j-1)
		g.L0.Bh[j] = 0.04 * float64(j-2)
		g.L1.Bz[j] = -0.07 * float64(j-2)
		g.L1.Br[j] = 0.05 * float64(j-1)
		g.L1.Bh[j] = -0.03 * float64(j-2)
	}
	for o := range g.OutB {
		g.OutB[o] = 0.02 * float64(o-2)
	}

	chunk := vocab.Encode("abc de")
	// Test BOTH sparse mode (active weights) and denseGrads mode (active AND inactive weights for RigL!).
	if _, _, err := g.ComputeBatchChunkGradients([][]int{chunk}, true); err != nil {
		t.Fatal(err)
	}

	cp := func(s []float64) []float64 { return append([]float64(nil), s...) }
	const eps = 1e-6
	const tol = 1e-5

	checkDense := func(name string, w, got []float64) {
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

	checkSparse := func(name string, m *SparseMat, got []float64) {
		for i := range m.Data {
			origW := m.Data[i]
			origM := m.Mask[i]
			m.Mask[i] = true
			m.RebuildIndex()
			m.Data[i] = origW + eps
			lp, _, _, _ := g.Evaluate(chunk)
			m.Data[i] = origW - eps
			lm, _, _, _ := g.Evaluate(chunk)
			m.Data[i] = origW
			m.Mask[i] = origM
			m.RebuildIndex()
			fd := (lp - lm) / (2 * eps)
			if math.Abs(got[i]-fd) > tol {
				t.Fatalf("%s[%d] (active=%v): got %.8f, fd %.8f", name, i, origM, got[i], fd)
			}
		}
	}

	checkDense("Embed", g.Embed, cp(g.gEmbed))
	checkDense("OutW", g.OutW, cp(g.gOutW))
	checkDense("OutB", g.OutB, cp(g.gOutB))
	for name, c := range map[string]*SparseTrueGRUCell{"L0": g.L0, "L1": g.L1} {
		checkSparse(name+".Wz", c.Wz, cp(c.gWz))
		checkSparse(name+".Uz", c.Uz, cp(c.gUz))
		checkDense(name+".Bz", c.Bz, cp(c.gBz))
		checkSparse(name+".Wr", c.Wr, cp(c.gWr))
		checkSparse(name+".Ur", c.Ur, cp(c.gUr))
		checkDense(name+".Br", c.Br, cp(c.gBr))
		checkSparse(name+".Wh", c.Wh, cp(c.gWh))
		checkSparse(name+".Uh", c.Uh, cp(c.gUh))
		checkDense(name+".Bh", c.Bh, cp(c.gBh))
	}

	// Verify sparse-mode backward matches dense-mode backward on all active entries.
	denseL0Wh := cp(g.L0.gWh)
	denseL1Uz := cp(g.L1.gUz)
	if _, _, err := g.ComputeBatchChunkGradients([][]int{chunk}, false); err != nil {
		t.Fatal(err)
	}
	for _, idx := range g.L0.Wh.Active {
		if math.Abs(g.L0.gWh[idx]-denseL0Wh[idx]) > 1e-12 {
			t.Fatalf("sparse vs dense mismatch L0.Wh[%d]: %.12f vs %.12f", idx, g.L0.gWh[idx], denseL0Wh[idx])
		}
	}
	for _, idx := range g.L1.Uz.Active {
		if math.Abs(g.L1.gUz[idx]-denseL1Uz[idx]) > 1e-12 {
			t.Fatalf("sparse vs dense mismatch L1.Uz[%d]: %.12f vs %.12f", idx, g.L1.gUz[idx], denseL1Uz[idx])
		}
	}
}

func TestSparseStackedTrueGRURigLPreservesParamCount(t *testing.T) {
	vocab := NewVocab("once upon a time there was a candle ")
	g, err := NewSparseStackedTrueGRU(vocab.Size(), 4, 8, 0.45, 99)
	if err != nil {
		t.Fatal(err)
	}
	ids := vocab.Encode("once upon a time there was a candle ")
	beforeParams := g.Parameters()
	beforeHist := g.DegreeHistogram()

	if _, _, err := g.ComputeBatchChunkGradients([][]int{ids[:18]}, true); err != nil {
		t.Fatal(err)
	}
	g.applyAdam(0.01)

	if _, _, err := g.ComputeBatchChunkGradients([][]int{ids[:18]}, true); err != nil {
		t.Fatal(err)
	}
	swapped, rops := g.RewireRigL(0.25)
	if swapped == 0 || rops == 0 {
		t.Fatalf("expected non-zero swaps/ops, got swapped=%d rops=%d", swapped, rops)
	}
	afterParams := g.Parameters()
	afterHist := g.DegreeHistogram()
	if afterParams != beforeParams || afterHist != beforeHist {
		t.Fatalf("RigL changed parameter budget: before=%d %v, after=%d %v", beforeParams, beforeHist, afterParams, afterHist)
	}
	// Verify every newly active zero weight has reset Adam state.
	for _, c := range []*SparseTrueGRUCell{g.L0, g.L1} {
		for _, idx := range c.Wh.Active {
			if c.Wh.Data[idx] == 0 && (c.mWh[idx] != 0 || c.vWh[idx] != 0 || c.tWh[idx] != 0) {
				t.Fatalf("newly grown L.Wh[%d] did not reset Adam state", idx)
			}
		}
	}
}
