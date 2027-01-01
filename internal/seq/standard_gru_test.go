package seq

import (
	"math"
	"testing"

	"unnamed/internal/substrate"
)

func TestStackedTrueGRUBPTTFiniteDifferenceGradients(t *testing.T) {
	vocab := NewVocab("abcde ")
	g, err := NewStackedTrueGRU(vocab.Size(), 3, 4, 42)
	if err != nil {
		t.Fatal(err)
	}
	for j := 0; j < 4; j++ {
		g.L0.Bz[j] = 0.08 * float64(j-1)
		g.L0.Br[j] = -0.05 * float64(j-1)
		g.L0.Bh[j] = 0.04 * float64(j-2)
		g.L1.Bz[j] = -0.07 * float64(j-1)
		g.L1.Br[j] = 0.06 * float64(j-1)
		g.L1.Bh[j] = -0.03 * float64(j-2)
	}
	for o := range g.OutB {
		g.OutB[o] = 0.02 * float64(o-2)
	}

	chunk := vocab.Encode("abc d")
	if _, _, err := g.ComputeBatchChunkGradients([][]int{chunk}); err != nil {
		t.Fatal(err)
	}

	cp := func(s []float64) []float64 { return append([]float64(nil), s...) }
	const eps = 1e-6
	const tol = 1e-5

	check := func(name string, w, got []float64) {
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

	check("Embed", g.Embed, cp(g.gEmbed))
	check("OutW", g.OutW, cp(g.gOutW))
	check("OutB", g.OutB, cp(g.gOutB))
	for name, c := range map[string]*TrueGRUCell{"L0": g.L0, "L1": g.L1} {
		check(name+".Wz", c.Wz, cp(c.gWz))
		check(name+".Uz", c.Uz, cp(c.gUz))
		check(name+".Bz", c.Bz, cp(c.gBz))
		check(name+".Wr", c.Wr, cp(c.gWr))
		check(name+".Ur", c.Ur, cp(c.gUr))
		check(name+".Br", c.Br, cp(c.gBr))
		check(name+".Wh", c.Wh, cp(c.gWh))
		check(name+".Uh", c.Uh, cp(c.gUh))
		check(name+".Bh", c.Bh, cp(c.gBh))
	}
}

func TestStackedPolyGRUBottomUpPromotePreservesFunction(t *testing.T) {
	vocab := NewVocab("once upon a time there was a little bird ")
	g, err := NewStackedPolyGRU(vocab.Size(), 4, 6, 6, substrate.EdgeAdaptive, 29)
	if err != nil {
		t.Fatal(err)
	}
	g.SetActiveDegree(1, 2)
	ids := vocab.Encode("once upon a time there was a little bird ")
	if _, _, err := g.ComputeBatchChunkGradients([][]int{ids[:16]}); err != nil {
		t.Fatal(err)
	}
	g.applyAdam(0.01)

	before, _, _, _ := g.Evaluate(ids)
	evs := g.PromoteTopEdges(ids, 0.20)
	if len(evs) == 0 {
		t.Fatal("expected promotion events")
	}
	after, _, _, _ := g.Evaluate(ids)
	if math.Abs(after-before) > 1e-12 {
		t.Fatalf("PromoteTopEdges was not function-preserving: before=%.12f after=%.12f", before, after)
	}
	h := g.DegreeHistogram()
	if h[2] == 0 {
		t.Fatalf("expected degree-2 promoted edges, got histogram %v", h)
	}

	// Verify promoted edge updates B on next step.
	if _, _, err := g.ComputeBatchChunkGradients([][]int{ids[:16]}); err != nil {
		t.Fatal(err)
	}
	g.applyAdam(0.01)
	ev := evs[0]
	layers := []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out}
	if layers[ev.Layer].B[ev.Edge] == 0 {
		t.Fatalf("promoted edge L%d[%d] remained stuck at B=0 after step", ev.Layer, ev.Edge)
	}
}
