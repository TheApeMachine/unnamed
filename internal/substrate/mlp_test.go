package substrate

import (
	"math"
	"testing"
)

func checkMLPFiniteDiff(t *testing.T, name string, m *MLP, batch []Sample) {
	t.Helper()
	if _, _, err := m.ComputeBatchGradients(batch); err != nil {
		t.Fatalf("%s: ComputeBatchGradients failed: %v", name, err)
	}

	// Copy analytical gradients before perturbing parameters.
	type layerGrad struct {
		gA, gB, gC, gBias []float64
	}
	got := make([]layerGrad, len(m.Layers))
	for li, l := range m.Layers {
		got[li] = layerGrad{
			gA:    append([]float64(nil), l.gA...),
			gB:    append([]float64(nil), l.gB...),
			gC:    append([]float64(nil), l.gC...),
			gBias: append([]float64(nil), l.gBias...),
		}
	}

	const eps = 1e-6
	const tol = 1e-5

	for li, l := range m.Layers {
		for idx, deg := range l.Degree {
			if deg == 0 {
				if got[li].gA[idx] != 0 || got[li].gB[idx] != 0 || got[li].gC[idx] != 0 {
					t.Errorf("%s L%d edge %d (deg 0) non-zero grad", name, li, idx)
				}
				continue
			}

			origA := l.A[idx]
			l.A[idx] = origA + eps
			lp, _, _ := m.Evaluate(batch)
			l.A[idx] = origA - eps
			lm, _, _ := m.Evaluate(batch)
			l.A[idx] = origA
			fdA := (lp - lm) / (2 * eps)
			if math.Abs(got[li].gA[idx]-fdA) > tol {
				t.Errorf("%s L%d edge %d dA: got %.8f, fd %.8f", name, li, idx, got[li].gA[idx], fdA)
			}

			if deg >= 2 {
				origB := l.B[idx]
				l.B[idx] = origB + eps
				lp, _, _ = m.Evaluate(batch)
				l.B[idx] = origB - eps
				lm, _, _ = m.Evaluate(batch)
				l.B[idx] = origB
				fdB := (lp - lm) / (2 * eps)
				if math.Abs(got[li].gB[idx]-fdB) > tol {
					t.Errorf("%s L%d edge %d dB: got %.8f, fd %.8f", name, li, idx, got[li].gB[idx], fdB)
				}
			}

			if deg >= 3 {
				origC := l.C[idx]
				l.C[idx] = origC + eps
				lp, _, _ = m.Evaluate(batch)
				l.C[idx] = origC - eps
				lm, _, _ = m.Evaluate(batch)
				l.C[idx] = origC
				fdC := (lp - lm) / (2 * eps)
				if math.Abs(got[li].gC[idx]-fdC) > tol {
					t.Errorf("%s L%d edge %d dC: got %.8f, fd %.8f", name, li, idx, got[li].gC[idx], fdC)
				}
			}
		}

		for o := 0; o < l.OutDim; o++ {
			orig := l.Bias[o]
			l.Bias[o] = orig + eps
			lp, _, _ := m.Evaluate(batch)
			l.Bias[o] = orig - eps
			lm, _, _ := m.Evaluate(batch)
			l.Bias[o] = orig
			fd := (lp - lm) / (2 * eps)
			if math.Abs(got[li].gBias[o]-fd) > tol {
				t.Errorf("%s L%d bias %d: got %.8f, fd %.8f", name, li, o, got[li].gBias[o], fd)
			}
		}
	}
}

func TestDeepFiniteDifferenceGradients(t *testing.T) {
	t.Run("3layer_cross_entropy_mixed_degrees", func(t *testing.T) {
		m, err := NewMLP([]int{4, 5, 4, 3}, EdgeAdaptive, LossCrossEntropy, 42)
		if err != nil {
			t.Fatal(err)
		}
		for li, l := range m.Layers {
			for idx := range l.Degree {
				deg := uint8((idx + li) % 4) // 0, 1, 2, 3
				l.Degree[idx] = deg
				if deg == 3 {
					l.C[idx] = 0.09 * float64((idx%5)-2)
				}
			}
			// Guarantee at least one active edge per output neuron.
			for o := 0; o < l.OutDim; o++ {
				l.Degree[o*l.InDim] = 2
				l.Bias[o] = 0.1 * float64(o-1)
			}
			l.RebuildIndex()
		}
		batch := []Sample{
			{X: []float64{0.4, -0.6, 0.2, 0.8}, Label: 0},
			{X: []float64{-0.7, 0.3, -0.5, 0.1}, Label: 1},
			{X: []float64{0.1, 0.9, -0.2, -0.4}, Label: 2},
		}
		checkMLPFiniteDiff(t, "3layer_ce_mixed", m, batch)
	})

	t.Run("3layer_mse_vector_output", func(t *testing.T) {
		m, err := NewMLP([]int{3, 4, 3, 2}, EdgeAdaptive, LossMSE, 99)
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range m.Layers {
			for idx := range l.Degree {
				l.Degree[idx] = uint8((idx % 3) + 1)
				if l.Degree[idx] == 3 {
					l.C[idx] = -0.07
				}
			}
			l.RebuildIndex()
		}
		batch := []Sample{
			{X: []float64{0.5, -0.2, 0.7}, Target: []float64{0.3, -0.6}},
			{X: []float64{-0.4, 0.8, -0.1}, Target: []float64{-0.2, 0.5}},
		}
		checkMLPFiniteDiff(t, "3layer_mse_vec", m, batch)
	})
}

func TestDeepEvolutionPreservesToleranceAndExpandsCleanly(t *testing.T) {
	train, val, _, inDim, numClasses := MultidimClassifyDataset(400, 17)
	m, err := NewMLP([]int{inDim, 8, 6, numClasses}, EdgeAdaptive, LossCrossEntropy, 7)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.TrainSteps(train, 40, TrainConfig{LearningRate: 0.01, BatchSize: 32}); err != nil {
		t.Fatal(err)
	}

	baseline, _, _ := m.Evaluate(val)
	cfg := DefaultEvolveConfig()
	cfg.RelTolerance = 0.02
	cfg.AllowRegrow = false
	_ = m.Evolve(val, math.Inf(1), cfg)
	after, _, _ := m.Evaluate(val)
	if after > baseline*(1.0+cfg.RelTolerance)+1e-12 {
		t.Fatalf("deep pruning exceeded cumulative tolerance: baseline=%.6f after=%.6f", baseline, after)
	}

	// Test function-preserving expansion (regrow_edge or promote_degree).
	beforeExp, _, _ := m.Evaluate(val)
	ev, ok := m.expandFunctionPreserving(val, beforeExp)
	if !ok {
		t.Fatal("expected expansion event")
	}
	if math.Abs(ev.After-ev.Before) > 1e-12 {
		t.Fatalf("deep expansion %s was not function-preserving: before=%.12f after=%.12f", ev.Kind, ev.Before, ev.After)
	}
}

func TestDeepDeterministicReproducibility(t *testing.T) {
	run := func() (float64, int, int64) {
		train, val, test, inDim, numClasses := MultidimClassifyDataset(300, 107)
		m, err := NewMLP([]int{inDim, 8, 6, numClasses}, EdgeAdaptive, LossCrossEntropy, 7)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.TrainSteps(train, 30, TrainConfig{LearningRate: 0.01, BatchSize: 32}); err != nil {
			t.Fatal(err)
		}
		_ = m.Evolve(val, math.Inf(1), DefaultEvolveConfig())
		loss, _, _ := m.Evaluate(test)
		return loss, m.ActiveEdges(), m.Compute.TotalOps()
	}

	l1, e1, o1 := run()
	l2, e2, o2 := run()
	if l1 != l2 || e1 != e2 || o1 != o2 {
		t.Fatalf("non-deterministic deep run: (%v,%d,%d) vs (%v,%d,%d)", l1, e1, o1, l2, e2, o2)
	}
}
