package evolve

import (
	"math"
	"testing"
)

func TestForwardRejectsWrongInputDimension(t *testing.T) {
	n := NewNetwork(1, 2, EdgeQuadratic, 2, 1)
	if _, err := n.Forward([]float64{1, 2}, -1); err == nil {
		t.Fatal("expected dimension error")
	}
}

func checkFiniteDiff(t *testing.T, name string, n *Network, data []Sample) {
	t.Helper()
	n.rebuildAdjacency()
	if _, err := n.computeGradients(data); err != nil {
		t.Fatalf("%s: computeGradients failed: %v", name, err)
	}
	gotE := make([]edgeGrad, len(n.gradE))
	copy(gotE, n.gradE)
	gotB := make([]float64, len(n.gradB))
	copy(gotB, n.gradB)

	const eps = 1e-6
	const tol = 1e-5

	for i := range n.Edges {
		if !n.Edges[i].Active {
			continue
		}
		origA := n.Edges[i].A
		n.Edges[i].A = origA + eps
		lp := n.Loss(data, -1)
		n.Edges[i].A = origA - eps
		lm := n.Loss(data, -1)
		n.Edges[i].A = origA
		fdA := (lp - lm) / (2 * eps)
		if math.Abs(gotE[i].a-fdA) > tol {
			t.Errorf("%s edge %d (%d->%d) dA: got %.8f, fd %.8f", name, i, n.Edges[i].From, n.Edges[i].To, gotE[i].a, fdA)
		}

		if n.Edges[i].Degree >= 2 {
			origB := n.Edges[i].B
			n.Edges[i].B = origB + eps
			lp = n.Loss(data, -1)
			n.Edges[i].B = origB - eps
			lm = n.Loss(data, -1)
			n.Edges[i].B = origB
			fdB := (lp - lm) / (2 * eps)
			if math.Abs(gotE[i].b-fdB) > tol {
				t.Errorf("%s edge %d (%d->%d) dB: got %.8f, fd %.8f", name, i, n.Edges[i].From, n.Edges[i].To, gotE[i].b, fdB)
			}
		}

		if n.Edges[i].Degree >= 3 {
			origC := n.Edges[i].C
			n.Edges[i].C = origC + eps
			lp = n.Loss(data, -1)
			n.Edges[i].C = origC - eps
			lm = n.Loss(data, -1)
			n.Edges[i].C = origC
			fdC := (lp - lm) / (2 * eps)
			if math.Abs(gotE[i].c-fdC) > tol {
				t.Errorf("%s edge %d (%d->%d) dC: got %.8f, fd %.8f", name, i, n.Edges[i].From, n.Edges[i].To, gotE[i].c, fdC)
			}
		}
	}

	for node := n.InputCount; node <= n.outputNode(); node++ {
		orig := n.Biases[node]
		n.Biases[node] = orig + eps
		lp := n.Loss(data, -1)
		n.Biases[node] = orig - eps
		lm := n.Loss(data, -1)
		n.Biases[node] = orig
		fd := (lp - lm) / (2 * eps)
		if math.Abs(gotB[node]-fd) > tol {
			t.Errorf("%s node %d dBias: got %.8f, fd %.8f", name, node, gotB[node], fd)
		}
	}
}

func TestFiniteDifferenceGradients(t *testing.T) {
	data := []Sample{
		{X: []float64{0.3, -0.7, 0.5}, Y: 0.42},
		{X: []float64{-0.8, 0.2, -0.1}, Y: -0.65},
		{X: []float64{0.9, 0.4, 0.8}, Y: 0.11},
	}

	t.Run("dense_quadratic", func(t *testing.T) {
		n := NewNetwork(3, 4, EdgeQuadratic, 4, 42)
		n.Biases[3] = 0.2
		n.Biases[n.outputNode()] = -0.15
		checkFiniteDiff(t, "dense_quadratic", n, data)
	})

	t.Run("dense_scalar", func(t *testing.T) {
		n := NewNetwork(3, 4, EdgeScalar, 4, 42)
		n.Biases[4] = -0.3
		n.Biases[n.outputNode()] = 0.25
		checkFiniteDiff(t, "dense_scalar", n, data)
	})

	t.Run("mixed_degree_1_2_3", func(t *testing.T) {
		n := NewNetwork(3, 4, EdgeAdaptive, 4, 77)
		for i := range n.Edges {
			deg := (i % 3) + 1
			n.Edges[i].Degree = deg
			if deg == 3 {
				n.Edges[i].C = 0.08 * float64((i%5)-2)
			}
		}
		n.Biases[3] = 0.15
		n.Biases[n.outputNode()] = -0.2
		checkFiniteDiff(t, "mixed_degree_1_2_3", n, data)
	})

	t.Run("sparse_orphaned_and_multi_out", func(t *testing.T) {
		n := NewNetwork(3, 4, EdgeQuadratic, 4, 99)
		n.Biases[3] = 0.1
		n.Biases[4] = -0.2
		n.Biases[5] = 0.3

		// Disable outgoing edge of hidden unit 0 (node 3) while keeping its incoming edges active.
		out := n.outputNode()
		for i := range n.Edges {
			if n.Edges[i].From == 3 && n.Edges[i].To == out {
				n.Edges[i].Active = false
			}
		}
		// Disable one incoming edge to hidden unit 1 (node 4).
		for i := range n.Edges {
			if n.Edges[i].From == 1 && n.Edges[i].To == 4 {
				n.Edges[i].Active = false
				break
			}
		}
		// Add a second active outgoing edge from hidden unit 2 (node 5) to out.
		n.Edges = append(n.Edges, Edge{From: 5, To: out, A: -0.27, B: 0.13, Active: true})
		n.gradE = make([]edgeGrad, len(n.Edges))
		n.adam = newAdamState(len(n.Edges), n.totalNodes())

		checkFiniteDiff(t, "sparse_orphaned_and_multi_out", n, data)

		// Explicitly verify that incoming edges to orphaned node 3 received exact 0 gradient.
		for i, e := range n.Edges {
			if e.Active && e.To == 3 {
				if n.gradE[i].a != 0 || n.gradE[i].b != 0 {
					t.Fatalf("orphaned edge %d received non-zero gradient: %+v", i, n.gradE[i])
				}
			}
		}
		if n.gradB[3] != 0 {
			t.Fatalf("orphaned node 3 bias received non-zero gradient: %v", n.gradB[3])
		}
	})
}

func TestEvolutionNeverUsesTestData(t *testing.T) {
	train1, val1, _ := Dataset(200, 11)
	train2, val2, test2 := Dataset(200, 11)
	for i := range test2 {
		test2[i].Y = 1e6 // Corrupt test set heavily; must have zero effect on training/evolution.
	}
	_ = test2

	n1 := NewNetwork(1, 6, EdgeQuadratic, 6, 7)
	n2 := NewNetwork(1, 6, EdgeQuadratic, 6, 7)

	tcfg := TrainConfig{LearningRate: 0.01, Optimizer: OptimizerAdam}
	ecfg := DefaultEvolveConfig()

	if err := n1.Train(train1, 50, tcfg); err != nil {
		t.Fatal(err)
	}
	if err := n2.Train(train2, 50, tcfg); err != nil {
		t.Fatal(err)
	}
	ev1 := n1.Evolve(val1, math.Inf(1), ecfg)
	ev2 := n2.Evolve(val2, math.Inf(1), ecfg)

	if len(ev1) != len(ev2) {
		t.Fatalf("event count mismatch: %d vs %d", len(ev1), len(ev2))
	}
	for i := range n1.Edges {
		if n1.Edges[i] != n2.Edges[i] {
			t.Fatalf("edge %d diverged: %+v vs %+v", i, n1.Edges[i], n2.Edges[i])
		}
	}
}

func TestCumulativePruningToleranceAndOrphanCleanup(t *testing.T) {
	train, val, _ := Dataset(200, 5)
	n := NewNetwork(1, 8, EdgeQuadratic, 8, 3)
	if err := n.Train(train, 100, TrainConfig{LearningRate: 0.01, Optimizer: OptimizerAdam}); err != nil {
		t.Fatal(err)
	}
	baseline := n.Loss(val, -1)
	cfg := EvolveConfig{
		RelTolerance: 0.02,
		AllowPrune:   true,
		AllowRegrow:  false,
	}
	_ = n.Evolve(val, math.Inf(1), cfg)
	after := n.Loss(val, -1)
	if after > baseline*(1.0+cfg.RelTolerance)+1e-12 {
		t.Fatalf("cumulative pruning exceeded tolerance: baseline=%.6f after=%.6f max=%.6f",
			baseline, after, baseline*(1.0+cfg.RelTolerance))
	}

	// Ensure no orphaned active incoming edges remain for any hidden unit without an active outgoing edge.
	for h := 0; h < n.HiddenCount; h++ {
		node := n.InputCount + h
		if len(n.outEdges[node]) == 0 && len(n.inEdges[node]) > 0 {
			t.Fatalf("hidden node %d has %d orphaned active incoming edges", node, len(n.inEdges[node]))
		}
	}
}

func TestFunctionPreservingRegrowth(t *testing.T) {
	train, val, _ := Dataset(200, 17)
	// Start under-capacity: 2 of 4 hidden units active.
	n := NewNetwork(1, 4, EdgeQuadratic, 2, 13)
	tcfg := TrainConfig{LearningRate: 0.01, Optimizer: OptimizerAdam}
	if err := n.Train(train, 50, tcfg); err != nil {
		t.Fatal(err)
	}

	beforeVal := n.Loss(val, -1)
	beforeUnits := n.ActiveHiddenUnits()

	// Supply prevVal == beforeVal to simulate a cross-generation plateau; disable pruning to isolate regrowth.
	events := n.Evolve(val, beforeVal, EvolveConfig{
		PlateauThreshold: 0.01,
		AllowPrune:       false,
		AllowRegrow:      true,
	})
	if len(events) != 1 || events[0].Kind != "regrow_unit" {
		t.Fatalf("expected 1 regrow_unit event, got %+v", events)
	}
	if n.ActiveHiddenUnits() != beforeUnits+1 {
		t.Fatalf("expected active hidden units %d, got %d", beforeUnits+1, n.ActiveHiddenUnits())
	}
	if math.Abs(events[0].After-events[0].Before) > 1e-12 {
		t.Fatalf("regrowth was not function-preserving: before=%.12f after=%.12f", events[0].Before, events[0].After)
	}

	// Verify the regrown unit's outgoing edge receives non-zero gradient and updates on step 1.
	outIdx := events[0].Edge
	if err := n.Train(train, 1, tcfg); err != nil {
		t.Fatal(err)
	}
	if n.Edges[outIdx].A == 0 {
		t.Fatalf("regrown outgoing edge %d remained stuck at A=0 after training step", outIdx)
	}
}

func TestDeterministicReproducibility(t *testing.T) {
	run := func() (float64, int, int64) {
		train, val, test, dim, err := DatasetForTask(TaskMultidimSparse, 200, 107)
		if err != nil {
			t.Fatal(err)
		}
		n := NewNetwork(dim, 6, EdgeQuadratic, 4, 7)
		tcfg := TrainConfig{LearningRate: 0.01, Optimizer: OptimizerAdam}
		ecfg := DefaultEvolveConfig()
		prev := math.Inf(1)
		for g := 0; g < 3; g++ {
			if err := n.Train(train, 25, tcfg); err != nil {
				t.Fatal(err)
			}
			_ = n.Evolve(val, prev, ecfg)
			prev = n.Loss(val, -1)
		}
		return n.Loss(test, -1), n.ActiveEdges(), n.Compute.TotalOps()
	}

	l1, e1, o1 := run()
	l2, e2, o2 := run()
	if l1 != l2 || e1 != e2 || o1 != o2 {
		t.Fatalf("non-deterministic run: (%v, %d, %d) vs (%v, %d, %d)", l1, e1, o1, l2, e2, o2)
	}
}

func TestFoldConstantHiddenUnit(t *testing.T) {
	n := NewNetwork(2, 3, EdgeQuadratic, 3, 21)
	n.Biases[2] = 0.7 // hidden unit 0 has non-zero bias
	n.Biases[n.outputNode()] = -0.1

	// Deactivate all incoming edges to hidden unit 0 (node 2) so it computes a pure constant.
	for i := range n.Edges {
		if n.Edges[i].To == 2 {
			n.Edges[i].Active = false
		}
	}
	n.rebuildAdjacency()

	samples := []Sample{
		{X: []float64{0.5, -0.3}, Y: 0.2},
		{X: []float64{-0.9, 0.8}, Y: -0.4},
	}
	beforePreds := make([]float64, len(samples))
	for i, s := range samples {
		p, err := n.Forward(s.X, -1)
		if err != nil {
			t.Fatal(err)
		}
		beforePreds[i] = p
	}

	ev, ok := n.foldConstantHiddenUnit(2, n.Loss(samples, -1))
	if !ok || ev.Kind != "fold_constant_unit" {
		t.Fatalf("expected fold_constant_unit event, got ok=%v ev=%+v", ok, ev)
	}
	if len(n.outEdges[2]) != 0 {
		t.Fatalf("expected hidden node 2 to have 0 outgoing edges after fold, got %d", len(n.outEdges[2]))
	}
	for i, s := range samples {
		after, err := n.Forward(s.X, -1)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(after-beforePreds[i]) > 1e-12 {
			t.Fatalf("sample %d prediction changed after folding: before=%.12f after=%.12f", i, beforePreds[i], after)
		}
	}
}

func TestGradientGuidedEdgeRegrowth(t *testing.T) {
	// 2 inputs, 2 active hidden units. Input 0 is always 0 (zero gradient), input 1 is 1.0 (non-zero gradient).
	n := NewNetwork(2, 2, EdgeQuadratic, 2, 33)
	// Disable both incoming edges to hidden unit 0 (node 2): edge 0 (from input 0) and edge 1 (from input 1).
	edgeFrom0, edgeFrom1 := -1, -1
	for i, e := range n.Edges {
		if e.To == 2 && e.From == 0 {
			edgeFrom0 = i
			n.Edges[i].Active = false
		}
		if e.To == 2 && e.From == 1 {
			edgeFrom1 = i
			n.Edges[i].Active = false
		}
	}
	n.rebuildAdjacency()

	val := []Sample{
		{X: []float64{0.0, 1.0}, Y: 1.5},
		{X: []float64{0.0, 0.8}, Y: 1.2},
	}
	before := n.Loss(val, -1)
	ev, ok := n.regrowFunctionPreserving(val, before, true)
	if !ok || ev.Kind != "regrow_edge" {
		t.Fatalf("expected regrow_edge event, got ok=%v ev=%+v", ok, ev)
	}
	// Note: with P2(0) = -0.5, input 0 has non-zero dL/dB, while input 1 has both dL/dA and dL/dB.
	// Use scalar mode here to isolate input 1 (x=1) vs input 0 (x=0) cleanly, or verify hypot(gA,gB) picks input 1.
	if ev.Edge != edgeFrom1 {
		t.Fatalf("expected gradient-guided regrowth to pick edge %d (input 1), got edge %d (input 0 is %d)", edgeFrom1, ev.Edge, edgeFrom0)
	}
	if math.Abs(ev.After-ev.Before) > 1e-12 {
		t.Fatalf("edge regrowth was not function-preserving: before=%.12f after=%.12f", ev.Before, ev.After)
	}
}

func TestAdaptiveDegreeDemotionAndPromotion(t *testing.T) {
	train, val, _ := Dataset(200, 29)
	n := NewNetwork(1, 4, EdgeAdaptive, 4, 19)
	if err := n.Train(train, 30, TrainConfig{LearningRate: 0.01, Optimizer: OptimizerAdam}); err != nil {
		t.Fatal(err)
	}
	// Trigger promotion on plateau with all hidden units active and all edges active.
	beforeVal := n.Loss(val, -1)
	ev, ok := n.regrowFunctionPreserving(val, beforeVal, true)
	if !ok || ev.Kind != "promote_degree" {
		t.Fatalf("expected promote_degree event when all edges active, got ok=%v ev=%+v", ok, ev)
	}
	if ev.Degree != 3 {
		t.Fatalf("expected promoted edge degree 3, got %d", ev.Degree)
	}
	if math.Abs(ev.After-ev.Before) > 1e-12 {
		t.Fatalf("degree promotion was not function-preserving: before=%.12f after=%.12f", ev.Before, ev.After)
	}
	// Verify promoted cubic coefficient C updates on step 1.
	if err := n.Train(train, 1, TrainConfig{LearningRate: 0.01, Optimizer: OptimizerAdam}); err != nil {
		t.Fatal(err)
	}
	if n.Edges[ev.Edge].C == 0 {
		t.Fatalf("promoted cubic edge %d remained stuck at C=0 after training step", ev.Edge)
	}
}
