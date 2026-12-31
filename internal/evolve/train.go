package evolve

import (
	"fmt"
	"math"
)

type OptimizerKind string

const (
	OptimizerAdam OptimizerKind = "adam"
	OptimizerSGD  OptimizerKind = "sgd"
)

type TrainConfig struct {
	LearningRate float64
	Optimizer    OptimizerKind
	Recovery     bool
}

type edgeGrad struct {
	a, b float64
}

type adamParam struct {
	m, v float64
	t    int
}

type adamState struct {
	edgeA []adamParam
	edgeB []adamParam
	bias  []adamParam
}

func newAdamState(numEdges, numNodes int) *adamState {
	return &adamState{
		edgeA: make([]adamParam, numEdges),
		edgeB: make([]adamParam, numEdges),
		bias:  make([]adamParam, numNodes),
	}
}

func (a *adamState) resetEdge(idx int) {
	if idx >= 0 && idx < len(a.edgeA) {
		a.edgeA[idx] = adamParam{}
		a.edgeB[idx] = adamParam{}
	}
}

func (a *adamState) resetBias(node int) {
	if node >= 0 && node < len(a.bias) {
		a.bias[node] = adamParam{}
	}
}

func adamUpdate(p *adamParam, g, lr float64) float64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	p.t++
	p.m = beta1*p.m + (1-beta1)*g
	p.v = beta2*p.v + (1-beta2)*g*g
	mHat := p.m / (1 - math.Pow(beta1, float64(p.t)))
	vHat := p.v / (1 - math.Pow(beta2, float64(p.t)))
	return lr * mHat / (math.Sqrt(vHat) + eps)
}

// computeGradients accumulates full-batch MSE gradients into n.gradE and n.gradB
// and returns the exact arithmetic op count for this forward+backward pass.
func (n *Network) computeGradients(data []Sample) (int64, error) {
	if len(data) == 0 {
		return 0, fmt.Errorf("empty training dataset")
	}
	clear(n.gradE)
	clear(n.gradB)

	values := n.values
	out := n.outputNode()
	quad := n.EdgeKind == EdgeQuadratic
	fwdEdgeOps := n.edgeForwardOps()
	bwdEdgeOps := int64(2) // delta*v, add
	if quad {
		bwdEdgeOps = 7 // 1.5*v*v-0.5, delta*v, delta*p2, 2 adds
	}
	invN := 2.0 / float64(len(data))
	var ops int64

	for _, s := range data {
		if len(s.X) != n.InputCount {
			return ops, fmt.Errorf("input dimension: got %d, want %d", len(s.X), n.InputCount)
		}
		copy(values, s.X)

		// Forward pass: hidden layer.
		for h := 0; h < n.HiddenCount; h++ {
			node := n.InputCount + h
			if len(n.outEdges[node]) == 0 {
				values[node] = 0
				continue
			}
			sum := n.Biases[node]
			for _, idx := range n.inEdges[node] {
				e := n.Edges[idx]
				v := values[e.From]
				if quad {
					sum += e.A*v + e.B*(1.5*v*v-0.5)
				} else {
					sum += e.A * v
				}
				ops += fwdEdgeOps
			}
			values[node] = math.Tanh(sum)
			ops += 10
		}

		// Forward pass: output node.
		pred := n.Biases[out]
		for _, idx := range n.inEdges[out] {
			e := n.Edges[idx]
			v := values[e.From]
			if quad {
				pred += e.A*v + e.B*(1.5*v*v-0.5)
			} else {
				pred += e.A * v
			}
			ops += fwdEdgeOps
		}

		// Backward pass: output node.
		deltaOut := (pred - s.Y) * invN
		n.gradB[out] += deltaOut
		ops += 3

		for _, idx := range n.inEdges[out] {
			e := n.Edges[idx]
			v := values[e.From]
			n.gradE[idx].a += deltaOut * v
			if quad {
				n.gradE[idx].b += deltaOut * (1.5*v*v - 0.5)
			}
			ops += bwdEdgeOps
		}

		// Backward pass: hidden layer.
		for h := 0; h < n.HiddenCount; h++ {
			node := n.InputCount + h
			if len(n.outEdges[node]) == 0 {
				// Disconnected hidden unit has zero outgoing derivative.
				continue
			}
			v := values[node]
			sumOut := 0.0
			for _, idx := range n.outEdges[node] {
				e := n.Edges[idx]
				if e.To == out {
					if quad {
						sumOut += e.A + 3*e.B*v
						ops += 3
					} else {
						sumOut += e.A
						ops += 1
					}
				}
			}
			delta := deltaOut * sumOut * (1 - v*v)
			n.gradB[node] += delta
			ops += 4

			for _, idx := range n.inEdges[node] {
				e := n.Edges[idx]
				vf := values[e.From]
				n.gradE[idx].a += delta * vf
				if quad {
					n.gradE[idx].b += delta * (1.5*vf*vf - 0.5)
				}
				ops += bwdEdgeOps
			}
		}
	}
	return ops, nil
}

func (n *Network) step(data []Sample, cfg TrainConfig) (int64, error) {
	ops, err := n.computeGradients(data)
	if err != nil {
		return ops, err
	}

	useAdam := cfg.Optimizer == "" || cfg.Optimizer == OptimizerAdam
	quad := n.EdgeKind == EdgeQuadratic
	lr := cfg.LearningRate
	updateCost := int64(2)
	if useAdam {
		updateCost = 10
	}

	out := n.outputNode()
	for i := range n.Edges {
		e := n.Edges[i]
		if !e.Active {
			continue
		}
		if e.To != out && len(n.outEdges[e.To]) == 0 {
			continue
		}
		if useAdam {
			n.Edges[i].A -= adamUpdate(&n.adam.edgeA[i], n.gradE[i].a, lr)
			ops += updateCost
			if quad {
				n.Edges[i].B -= adamUpdate(&n.adam.edgeB[i], n.gradE[i].b, lr)
				ops += updateCost
			}
		} else {
			n.Edges[i].A -= lr * n.gradE[i].a
			ops += updateCost
			if quad {
				n.Edges[i].B -= lr * n.gradE[i].b
				ops += updateCost
			}
		}
	}

	// Update active hidden biases and output bias.
	for h := 0; h < n.HiddenCount; h++ {
		node := n.InputCount + h
		if len(n.outEdges[node]) == 0 {
			continue
		}
		if useAdam {
			n.Biases[node] -= adamUpdate(&n.adam.bias[node], n.gradB[node], lr)
		} else {
			n.Biases[node] -= lr * n.gradB[node]
		}
		ops += updateCost
	}
	if useAdam {
		n.Biases[out] -= adamUpdate(&n.adam.bias[out], n.gradB[out], lr)
	} else {
		n.Biases[out] -= lr * n.gradB[out]
	}
	ops += updateCost

	if !n.IsFinite() {
		return ops, fmt.Errorf("non-finite parameters detected during training")
	}
	return ops, nil
}

// Train runs full-batch optimization for the requested number of steps.
func (n *Network) Train(data []Sample, steps int, cfg TrainConfig) error {
	for s := 0; s < steps; s++ {
		ops, err := n.step(data, cfg)
		if cfg.Recovery {
			n.Compute.RecoveryOps += ops
		} else {
			n.Compute.TrainOps += ops
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// TrainBudget runs full-batch optimization until total measured compute reaches maxTotalOps.
// Returns the number of steps executed.
func (n *Network) TrainBudget(data []Sample, maxTotalOps int64, cfg TrainConfig) (int, error) {
	steps := 0
	for n.Compute.TotalOps() < maxTotalOps {
		ops, err := n.step(data, cfg)
		if cfg.Recovery {
			n.Compute.RecoveryOps += ops
		} else {
			n.Compute.TrainOps += ops
		}
		if err != nil {
			return steps, err
		}
		steps++
	}
	return steps, nil
}

// TrainBudgetEarlyStop runs full-batch optimization with cosine LR decay and
// periodic validation checkpointing up to maxTotalOps, then restores the best
// validation checkpoint. Validation op costs are charged to EvolveOps so total
// measured compute remains strictly matched.
func (n *Network) TrainBudgetEarlyStop(train, val []Sample, maxTotalOps int64, valInterval int, cfg TrainConfig) (int, error) {
	if valInterval <= 0 {
		valInterval = 50
	}
	baseLR := cfg.LearningRate
	minLR := baseLR * 0.25
	bestVal, vops := n.lossWithOps(val, -1)
	n.Compute.EvolveOps += vops
	bestSnap := n.Snapshot()

	steps := 0
	for n.Compute.TotalOps() < maxTotalOps {
		progress := float64(n.Compute.TotalOps()) / float64(maxTotalOps)
		if progress > 1 {
			progress = 1
		}
		stepCfg := cfg
		stepCfg.LearningRate = minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))

		ops, err := n.step(train, stepCfg)
		if cfg.Recovery {
			n.Compute.RecoveryOps += ops
		} else {
			n.Compute.TrainOps += ops
		}
		if err != nil {
			return steps, err
		}
		steps++

		if len(val) > 0 && steps%valInterval == 0 && n.Compute.TotalOps() < maxTotalOps {
			v, eops := n.lossWithOps(val, -1)
			n.Compute.EvolveOps += eops
			if IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = n.Snapshot()
			}
		}
	}

	if len(val) > 0 {
		v, eops := n.lossWithOps(val, -1)
		n.Compute.EvolveOps += eops
		if IsFinite(v) && v < bestVal {
			bestSnap = n.Snapshot()
		}
		n.Restore(bestSnap)
	}
	return steps, nil
}

// computeInactiveInputGradMagnitudes computes hypot(dL/dA, dL/dB) on data for
// every inactive input->hidden edge whose destination hidden unit has an active
// outgoing edge.
func (n *Network) computeInactiveInputGradMagnitudes(data []Sample) ([]float64, int64, error) {
	if len(data) == 0 {
		return nil, 0, fmt.Errorf("empty dataset")
	}
	gA := make([]float64, len(n.Edges))
	gB := make([]float64, len(n.Edges))
	values := n.values
	out := n.outputNode()
	quad := n.EdgeKind == EdgeQuadratic
	fwdEdgeOps := n.edgeForwardOps()
	invN := 2.0 / float64(len(data))
	var ops int64

	// Pre-index inactive input->hidden edges targeting active hidden units.
	inactiveByHidden := make([][]int, n.HiddenCount)
	for i, e := range n.Edges {
		if e.Active || e.To == out || e.To < n.InputCount {
			continue
		}
		if len(n.outEdges[e.To]) == 0 {
			continue
		}
		h := e.To - n.InputCount
		inactiveByHidden[h] = append(inactiveByHidden[h], i)
	}

	for _, s := range data {
		copy(values, s.X)
		for h := 0; h < n.HiddenCount; h++ {
			node := n.InputCount + h
			if len(n.outEdges[node]) == 0 {
				values[node] = 0
				continue
			}
			sum := n.Biases[node]
			for _, idx := range n.inEdges[node] {
				e := n.Edges[idx]
				v := values[e.From]
				if quad {
					sum += e.A*v + e.B*(1.5*v*v-0.5)
				} else {
					sum += e.A * v
				}
				ops += fwdEdgeOps
			}
			values[node] = math.Tanh(sum)
			ops += 10
		}

		pred := n.Biases[out]
		for _, idx := range n.inEdges[out] {
			e := n.Edges[idx]
			v := values[e.From]
			if quad {
				pred += e.A*v + e.B*(1.5*v*v-0.5)
			} else {
				pred += e.A * v
			}
			ops += fwdEdgeOps
		}

		deltaOut := (pred - s.Y) * invN
		ops += 3

		for h := 0; h < n.HiddenCount; h++ {
			if len(inactiveByHidden[h]) == 0 {
				continue
			}
			node := n.InputCount + h
			v := values[node]
			sumOut := 0.0
			for _, idx := range n.outEdges[node] {
				e := n.Edges[idx]
				if e.To == out {
					if quad {
						sumOut += e.A + 3*e.B*v
						ops += 3
					} else {
						sumOut += e.A
						ops += 1
					}
				}
			}
			delta := deltaOut * sumOut * (1 - v*v)
			ops += 4
			for _, idx := range inactiveByHidden[h] {
				e := n.Edges[idx]
				vf := values[e.From]
				gA[idx] += delta * vf
				if quad {
					gB[idx] += delta * (1.5*vf*vf - 0.5)
					ops += 7
				} else {
					ops += 2
				}
			}
		}
	}

	mags := make([]float64, len(n.Edges))
	for i := range mags {
		mags[i] = math.Hypot(gA[i], gB[i])
	}
	return mags, ops, nil
}
