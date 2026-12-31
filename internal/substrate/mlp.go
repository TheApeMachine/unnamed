package substrate

import (
	"fmt"
	"math"
)

type LossKind string

const (
	LossCrossEntropy LossKind = "cross_entropy"
	LossMSE          LossKind = "mse"
)

type Sample struct {
	X      []float64
	Label  int       // Used when LossKind == LossCrossEntropy
	Target []float64 // Used when LossKind == LossMSE
}

type ComputeStats struct {
	TrainOps    int64 `json:"train_ops"`
	RecoveryOps int64 `json:"recovery_ops"`
	EvolveOps   int64 `json:"evolve_ops"`
}

func (c ComputeStats) TotalOps() int64 {
	return c.TrainOps + c.RecoveryOps + c.EvolveOps
}

// MLP is an arbitrary-depth feed-forward network built from PolyLayer blocks.
type MLP struct {
	Widths   []int        `json:"widths"`
	EdgeKind EdgeKind     `json:"edge_kind"`
	LossKind LossKind     `json:"loss_kind"`
	Layers   []*PolyLayer `json:"layers"`
	Compute  ComputeStats `json:"compute"`

	probsBuf []float64
	dLogits  []float64
	hLogits  []float64
	rng      *RNG
}

func NewMLP(widths []int, kind EdgeKind, lossKind LossKind, seed int64) (*MLP, error) {
	if len(widths) < 2 {
		return nil, fmt.Errorf("need at least 2 widths (input and output), got %d", len(widths))
	}
	if kind == "" {
		kind = EdgeAdaptive
	}
	if lossKind == "" {
		lossKind = LossCrossEntropy
	}
	r := NewRNG(seed)
	layers := make([]*PolyLayer, len(widths)-1)
	for i := 0; i < len(widths)-1; i++ {
		applyTanh := i < len(widths)-2
		layers[i] = NewPolyLayer(widths[i], widths[i+1], kind, applyTanh, r)
	}
	outDim := widths[len(widths)-1]
	wCopy := make([]int, len(widths))
	copy(wCopy, widths)
	return &MLP{
		Widths:   wCopy,
		EdgeKind: kind,
		LossKind: lossKind,
		Layers:   layers,
		probsBuf: make([]float64, outDim),
		dLogits:  make([]float64, outDim),
		hLogits:  make([]float64, outDim),
		rng:      r,
	}, nil
}

func (m *MLP) Forward(x []float64) ([]float64, int64, error) {
	if len(x) != m.Widths[0] {
		return nil, 0, fmt.Errorf("input dimension: got %d, want %d", len(x), m.Widths[0])
	}
	cur := x
	var totalOps int64
	for _, l := range m.Layers {
		var ops int64
		cur, ops = l.Forward(cur)
		totalOps += ops
	}
	return cur, totalOps, nil
}

// softmaxInto computes numerically stable softmax(logits) into dst and returns ops.
func softmaxInto(logits, dst []float64) int64 {
	maxL := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > maxL {
			maxL = logits[i]
		}
	}
	sum := 0.0
	for i, v := range logits {
		e := math.Exp(v - maxL)
		dst[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := range dst {
		dst[i] *= inv
	}
	return int64(len(logits) * 6)
}

func (m *MLP) sampleLossAndGrad(logits []float64, s Sample) (loss float64, ops int64) {
	if m.LossKind == LossCrossEntropy {
		ops += softmaxInto(logits, m.probsBuf)
		pTarget := m.probsBuf[s.Label]
		if pTarget < 1e-15 {
			pTarget = 1e-15
		}
		loss = -math.Log(pTarget)
		for k, p := range m.probsBuf {
			m.dLogits[k] = p
			m.hLogits[k] = p * (1.0 - p)
		}
		m.dLogits[s.Label] -= 1.0
		ops += int64(len(logits)*3 + 4)
		return loss, ops
	}

	// MSE loss over vector targets.
	invK := 1.0 / float64(len(logits))
	for k, v := range logits {
		d := v - s.Target[k]
		loss += d * d * invK
		m.dLogits[k] = 2.0 * d * invK
		m.hLogits[k] = 2.0 * invK
	}
	ops += int64(len(logits) * 4)
	return loss, ops
}

// BackwardCrossEntropy computes softmax cross-entropy loss for logits/label and
// backpropagates through all layers, returning the loss, gradient w.r.t. the
// MLP input vector (for upstream embedding updates), and exact op count.
func (m *MLP) BackwardCrossEntropy(logits []float64, label int, scale float64) (loss float64, dIn []float64, ops int64) {
	loss, lops := m.sampleLossAndGrad(logits, Sample{Label: label})
	ops += lops
	dCur := m.dLogits
	s := scale
	for li := len(m.Layers) - 1; li >= 0; li-- {
		var bops int64
		dCur, bops = m.Layers[li].Backward(dCur, s, true)
		ops += bops
		s = 1.0
	}
	return loss, dCur, ops
}

// Evaluate returns mean loss, classification accuracy (for CrossEntropy), and ops.
func (m *MLP) Evaluate(data []Sample) (loss, acc float64, ops int64) {
	if len(data) == 0 {
		return math.Inf(1), 0, 0
	}
	correct := 0
	for _, s := range data {
		logits, fops, err := m.Forward(s.X)
		ops += fops
		if err != nil {
			return math.Inf(1), 0, ops
		}
		if m.LossKind == LossCrossEntropy {
			ops += softmaxInto(logits, m.probsBuf)
			p := m.probsBuf[s.Label]
			if p < 1e-15 {
				p = 1e-15
			}
			loss += -math.Log(p)
			bestK := 0
			for k := 1; k < len(logits); k++ {
				if logits[k] > logits[bestK] {
					bestK = k
				}
			}
			if bestK == s.Label {
				correct++
			}
		} else {
			invK := 1.0 / float64(len(logits))
			for k, v := range logits {
				d := v - s.Target[k]
				loss += d * d * invK
			}
			ops += int64(len(logits) * 3)
		}
	}
	n := float64(len(data))
	return loss / n, float64(correct) / n, ops
}

func (m *MLP) ActiveEdges() int {
	total := 0
	for _, l := range m.Layers {
		total += l.ActiveEdges()
	}
	return total
}

func (m *MLP) Parameters() int {
	total := 0
	for _, l := range m.Layers {
		total += l.Parameters()
	}
	return total
}

func (m *MLP) DegreeHistogram() [4]int {
	var h [4]int
	for _, l := range m.Layers {
		for _, d := range l.Degree {
			if d > 3 {
				d = 3
			}
			h[d]++
		}
	}
	return h
}

func (m *MLP) ActiveEdgesPerInput() []int {
	l0 := m.Layers[0]
	counts := make([]int, l0.InDim)
	for o := 0; o < l0.OutDim; o++ {
		for _, i := range l0.activeCols[o] {
			counts[i]++
		}
	}
	return counts
}

func (m *MLP) IsFinite() bool {
	for _, l := range m.Layers {
		if !l.IsFinite() {
			return false
		}
	}
	return true
}

type MLPSnapshot struct {
	Layers []LayerSnapshot
}

func (m *MLP) Snapshot() MLPSnapshot {
	snaps := make([]LayerSnapshot, len(m.Layers))
	for i, l := range m.Layers {
		snaps[i] = l.Snapshot()
	}
	return MLPSnapshot{Layers: snaps}
}

func (m *MLP) Restore(s MLPSnapshot) {
	for i, l := range m.Layers {
		l.Restore(s.Layers[i])
	}
}
