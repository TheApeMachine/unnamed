package evolve

import (
	"fmt"
	"math"
)

type EdgeKind string

const (
	EdgeQuadratic EdgeKind = "quadratic"
	EdgeScalar    EdgeKind = "scalar"
	EdgeAdaptive  EdgeKind = "adaptive"
)

type Sample struct {
	X []float64
	Y float64
}

type Edge struct {
	From   int     `json:"from"`
	To     int     `json:"to"`
	A      float64 `json:"a"`
	B      float64 `json:"b,omitempty"`
	C      float64 `json:"c,omitempty"`
	Degree int     `json:"degree"`
	Active bool    `json:"active"`
}

// ComputeStats tracks explicit arithmetic operations across all phases so
// fixed and evolving architectures can be compared at matched compute.
type ComputeStats struct {
	TrainOps    int64 `json:"train_ops"`
	RecoveryOps int64 `json:"recovery_ops"`
	EvolveOps   int64 `json:"evolve_ops"`
}

func (c ComputeStats) TotalOps() int64 {
	return c.TrainOps + c.RecoveryOps + c.EvolveOps
}

type Network struct {
	InputCount  int          `json:"input_count"`
	HiddenCount int          `json:"hidden_count"`
	EdgeKind    EdgeKind     `json:"edge_kind"`
	MaxDegree   int          `json:"max_degree"`
	Edges       []Edge       `json:"edges"`
	Biases      []float64    `json:"biases"`
	Compute     ComputeStats `json:"compute"`

	// Pre-grouped active adjacency lists and reusable scratch buffers.
	inEdges  [][]int
	outEdges [][]int
	values   []float64
	gradE    []edgeGrad
	gradB    []float64
	adam     *adamState
	rng      *rng
}

func defaultMaxDegree(kind EdgeKind) int {
	switch kind {
	case EdgeScalar:
		return 1
	case EdgeAdaptive:
		return 3
	default:
		return 2
	}
}

func defaultInitDegree(kind EdgeKind) int {
	switch kind {
	case EdgeScalar:
		return 1
	default:
		return 2
	}
}

// NewNetwork builds a feed-forward network with optional sparse initialization.
// If initActiveHidden <= 0 or > hiddenCount, all hidden units start active.
func NewNetwork(inputCount, hiddenCount int, kind EdgeKind, initActiveHidden int, seed int64) *Network {
	if kind == "" {
		kind = EdgeQuadratic
	}
	if initActiveHidden <= 0 || initActiveHidden > hiddenCount {
		initActiveHidden = hiddenCount
	}
	r := newRNG(seed)
	totalNodes := inputCount + hiddenCount + 1
	initDeg := defaultInitDegree(kind)
	n := &Network{
		InputCount:  inputCount,
		HiddenCount: hiddenCount,
		EdgeKind:    kind,
		MaxDegree:   defaultMaxDegree(kind),
		Biases:      make([]float64, totalNodes),
		values:      make([]float64, totalNodes),
		gradB:       make([]float64, totalNodes),
		rng:         r,
	}

	inScale := 1.0 / math.Sqrt(float64(inputCount))
	outScale := 1.0 / math.Sqrt(float64(initActiveHidden))

	for h := 0; h < hiddenCount; h++ {
		active := h < initActiveHidden
		deg := 0
		if active {
			deg = initDeg
		}
		hiddenNode := inputCount + h
		for in := 0; in < inputCount; in++ {
			var a, b float64
			if active {
				a = (r.Float64()*2 - 1) * 0.5 * inScale
				if deg >= 2 {
					b = (r.Float64()*2 - 1) * 0.1 * inScale
				}
			}
			n.Edges = append(n.Edges, Edge{
				From:   in,
				To:     hiddenNode,
				A:      a,
				B:      b,
				Degree: deg,
				Active: active,
			})
		}
		var a, b float64
		if active {
			a = (r.Float64()*2 - 1) * 0.5 * outScale
			if deg >= 2 {
				b = (r.Float64()*2 - 1) * 0.1 * outScale
			}
		}
		n.Edges = append(n.Edges, Edge{
			From:   hiddenNode,
			To:     inputCount + hiddenCount,
			A:      a,
			B:      b,
			Degree: deg,
			Active: active,
		})
	}

	n.gradE = make([]edgeGrad, len(n.Edges))
	n.adam = newAdamState(len(n.Edges), totalNodes)
	n.rebuildAdjacency()
	return n
}

func (n *Network) totalNodes() int {
	return n.InputCount + n.HiddenCount + 1
}

func (n *Network) outputNode() int {
	return n.InputCount + n.HiddenCount
}

func (n *Network) rebuildAdjacency() {
	total := n.totalNodes()
	if len(n.inEdges) != total {
		n.inEdges = make([][]int, total)
		n.outEdges = make([][]int, total)
	}
	for i := 0; i < total; i++ {
		n.inEdges[i] = n.inEdges[i][:0]
		n.outEdges[i] = n.outEdges[i][:0]
	}
	initDeg := defaultInitDegree(n.EdgeKind)
	for i := range n.Edges {
		if !n.Edges[i].Active {
			n.Edges[i].Degree = 0
			continue
		}
		if n.Edges[i].Degree <= 0 {
			n.Edges[i].Degree = initDeg
		}
		e := n.Edges[i]
		n.inEdges[e.To] = append(n.inEdges[e.To], i)
		n.outEdges[e.From] = append(n.outEdges[e.From], i)
	}
}

func evalEdge(e Edge, v float64) (float64, int64) {
	switch e.Degree {
	case 1:
		return e.A * v, 2
	case 2:
		return e.A*v + e.B*(1.5*v*v-0.5), 7
	case 3:
		v2 := v * v
		return e.A*v + e.B*(1.5*v2-0.5) + e.C*(2.5*v2*v-1.5*v), 12
	default:
		return 0, 0
	}
}

func derivEdge(e Edge, v float64) (float64, int64) {
	switch e.Degree {
	case 1:
		return e.A, 1
	case 2:
		return e.A + 3*e.B*v, 3
	case 3:
		return e.A + 3*e.B*v + e.C*(7.5*v*v-1.5), 7
	default:
		return 0, 0
	}
}

func (n *Network) forwardWithOps(x []float64, disabled int) (float64, int64, error) {
	if len(x) != n.InputCount {
		return 0, 0, fmt.Errorf("input dimension: got %d, want %d", len(x), n.InputCount)
	}
	values := n.values
	copy(values, x)
	var ops int64

	for h := 0; h < n.HiddenCount; h++ {
		node := n.InputCount + h
		if len(n.outEdges[node]) == 0 {
			values[node] = 0
			continue
		}
		sum := n.Biases[node]
		for _, idx := range n.inEdges[node] {
			if idx == disabled {
				continue
			}
			val, eops := evalEdge(n.Edges[idx], values[n.Edges[idx].From])
			sum += val
			ops += eops
		}
		values[node] = math.Tanh(sum)
		ops += 10 // tanh activation
	}

	out := n.outputNode()
	sum := n.Biases[out]
	for _, idx := range n.inEdges[out] {
		if idx == disabled {
			continue
		}
		val, eops := evalEdge(n.Edges[idx], values[n.Edges[idx].From])
		sum += val
		ops += eops
	}
	return sum, ops, nil
}

func (n *Network) Forward(x []float64, disabled int) (float64, error) {
	pred, _, err := n.forwardWithOps(x, disabled)
	return pred, err
}

func (n *Network) lossWithOps(data []Sample, disabled int) (float64, int64) {
	if len(data) == 0 {
		return math.Inf(1), 0
	}
	total := 0.0
	var ops int64
	for _, s := range data {
		p, fops, err := n.forwardWithOps(s.X, disabled)
		ops += fops
		if err != nil {
			return math.Inf(1), ops
		}
		d := p - s.Y
		total += d * d
		ops += 3 // sub, mul, add
	}
	return total / float64(len(data)), ops
}

func (n *Network) Loss(data []Sample, disabled int) float64 {
	loss, _ := n.lossWithOps(data, disabled)
	return loss
}

func (n *Network) ActiveEdges() int {
	count := 0
	for _, e := range n.Edges {
		if e.Active {
			count++
		}
	}
	return count
}

func (n *Network) ActiveHiddenUnits() int {
	count := 0
	for h := 0; h < n.HiddenCount; h++ {
		node := n.InputCount + h
		if len(n.outEdges[node]) > 0 {
			count++
		}
	}
	return count
}

// ActiveEdgesPerInput returns the number of live active edges originating from
// each input feature (counting only edges into hidden units with active output).
func (n *Network) ActiveEdgesPerInput() []int {
	counts := make([]int, n.InputCount)
	out := n.outputNode()
	for _, e := range n.Edges {
		if !e.Active || e.From >= n.InputCount {
			continue
		}
		if e.To == out || len(n.outEdges[e.To]) > 0 {
			counts[e.From]++
		}
	}
	return counts
}

// DegreeHistogram returns edge counts for degrees [0, 1, 2, 3].
func (n *Network) DegreeHistogram() [4]int {
	var hist [4]int
	for _, e := range n.Edges {
		d := e.Degree
		if !e.Active || d < 0 {
			d = 0
		}
		if d > 3 {
			d = 3
		}
		hist[d]++
	}
	return hist
}

// Snapshot captures network weights, degrees, topology flags, and biases for checkpointing.
type Snapshot struct {
	Edges  []Edge
	Biases []float64
}

func (n *Network) Snapshot() Snapshot {
	edges := make([]Edge, len(n.Edges))
	copy(edges, n.Edges)
	biases := make([]float64, len(n.Biases))
	copy(biases, n.Biases)
	return Snapshot{Edges: edges, Biases: biases}
}

func (n *Network) Restore(s Snapshot) {
	copy(n.Edges, s.Edges)
	copy(n.Biases, s.Biases)
	n.rebuildAdjacency()
}

func (n *Network) Parameters() int {
	edgeParams := 0
	for _, e := range n.Edges {
		if e.Active {
			edgeParams += e.Degree
		}
	}
	return edgeParams + n.ActiveHiddenUnits() + 1
}

// IsFinite checks that all active parameters and biases are finite.
func (n *Network) IsFinite() bool {
	for _, b := range n.Biases {
		if !IsFinite(b) {
			return false
		}
	}
	for _, e := range n.Edges {
		if !e.Active {
			continue
		}
		if !IsFinite(e.A) || !IsFinite(e.B) || !IsFinite(e.C) {
			return false
		}
	}
	return true
}
