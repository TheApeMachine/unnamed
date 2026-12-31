package evolve

import (
	"fmt"
	"math"
)

type Sample struct {
	X []float64
	Y float64
}

type Edge struct {
	From, To int
	A, B, C  float64
	Active   bool
}

type Network struct {
	InputCount  int
	HiddenCount int
	Edges       []Edge
}

func NewNetwork(inputCount, hiddenCount int, seed int64) *Network {
	rng := newRNG(seed)
	n := &Network{InputCount: inputCount, HiddenCount: hiddenCount}
	// Dense input -> hidden -> output starting topology.
	for h := 0; h < hiddenCount; h++ {
		for in := 0; in < inputCount; in++ {
			n.Edges = append(n.Edges, Edge{
				From: in, To: inputCount + h,
				A: (rng.Float64()*2 - 1) * 0.15,
				B: (rng.Float64()*2 - 1) * 0.03,
				C: 0, Active: true,
			})
		}
		n.Edges = append(n.Edges, Edge{
			From: inputCount + h, To: inputCount + hiddenCount,
			A: (rng.Float64()*2 - 1) * 0.15,
			B: (rng.Float64()*2 - 1) * 0.03,
			C: 0, Active: true,
		})
	}
	return n
}

func (n *Network) Forward(x []float64, disabled int) (float64, error) {
	if len(x) != n.InputCount {
		return 0, fmt.Errorf("input dimension: got %d, want %d", len(x), n.InputCount)
	}
	values := make([]float64, n.InputCount+n.HiddenCount+1)
	copy(values, x)
	for h := 0; h < n.HiddenCount; h++ {
		node := n.InputCount + h
		sum := 0.0
		for i, e := range n.Edges {
			if i == disabled || !e.Active || e.To != node {
				continue
			}
			v := values[e.From]
			sum += e.A*v + e.B*v*v + e.C
		}
		values[node] = math.Tanh(sum)
	}
	out := n.InputCount + n.HiddenCount
	sum := 0.0
	for i, e := range n.Edges {
		if i == disabled || !e.Active || e.To != out {
			continue
		}
		v := values[e.From]
		sum += e.A*v + e.B*v*v + e.C
	}
	return sum, nil
}

func (n *Network) Loss(data []Sample, disabled int) float64 {
	if len(data) == 0 {
		return math.Inf(1)
	}
	total := 0.0
	for _, s := range data {
		p, err := n.Forward(s.X, disabled)
		if err != nil {
			return math.Inf(1)
		}
		d := p - s.Y
		total += d * d
	}
	return total / float64(len(data))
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

func (n *Network) Parameters() int { return n.ActiveEdges() * 3 }
