package evolve

import "math"

type gradients struct{ a, b, c float64 }

// Train performs full-batch SGD. It intentionally keeps the implementation
// explicit so the experiment's numerical behavior is easy to audit.
func (n *Network) Train(data []Sample, steps int, learningRate float64) {
	for step := 0; step < steps; step++ {
		ga := make([]gradients, len(n.Edges))
		for _, s := range data {
			values := make([]float64, n.InputCount+n.HiddenCount+1)
			copy(values, s.X)
			pre := make([]float64, n.HiddenCount)
			for h := 0; h < n.HiddenCount; h++ {
				node := n.InputCount + h
				for i, e := range n.Edges {
					if !e.Active || e.To != node {
						continue
					}
					v := values[e.From]
					pre[h] += e.A*v + e.B*v*v + e.C
					_ = i
				}
				values[node] = math.Tanh(pre[h])
			}
			out := n.InputCount + n.HiddenCount
			pred := 0.0
			for _, e := range n.Edges {
				if e.Active && e.To == out {
					v := values[e.From]
					pred += e.A*v + e.B*v*v + e.C
				}
			}
			deltaOut := 2 * (pred - s.Y) / float64(len(data))
			for i, e := range n.Edges {
				if !e.Active {
					continue
				}
				if e.To == out {
					v := values[e.From]
					ga[i].a += deltaOut * v
					ga[i].b += deltaOut * v * v
					ga[i].c += deltaOut
				}
			}
			for h := 0; h < n.HiddenCount; h++ {
				node := n.InputCount + h
				delta := deltaOut
				for _, e := range n.Edges {
					if e.Active && e.To == out && e.From == node {
						v := values[node]
						delta *= (e.A + 2*e.B*v) * (1 - values[node]*values[node])
					}
				}
				for i, e := range n.Edges {
					if !e.Active || e.To != node {
						continue
					}
					v := values[e.From]
					ga[i].a += delta * v
					ga[i].b += delta * v * v
					ga[i].c += delta
				}
			}
		}
		for i := range n.Edges {
			if !n.Edges[i].Active {
				continue
			}
			n.Edges[i].A -= learningRate * ga[i].a
			n.Edges[i].B -= learningRate * ga[i].b
			n.Edges[i].C -= learningRate * ga[i].c
		}
	}
}
