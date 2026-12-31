package evolve

import "math"

type Event struct {
	Kind   string  `json:"kind"`
	Edge   int     `json:"edge"`
	Before float64 `json:"before,omitempty"`
	After  float64 `json:"after,omitempty"`
	Reason string  `json:"reason"`
}

// Evolve performs one conservative structural pass using validation ablation.
// It returns auditable events; it never consults test data.
func (n *Network) Evolve(validation []Sample, baseline float64, tolerance float64) []Event {
	events := make([]Event, 0)
	current := n.Loss(validation, -1)
	for i := range n.Edges {
		if !n.Edges[i].Active {
			continue
		}
		ablated := n.Loss(validation, i)
		// If disabling an edge does not materially increase loss, its measured
		// marginal contribution is too small to justify retaining it.
		if ablated <= current+tolerance && n.ActiveEdges() > 1 {
			n.Edges[i].Active = false
			events = append(events, Event{Kind: "prune", Edge: i, Before: current, After: ablated, Reason: "ablation did not exceed validation-loss tolerance"})
			current = n.Loss(validation, -1)
		}
	}
	// Regrow one inactive edge only when validation is materially worse than
	// the supplied pre-evolution baseline. The caller then recovery-trains.
	if current > baseline*1.02 {
		for i := range n.Edges {
			if n.Edges[i].Active {
				continue
			}
			n.Edges[i].Active = true
			events = append(events, Event{Kind: "regrow", Edge: i, Before: current, After: n.Loss(validation, -1), Reason: "validation loss exceeded plateau threshold"})
			break
		}
	}
	return events
}

func IsFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
