package evolve

import "math"

type Event struct {
	Kind   string  `json:"kind"`
	Edge   int     `json:"edge"`
	Unit   int     `json:"unit,omitempty"`
	Before float64 `json:"before,omitempty"`
	After  float64 `json:"after,omitempty"`
	Reason string  `json:"reason"`
}

type EvolveConfig struct {
	// RelTolerance is the maximum cumulative relative increase in validation
	// loss allowed during a single pruning pass (e.g. 0.01 = +1%).
	RelTolerance float64
	// PlateauThreshold is the minimum relative improvement over prevValLoss
	// required to avoid triggering regrowth (e.g. 0.01 = 1% improvement).
	PlateauThreshold float64
	// MaxPrunePerGen limits how many edges can be pruned in one generation (0 = no cap).
	MaxPrunePerGen int
	AllowPrune     bool
	AllowRegrow    bool
}

func DefaultEvolveConfig() EvolveConfig {
	return EvolveConfig{
		RelTolerance:     0.01,
		PlateauThreshold: 0.01,
		MaxPrunePerGen:   0,
		AllowPrune:       true,
		AllowRegrow:      true,
	}
}

// Evolve performs one auditable structural pass using validation ablation and
// cross-generation plateau detection. It never consults test data.
func (n *Network) Evolve(validation []Sample, prevValLoss float64, cfg EvolveConfig) []Event {
	events := make([]Event, 0)
	baseline, ops := n.lossWithOps(validation, -1)
	n.Compute.EvolveOps += ops
	if !IsFinite(baseline) {
		return events
	}

	current := baseline
	maxAllowed := baseline * (1.0 + cfg.RelTolerance)
	pruned := 0

	if cfg.AllowPrune {
		for {
			if cfg.MaxPrunePerGen > 0 && pruned >= cfg.MaxPrunePerGen {
				break
			}
			if n.ActiveEdges() <= 1 {
				break
			}

			bestIdx := -1
			bestAblated := math.Inf(1)

			for i, e := range n.Edges {
				if !e.Active {
					continue
				}
				// Never prune the last active outgoing edge of the entire network.
				if e.To == n.outputNode() && len(n.inEdges[n.outputNode()]) <= 1 {
					continue
				}
				ablated, eops := n.lossWithOps(validation, i)
				n.Compute.EvolveOps += eops
				if ablated < bestAblated {
					bestAblated = ablated
					bestIdx = i
				}
			}

			if bestIdx < 0 || bestAblated > maxAllowed {
				break
			}

			n.Edges[bestIdx].Active = false
			n.rebuildAdjacency()
			events = append(events, Event{
				Kind:   "prune",
				Edge:   bestIdx,
				Before: current,
				After:  bestAblated,
				Reason: "lowest ablation loss within cumulative relative tolerance",
			})
			current = bestAblated
			pruned++

			// If we removed the last outgoing edge of a hidden unit, clean up its
			// orphaned incoming edges so no disconnected branches remain active.
			prunedEdge := n.Edges[bestIdx]
			if prunedEdge.To == n.outputNode() {
				hiddenNode := prunedEdge.From
				if len(n.outEdges[hiddenNode]) == 0 {
					orphans := false
					for j := range n.Edges {
						if n.Edges[j].Active && n.Edges[j].To == hiddenNode {
							n.Edges[j].Active = false
							events = append(events, Event{
								Kind:   "prune",
								Edge:   j,
								Unit:   hiddenNode - n.InputCount,
								Before: current,
								After:  current,
								Reason: "orphaned incoming edge after output edge pruning",
							})
							orphans = true
						}
					}
					if orphans {
						n.rebuildAdjacency()
					}
				}
			}
		}
	}

	// Cross-generation plateau detection: only regrow if no excess capacity was
	// just pruned and validation loss failed to improve enough over prevValLoss.
	if cfg.AllowRegrow && pruned == 0 && IsFinite(prevValLoss) && prevValLoss > 0 {
		if baseline >= prevValLoss*(1.0-cfg.PlateauThreshold) {
			if ev, ok := n.regrowFunctionPreserving(validation, current); ok {
				events = append(events, ev)
			}
		}
	}

	return events
}

// regrowFunctionPreserving restores either a full inactive hidden unit (random
// incoming weights + zero outgoing weights) or an inactive input->hidden edge
// (zero weights) so the network function is unchanged until gradient descent
// shapes the new capacity.
func (n *Network) regrowFunctionPreserving(validation []Sample, current float64) (Event, bool) {
	out := n.outputNode()
	inScale := 1.0 / math.Sqrt(float64(n.InputCount))
	quad := n.EdgeKind == EdgeQuadratic

	// Priority 1: regrow a full inactive hidden unit.
	for h := 0; h < n.HiddenCount; h++ {
		node := n.InputCount + h
		if len(n.outEdges[node]) > 0 {
			continue
		}
		outIdx := -1
		for i := range n.Edges {
			if n.Edges[i].From == node && n.Edges[i].To == out {
				outIdx = i
				break
			}
		}
		if outIdx < 0 {
			continue
		}

		// Reset bias and incoming edges to fresh small random weights.
		n.Biases[node] = 0
		n.adam.resetBias(node)
		for i := range n.Edges {
			if n.Edges[i].To == node {
				n.Edges[i].A = (n.rng.Float64()*2 - 1) * 0.5 * inScale
				if quad {
					n.Edges[i].B = (n.rng.Float64()*2 - 1) * 0.1 * inScale
				} else {
					n.Edges[i].B = 0
				}
				n.Edges[i].Active = true
				n.adam.resetEdge(i)
			}
		}
		// Zero-initialize the outgoing edge so regrowth is function-preserving.
		n.Edges[outIdx].A = 0
		n.Edges[outIdx].B = 0
		n.Edges[outIdx].Active = true
		n.adam.resetEdge(outIdx)
		n.rebuildAdjacency()

		after, ops := n.lossWithOps(validation, -1)
		n.Compute.EvolveOps += ops
		return Event{
			Kind:   "regrow_unit",
			Edge:   outIdx,
			Unit:   h,
			Before: current,
			After:  after,
			Reason: "cross-generation validation plateau; function-preserving full-unit regrowth",
		}, true
	}

	// Priority 2: all hidden units are active; regrow an inactive input->hidden edge.
	for i := range n.Edges {
		e := n.Edges[i]
		if e.Active || e.To == out {
			continue
		}
		if len(n.outEdges[e.To]) == 0 {
			continue
		}
		n.Edges[i].A = 0
		n.Edges[i].B = 0
		n.Edges[i].Active = true
		n.adam.resetEdge(i)
		n.rebuildAdjacency()

		after, ops := n.lossWithOps(validation, -1)
		n.Compute.EvolveOps += ops
		return Event{
			Kind:   "regrow_edge",
			Edge:   i,
			Unit:   e.To - n.InputCount,
			Before: current,
			After:  after,
			Reason: "cross-generation validation plateau; function-preserving edge regrowth",
		}, true
	}

	return Event{}, false
}

func IsFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
