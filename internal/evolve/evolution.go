package evolve

import (
	"math"
	"sort"
)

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
	// PlateauThreshold is the minimum relative improvement over bestValSoFar
	// required to avoid triggering regrowth (e.g. 0.01 = 1% improvement).
	PlateauThreshold float64
	// MaxPrunePerGen caps edges pruned per generation (0 = use MaxPruneFraction).
	MaxPrunePerGen int
	// MaxPruneFraction caps edges pruned per generation as a fraction of active
	// edges when MaxPrunePerGen == 0 (e.g. 0.25 = at most 25% per generation).
	MaxPruneFraction float64
	// Optional trajectory losses for overfitting guard: regrowth is suppressed
	// only when validation is actively rising while training loss is falling.
	TrainLoss     float64
	PrevTrainLoss float64
	PrevValLoss   float64
	AllowPrune    bool
	AllowRegrow   bool
}

func DefaultEvolveConfig() EvolveConfig {
	return EvolveConfig{
		RelTolerance:     0.01,
		PlateauThreshold: 0.01,
		MaxPrunePerGen:   0,
		MaxPruneFraction: 0.25,
		AllowPrune:       true,
		AllowRegrow:      true,
	}
}

type ablationCandidate struct {
	idx     int
	ablated float64
}

// Evolve performs one auditable structural pass using O(E) rank-once-then-verify
// validation ablation, constant-unit folding, and cross-generation plateau
// regrowth. It never consults test data.
func (n *Network) Evolve(validation []Sample, bestValSoFar float64, cfg EvolveConfig) []Event {
	events := make([]Event, 0)
	baseline, ops := n.lossWithOps(validation, -1)
	n.Compute.EvolveOps += ops
	if !IsFinite(baseline) {
		return events
	}

	current := baseline
	maxAllowed := baseline * (1.0 + cfg.RelTolerance)
	pruned := 0
	out := n.outputNode()

	if cfg.AllowPrune && n.ActiveEdges() > 1 {
		maxPrune := cfg.MaxPrunePerGen
		if maxPrune <= 0 && cfg.MaxPruneFraction > 0 {
			maxPrune = int(math.Floor(float64(n.ActiveEdges()) * cfg.MaxPruneFraction))
			if maxPrune < 1 {
				maxPrune = 1
			}
		}

		// Rank once: O(E) validation ablation passes.
		candidates := make([]ablationCandidate, 0, n.ActiveEdges())
		for i, e := range n.Edges {
			if !e.Active {
				continue
			}
			if e.To == out && len(n.inEdges[out]) <= 1 {
				continue
			}
			ablated, eops := n.lossWithOps(validation, i)
			n.Compute.EvolveOps += eops
			if ablated <= maxAllowed {
				candidates = append(candidates, ablationCandidate{idx: i, ablated: ablated})
			}
		}

		sort.Slice(candidates, func(i, j int) bool {
			if candidates[i].ablated != candidates[j].ablated {
				return candidates[i].ablated < candidates[j].ablated
			}
			return candidates[i].idx < candidates[j].idx
		})

		// Verify and prune in ranked order, bounded by cumulative maxAllowed and maxPrune.
		for _, c := range candidates {
			if maxPrune > 0 && pruned >= maxPrune {
				break
			}
			if n.ActiveEdges() <= 1 {
				break
			}
			e := n.Edges[c.idx]
			if !e.Active {
				continue
			}
			if e.To == out && len(n.inEdges[out]) <= 1 {
				continue
			}

			// First prune already has exact ablated loss; subsequent prunes verify
			// cumulative loss in one validation pass.
			n.Edges[c.idx].Active = false
			n.rebuildAdjacency()
			var after float64
			if pruned == 0 {
				after = c.ablated
			} else {
				var vops int64
				after, vops = n.lossWithOps(validation, -1)
				n.Compute.EvolveOps += vops
			}
			if after > maxAllowed {
				// Restore: cumulative interaction exceeded tolerance.
				n.Edges[c.idx].Active = true
				n.rebuildAdjacency()
				continue
			}

			events = append(events, Event{
				Kind:   "prune",
				Edge:   c.idx,
				Before: current,
				After:  after,
				Reason: "ranked ablation within cumulative relative tolerance",
			})
			current = after
			pruned++

			// Clean up forward orphans (hidden unit lost its last outgoing edge).
			if e.To == out {
				hiddenNode := e.From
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
			} else {
				// Fold reverse orphans (hidden unit lost all incoming edges and now
				// computes only a constant tanh(bias)) directly into output bias.
				hiddenNode := e.To
				if len(n.inEdges[hiddenNode]) == 0 && len(n.outEdges[hiddenNode]) > 0 {
					if ev, ok := n.foldConstantHiddenUnit(hiddenNode, current); ok {
						events = append(events, ev)
					}
				}
			}
		}
	}

	// Cross-generation plateau detection: allow full-unit regrowth when
	// validation plateaus relative to bestValSoFar and is not actively
	// diverging from training loss (trajectory overfitting guard). Single-edge
	// regrowth still requires pruned == 0 to avoid immediate prune/regrow churn.
	overfitting := cfg.TrainLoss > 0 && cfg.PrevTrainLoss > 0 && cfg.PrevValLoss > 0 &&
		baseline > cfg.PrevValLoss*1.02 && cfg.TrainLoss < cfg.PrevTrainLoss*0.98
	if cfg.AllowRegrow && !overfitting && IsFinite(bestValSoFar) && bestValSoFar > 0 {
		if baseline >= bestValSoFar*(1.0-cfg.PlateauThreshold) {
			allowEdgeRegrow := pruned == 0
			if ev, ok := n.regrowFunctionPreserving(validation, current, allowEdgeRegrow); ok {
				events = append(events, ev)
			}
		}
	}

	return events
}

// foldConstantHiddenUnit absorbs a zero-input hidden unit's constant activation
// tanh(bias) into the output node's bias and deactivates its outgoing edge(s),
// preserving the network function exactly while freeing the unit.
func (n *Network) foldConstantHiddenUnit(hiddenNode int, current float64) (Event, bool) {
	out := n.outputNode()
	// Ensure we don't fold away the very last active outgoing edge in the network.
	if len(n.inEdges[out]) <= len(n.outEdges[hiddenNode]) {
		return Event{}, false
	}

	c := math.Tanh(n.Biases[hiddenNode])
	quad := n.EdgeKind == EdgeQuadratic
	outIdx := -1
	for _, idx := range n.outEdges[hiddenNode] {
		e := n.Edges[idx]
		if e.To == out {
			if quad {
				n.Biases[out] += e.A*c + e.B*(1.5*c*c-0.5)
			} else {
				n.Biases[out] += e.A * c
			}
			n.Edges[idx].Active = false
			outIdx = idx
		}
	}
	if outIdx < 0 {
		return Event{}, false
	}
	n.Biases[hiddenNode] = 0
	n.adam.resetBias(hiddenNode)
	n.rebuildAdjacency()

	return Event{
		Kind:   "fold_constant_unit",
		Edge:   outIdx,
		Unit:   hiddenNode - n.InputCount,
		Before: current,
		After:  current,
		Reason: "folded zero-input hidden unit constant into output bias",
	}, true
}

// regrowFunctionPreserving restores either a full inactive hidden unit (random
// incoming weights + zero outgoing weights) or the highest-gradient-magnitude
// inactive input->hidden edge (zero weights) so the network function is
// unchanged until gradient descent shapes the new capacity.
func (n *Network) regrowFunctionPreserving(validation []Sample, current float64, allowEdgeRegrow bool) (Event, bool) {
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

	// Priority 2: all hidden units are active; RigL-style gradient-magnitude regrowth
	// selects the inactive input->hidden edge with largest hypot(dL/dA, dL/dB).
	if !allowEdgeRegrow {
		return Event{}, false
	}
	mags, gops, err := n.computeInactiveInputGradMagnitudes(validation)
	n.Compute.EvolveOps += gops
	if err != nil {
		return Event{}, false
	}

	bestIdx := -1
	bestMag := -1.0
	for i, e := range n.Edges {
		if e.Active || e.To == out || len(n.outEdges[e.To]) == 0 {
			continue
		}
		if mags[i] > bestMag {
			bestMag = mags[i]
			bestIdx = i
		}
	}
	if bestIdx < 0 {
		return Event{}, false
	}

	n.Edges[bestIdx].A = 0
	n.Edges[bestIdx].B = 0
	n.Edges[bestIdx].Active = true
	n.adam.resetEdge(bestIdx)
	n.rebuildAdjacency()

	after, ops := n.lossWithOps(validation, -1)
	n.Compute.EvolveOps += ops
	return Event{
		Kind:   "regrow_edge",
		Edge:   bestIdx,
		Unit:   n.Edges[bestIdx].To - n.InputCount,
		Before: current,
		After:  after,
		Reason: "cross-generation validation plateau; gradient-guided function-preserving edge regrowth",
	}, true
}

func IsFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
