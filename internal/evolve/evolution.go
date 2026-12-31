package evolve

import (
	"math"
	"sort"
)

type Event struct {
	Kind   string  `json:"kind"`
	Edge   int     `json:"edge"`
	Unit   int     `json:"unit,omitempty"`
	Degree int     `json:"degree,omitempty"`
	Before float64 `json:"before,omitempty"`
	After  float64 `json:"after,omitempty"`
	Reason string  `json:"reason"`
}

type EvolveConfig struct {
	// RelTolerance is the maximum cumulative relative increase in validation
	// loss allowed during a single pruning/demotion pass (e.g. 0.01 = +1%).
	RelTolerance float64
	// PlateauThreshold is the minimum relative improvement over bestValSoFar
	// required to avoid triggering regrowth/promotion (e.g. 0.01 = 1%).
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

type scoredEdge struct {
	idx   int
	score float64
}

// Evolve performs one auditable structural pass using O(1) single-pass Taylor
// saliency ranking + binary-searched group verification, optional adaptive
// polynomial degree demotion/promotion, constant-unit folding, and
// cross-generation plateau regrowth. It never consults test data.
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
		// Single O(1) validation pass computes 2nd-order Gauss-Newton ΔL for every
		// active edge and every demotable top Legendre term simultaneously.
		edgeDelta, demoteDelta, gops, err := n.computeGaussNewtonSaliency(validation)
		n.Compute.EvolveOps += gops
		if err != nil {
			return events
		}

		maxPrune := cfg.MaxPrunePerGen
		if maxPrune <= 0 && cfg.MaxPruneFraction > 0 {
			maxPrune = int(math.Floor(float64(n.ActiveEdges()) * cfg.MaxPruneFraction))
			if maxPrune < 1 {
				maxPrune = 1
			}
		}

		// Rank active edges ascending by signed Gauss-Newton predicted ΔL.
		candidates := make([]scoredEdge, 0, n.ActiveEdges())
		for i, e := range n.Edges {
			if !e.Active {
				continue
			}
			if e.To == out && len(n.inEdges[out]) <= 1 {
				continue
			}
			candidates = append(candidates, scoredEdge{idx: i, score: edgeDelta[i]})
		}

		sort.Slice(candidates, func(i, j int) bool {
			if candidates[i].score != candidates[j].score {
				return candidates[i].score < candidates[j].score
			}
			return candidates[i].idx < candidates[j].idx
		})

		if maxPrune > 0 && len(candidates) > maxPrune {
			candidates = candidates[:maxPrune]
		}

		// Group-verify prefix of candidates in O(log K) validation forward passes (typically 1-2).
		if len(candidates) > 0 {
			baseSnap := n.Snapshot()
			bestK, bestLoss := n.findMaxSafePrunePrefix(validation, baseSnap, candidates, maxAllowed)
			if bestK > 0 {
				n.Restore(baseSnap)
				pruneEvents := n.applyPrunePrefix(candidates[:bestK], current, bestLoss)
				events = append(events, pruneEvents...)
				current = bestLoss
				pruned = bestK
			}
		}

		// Adaptive degree demotion (3->2, 2->1) using the exact same Gauss-Newton pass.
		if n.EdgeKind == EdgeAdaptive {
			demoteCandidates := make([]scoredEdge, 0)
			for i, e := range n.Edges {
				if !e.Active || e.Degree < 2 {
					continue
				}
				demoteCandidates = append(demoteCandidates, scoredEdge{idx: i, score: demoteDelta[i]})
			}
			sort.Slice(demoteCandidates, func(i, j int) bool {
				if demoteCandidates[i].score != demoteCandidates[j].score {
					return demoteCandidates[i].score < demoteCandidates[j].score
				}
				return demoteCandidates[i].idx < demoteCandidates[j].idx
			})
			maxDemote := len(demoteCandidates)
			if cfg.MaxPruneFraction > 0 {
				capD := int(math.Floor(float64(n.ActiveEdges()) * cfg.MaxPruneFraction))
				if capD < 1 {
					capD = 1
				}
				if capD < maxDemote {
					maxDemote = capD
				}
			}
			demoteCandidates = demoteCandidates[:maxDemote]

			if len(demoteCandidates) > 0 {
				baseSnap := n.Snapshot()
				bestK, bestLoss := n.findMaxSafeDemotePrefix(validation, baseSnap, demoteCandidates, maxAllowed)
				if bestK > 0 {
					n.Restore(baseSnap)
					for _, c := range demoteCandidates[:bestK] {
						e := &n.Edges[c.idx]
						if !e.Active || e.Degree < 2 {
							continue
						}
						if e.Degree == 3 {
							e.C = 0
						} else {
							e.B = 0
						}
						e.Degree--
						events = append(events, Event{
							Kind:   "demote_degree",
							Edge:   c.idx,
							Degree: e.Degree,
							Before: current,
							After:  bestLoss,
							Reason: "taylor-ranked degree demotion within cumulative tolerance",
						})
					}
					current = bestLoss
				}
			}
		}
	}

	// Cross-generation plateau detection: allow full-unit regrowth when
	// validation plateaus relative to bestValSoFar and is not actively
	// diverging from training loss (trajectory overfitting guard). Single-edge
	// regrowth or degree promotion requires pruned == 0 to avoid churn.
	overfitting := cfg.TrainLoss > 0 && cfg.PrevTrainLoss > 0 && cfg.PrevValLoss > 0 &&
		baseline > cfg.PrevValLoss*1.02 && cfg.TrainLoss < cfg.PrevTrainLoss*0.98
	if cfg.AllowRegrow && !overfitting && IsFinite(bestValSoFar) && bestValSoFar > 0 {
		if baseline >= bestValSoFar*(1.0-cfg.PlateauThreshold) {
			allowEdgeOrPromote := pruned == 0
			if ev, ok := n.regrowFunctionPreserving(validation, current, allowEdgeOrPromote); ok {
				events = append(events, ev)
			}
		}
	}

	return events
}

func (n *Network) findMaxSafePrunePrefix(validation []Sample, baseSnap Snapshot, candidates []scoredEdge, maxAllowed float64) (int, float64) {
	// Fast path: try full batch first (O(1) single pass when all candidates are safe).
	k := len(candidates)
	n.applyPrunePrefix(candidates[:k], 0, 0)
	loss, ops := n.lossWithOps(validation, -1)
	n.Compute.EvolveOps += ops
	if IsFinite(loss) && loss <= maxAllowed {
		n.Restore(baseSnap)
		return k, loss
	}

	// Binary search largest safe prefix in [0, k-1].
	lo, hi := 0, k-1
	bestK := 0
	bestLoss := maxAllowed
	for lo < hi {
		mid := (lo + hi + 1) / 2
		n.Restore(baseSnap)
		n.applyPrunePrefix(candidates[:mid], 0, 0)
		l, vops := n.lossWithOps(validation, -1)
		n.Compute.EvolveOps += vops
		if IsFinite(l) && l <= maxAllowed {
			lo = mid
			bestK = mid
			bestLoss = l
		} else {
			hi = mid - 1
		}
	}
	n.Restore(baseSnap)
	return bestK, bestLoss
}

func (n *Network) findMaxSafeDemotePrefix(validation []Sample, baseSnap Snapshot, candidates []scoredEdge, maxAllowed float64) (int, float64) {
	applyDemote := func(m int) {
		for _, c := range candidates[:m] {
			e := &n.Edges[c.idx]
			if !e.Active || e.Degree < 2 {
				continue
			}
			if e.Degree == 3 {
				e.C = 0
			} else {
				e.B = 0
			}
			e.Degree--
		}
	}

	k := len(candidates)
	applyDemote(k)
	loss, ops := n.lossWithOps(validation, -1)
	n.Compute.EvolveOps += ops
	if IsFinite(loss) && loss <= maxAllowed {
		n.Restore(baseSnap)
		return k, loss
	}

	lo, hi := 0, k-1
	bestK := 0
	bestLoss := maxAllowed
	for lo < hi {
		mid := (lo + hi + 1) / 2
		n.Restore(baseSnap)
		applyDemote(mid)
		l, vops := n.lossWithOps(validation, -1)
		n.Compute.EvolveOps += vops
		if IsFinite(l) && l <= maxAllowed {
			lo = mid
			bestK = mid
			bestLoss = l
		} else {
			hi = mid - 1
		}
	}
	n.Restore(baseSnap)
	return bestK, bestLoss
}

func (n *Network) applyPrunePrefix(candidates []scoredEdge, before, after float64) []Event {
	events := make([]Event, 0, len(candidates))
	out := n.outputNode()
	for _, c := range candidates {
		e := n.Edges[c.idx]
		if !e.Active {
			continue
		}
		if n.ActiveEdges() <= 1 {
			break
		}
		if e.To == out && len(n.inEdges[out]) <= 1 {
			continue
		}

		n.Edges[c.idx].Active = false
		n.Edges[c.idx].Degree = 0
		n.rebuildAdjacency()
		events = append(events, Event{
			Kind:   "prune",
			Edge:   c.idx,
			Before: before,
			After:  after,
			Reason: "taylor-ranked group pruning within cumulative relative tolerance",
		})

		if e.To == out {
			hiddenNode := e.From
			if len(n.outEdges[hiddenNode]) == 0 {
				orphans := false
				for j := range n.Edges {
					if n.Edges[j].Active && n.Edges[j].To == hiddenNode {
						n.Edges[j].Active = false
						n.Edges[j].Degree = 0
						events = append(events, Event{
							Kind:   "prune",
							Edge:   j,
							Unit:   hiddenNode - n.InputCount,
							Before: after,
							After:  after,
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
			hiddenNode := e.To
			if len(n.inEdges[hiddenNode]) == 0 && len(n.outEdges[hiddenNode]) > 0 {
				if ev, ok := n.foldConstantHiddenUnit(hiddenNode, after); ok {
					events = append(events, ev)
				}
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
	if len(n.inEdges[out]) <= len(n.outEdges[hiddenNode]) {
		return Event{}, false
	}

	c := math.Tanh(n.Biases[hiddenNode])
	outIdx := -1
	for _, idx := range n.outEdges[hiddenNode] {
		e := n.Edges[idx]
		if e.To == out {
			val, _ := evalEdge(e, c)
			n.Biases[out] += val
			n.Edges[idx].Active = false
			n.Edges[idx].Degree = 0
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
// incoming weights + zero outgoing weights), or—when all units are active and
// allowEdgeOrPromote is true—either regrows the highest-gradient inactive
// input->hidden edge or promotes an active edge's Legendre degree (1->2, 2->3)
// with zero-initialized new coefficient so the network function is preserved.
func (n *Network) regrowFunctionPreserving(validation []Sample, current float64, allowEdgeOrPromote bool) (Event, bool) {
	out := n.outputNode()
	inScale := 1.0 / math.Sqrt(float64(n.InputCount))
	initDeg := defaultInitDegree(n.EdgeKind)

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
				if initDeg >= 2 {
					n.Edges[i].B = (n.rng.Float64()*2 - 1) * 0.1 * inScale
				} else {
					n.Edges[i].B = 0
				}
				n.Edges[i].C = 0
				n.Edges[i].Degree = initDeg
				n.Edges[i].Active = true
				n.adam.resetEdge(i)
			}
		}
		n.Edges[outIdx].A = 0
		n.Edges[outIdx].B = 0
		n.Edges[outIdx].C = 0
		n.Edges[outIdx].Degree = initDeg
		n.Edges[outIdx].Active = true
		n.adam.resetEdge(outIdx)
		n.rebuildAdjacency()

		after, ops := n.lossWithOps(validation, -1)
		n.Compute.EvolveOps += ops
		return Event{
			Kind:   "regrow_unit",
			Edge:   outIdx,
			Unit:   h,
			Degree: initDeg,
			Before: current,
			After:  after,
			Reason: "cross-generation validation plateau; function-preserving full-unit regrowth",
		}, true
	}

	if !allowEdgeOrPromote {
		return Event{}, false
	}

	// Priority 2: single-pass expansion gradients score both inactive edges (RigL)
	// and active edges eligible for degree promotion (1->2, 2->3).
	inactiveMag, promoteMag, gops, err := n.computeExpansionGradients(validation)
	n.Compute.EvolveOps += gops
	if err != nil {
		return Event{}, false
	}

	bestRegrowIdx := -1
	bestRegrowMag := -1.0
	for i, e := range n.Edges {
		if e.Active || e.To == out || len(n.outEdges[e.To]) == 0 {
			continue
		}
		if inactiveMag[i] > bestRegrowMag {
			bestRegrowMag = inactiveMag[i]
			bestRegrowIdx = i
		}
	}

	bestPromIdx := -1
	bestPromMag := -1.0
	if n.EdgeKind == EdgeAdaptive {
		for i, e := range n.Edges {
			if !e.Active || e.Degree >= n.MaxDegree {
				continue
			}
			if e.To != out && len(n.outEdges[e.To]) == 0 {
				continue
			}
			if promoteMag[i] > bestPromMag {
				bestPromMag = promoteMag[i]
				bestPromIdx = i
			}
		}
	}

	if bestPromIdx >= 0 && bestPromMag > bestRegrowMag {
		e := &n.Edges[bestPromIdx]
		e.Degree++
		if e.Degree == 2 {
			e.B = 0
			n.adam.edgeB[bestPromIdx] = adamParam{}
		} else if e.Degree == 3 {
			e.C = 0
			n.adam.edgeC[bestPromIdx] = adamParam{}
		}
		after, ops := n.lossWithOps(validation, -1)
		n.Compute.EvolveOps += ops
		return Event{
			Kind:   "promote_degree",
			Edge:   bestPromIdx,
			Degree: e.Degree,
			Before: current,
			After:  after,
			Reason: "cross-generation validation plateau; gradient-guided function-preserving degree promotion",
		}, true
	}

	if bestRegrowIdx < 0 {
		return Event{}, false
	}

	n.Edges[bestRegrowIdx].A = 0
	n.Edges[bestRegrowIdx].B = 0
	n.Edges[bestRegrowIdx].C = 0
	n.Edges[bestRegrowIdx].Degree = initDeg
	n.Edges[bestRegrowIdx].Active = true
	n.adam.resetEdge(bestRegrowIdx)
	n.rebuildAdjacency()

	after, ops := n.lossWithOps(validation, -1)
	n.Compute.EvolveOps += ops
	return Event{
		Kind:   "regrow_edge",
		Edge:   bestRegrowIdx,
		Unit:   n.Edges[bestRegrowIdx].To - n.InputCount,
		Degree: initDeg,
		Before: current,
		After:  after,
		Reason: "cross-generation validation plateau; gradient-guided function-preserving edge regrowth",
	}, true
}

func IsFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
