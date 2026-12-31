package substrate

import (
	"fmt"
	"math"
	"sort"
)

type Event struct {
	Kind   string  `json:"kind"`
	Layer  int     `json:"layer"`
	Edge   int     `json:"edge"`
	Degree uint8   `json:"degree,omitempty"`
	Before float64 `json:"before,omitempty"`
	After  float64 `json:"after,omitempty"`
	Reason string  `json:"reason"`
}

type EvolveConfig struct {
	RelTolerance     float64
	PlateauThreshold float64
	MaxPruneFraction float64
	TrainLoss        float64
	PrevTrainLoss    float64
	PrevValLoss      float64
	AllowPrune       bool
	AllowRegrow      bool
	// Reallocate, when true, reinvests freed parameter capacity from pruning/demotion
	// into top-gradient degree promotions (1->2, 2->3) and edge regrowth in the same
	// evolution pass (function-preserving RigL-style capacity reallocation).
	Reallocate bool
}

func DefaultEvolveConfig() EvolveConfig {
	return EvolveConfig{
		RelTolerance:     0.01,
		PlateauThreshold: 0.01,
		MaxPruneFraction: 0.20,
		AllowPrune:       true,
		AllowRegrow:      true,
	}
}

type globalEdgeScore struct {
	layer int
	idx   int
	score float64
}

// computeDeepGaussNewtonSaliency computes the O(1)-pass 2nd-order Gauss-Newton
// predicted validation loss change ΔL for every active edge (removal) and every
// degree>=2 edge (top-term demotion) across all layers simultaneously.
func (m *MLP) computeDeepGaussNewtonSaliency(data []Sample) (edgeDelta, demoteDelta [][]float64, ops int64, err error) {
	if len(data) == 0 {
		return nil, nil, 0, fmt.Errorf("empty validation dataset")
	}
	numL := len(m.Layers)
	edgeDelta = make([][]float64, numL)
	demoteDelta = make([][]float64, numL)
	for li, l := range m.Layers {
		edgeDelta[li] = make([]float64, len(l.Degree))
		demoteDelta[li] = make([]float64, len(l.Degree))
	}

	invN := 1.0 / float64(len(data))
	for _, s := range data {
		logits, fops, ferr := m.Forward(s.X)
		ops += fops
		if ferr != nil {
			return nil, nil, ops, ferr
		}
		_, lops := m.sampleLossAndGrad(logits, s)
		ops += lops

		dCur := m.dLogits
		hCur := m.hLogits
		for li := numL - 1; li >= 0; li-- {
			l := m.Layers[li]
			for o := 0; o < l.OutDim; o++ {
				if l.ApplyTanh {
					y := l.outBuf[o]
					tp := 1.0 - y*y
					l.dPreBuf[o] = dCur[o] * tp
					l.hPreBuf[o] = hCur[o] * tp * tp
					ops += 5
				} else {
					l.dPreBuf[o] = dCur[o]
					l.hPreBuf[o] = hCur[o]
				}
			}

			needPrev := li > 0
			if needPrev {
				clear(l.deltaIn)
				clear(l.hIn)
			}

			for o := 0; o < l.OutDim; o++ {
				dp := l.dPreBuf[o]
				hp := l.hPreBuf[o]
				base := o * l.InDim
				for _, i := range l.activeCols[o] {
					idx := base + i
					v := l.inBuf[i]
					deg := l.Degree[idx]
					var val, deriv, topTerm float64
					switch deg {
					case 1:
						val = l.A[idx] * v
						deriv = l.A[idx]
					case 2:
						p2 := 1.5*v*v - 0.5
						topTerm = l.B[idx] * p2
						val = l.A[idx]*v + topTerm
						deriv = l.A[idx] + 3*l.B[idx]*v
					case 3:
						v2 := v * v
						topTerm = l.C[idx] * (2.5*v2*v - 1.5*v)
						val = l.A[idx]*v + l.B[idx]*(1.5*v2-0.5) + topTerm
						deriv = l.A[idx] + 3*l.B[idx]*v + l.C[idx]*(7.5*v2-1.5)
					}
					dz := -val
					edgeDelta[li][idx] += (dp*dz + 0.5*hp*dz*dz) * invN
					ops += 5
					if deg >= 2 {
						dzt := -topTerm
						demoteDelta[li][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invN
						ops += 5
					}
					if needPrev {
						l.deltaIn[i] += dp * deriv
						l.hIn[i] += hp * deriv * deriv
						ops += 5
					}
				}
			}

			if needPrev {
				dCur = l.deltaIn
				hCur = l.hIn
			}
		}
	}
	return edgeDelta, demoteDelta, ops, nil
}

// computeDeepExpansionGradients scores all inactive edges (RigL hypot(gA, gB))
// and active edges eligible for degree promotion (|gB| or |gC|) in one O(1) pass.
func (m *MLP) computeDeepExpansionGradients(data []Sample) (inactiveMag, promoteMag [][]float64, ops int64, err error) {
	if len(data) == 0 {
		return nil, nil, 0, fmt.Errorf("empty validation dataset")
	}
	numL := len(m.Layers)
	gA := make([][]float64, numL)
	gB := make([][]float64, numL)
	gP := make([][]float64, numL)
	for li, l := range m.Layers {
		gA[li] = make([]float64, len(l.Degree))
		gB[li] = make([]float64, len(l.Degree))
		gP[li] = make([]float64, len(l.Degree))
	}

	invN := 1.0 / float64(len(data))
	for _, s := range data {
		logits, fops, ferr := m.Forward(s.X)
		ops += fops
		if ferr != nil {
			return nil, nil, ops, ferr
		}
		_, lops := m.sampleLossAndGrad(logits, s)
		ops += lops

		dCur := m.dLogits
		scale := invN
		for li := numL - 1; li >= 0; li-- {
			l := m.Layers[li]
			var bops int64
			dCur, bops = l.Backward(dCur, scale, li > 0)
			ops += bops
			scale = 1.0

			for o := 0; o < l.OutDim; o++ {
				dp := l.dPreBuf[o]
				if dp == 0 {
					continue
				}
				base := o * l.InDim
				for i := 0; i < l.InDim; i++ {
					idx := base + i
					deg := l.Degree[idx]
					v := l.inBuf[i]
					if deg == 0 {
						gA[li][idx] += dp * v
						if l.MaxDegree >= 2 {
							gB[li][idx] += dp * (1.5*v*v - 0.5)
							ops += 7
						} else {
							ops += 2
						}
					} else if deg < l.MaxDegree {
						if deg == 1 {
							gP[li][idx] += dp * (1.5*v*v - 0.5)
							ops += 5
						} else if deg == 2 {
							v2 := v * v
							gP[li][idx] += dp * (2.5*v2*v - 1.5*v)
							ops += 6
						}
					}
				}
			}
		}
	}

	inactiveMag = make([][]float64, numL)
	promoteMag = make([][]float64, numL)
	for li, l := range m.Layers {
		inactiveMag[li] = make([]float64, len(l.Degree))
		promoteMag[li] = make([]float64, len(l.Degree))
		for idx := range l.Degree {
			inactiveMag[li][idx] = math.Hypot(gA[li][idx], gB[li][idx])
			promoteMag[li][idx] = math.Abs(gP[li][idx])
		}
	}
	return inactiveMag, promoteMag, ops, nil
}

// Evolve performs one O(1)-pass deep structural evolution step across all layers:
// Gauss-Newton ranked group pruning, adaptive degree demotion (3->2, 2->1), and
// plateau-triggered function-preserving edge regrowth / degree promotion.
func (m *MLP) Evolve(validation []Sample, bestValSoFar float64, cfg EvolveConfig) []Event {
	events := make([]Event, 0)
	baseline, _, ops := m.Evaluate(validation)
	m.Compute.EvolveOps += ops
	if !IsFinite(baseline) {
		return events
	}

	current := baseline
	maxAllowed := baseline * (1.0 + cfg.RelTolerance)
	pruned := 0
	demoted := 0

	// Track edges pruned in this pass so Reallocate never self-lobotomizes by
	// regrowing the exact same edges it just pruned.
	justPruned := make(map[int64]bool)
	edgeKey := func(li, idx int) int64 { return int64(li)<<32 | int64(idx) }

	if cfg.AllowPrune && m.ActiveEdges() > len(m.Layers) {
		edgeDelta, demoteDelta, gops, err := m.computeDeepGaussNewtonSaliency(validation)
		m.Compute.EvolveOps += gops
		if err != nil {
			return events
		}

		// Collect all prunable active edges across all layers.
		candidates := make([]globalEdgeScore, 0, m.ActiveEdges())
		for li, l := range m.Layers {
			for o := 0; o < l.OutDim; o++ {
				if len(l.activeCols[o]) <= 1 {
					continue
				}
				base := o * l.InDim
				for _, i := range l.activeCols[o] {
					idx := base + i
					candidates = append(candidates, globalEdgeScore{
						layer: li,
						idx:   idx,
						score: edgeDelta[li][idx],
					})
				}
			}
		}

		sort.Slice(candidates, func(i, j int) bool {
			if candidates[i].score != candidates[j].score {
				return candidates[i].score < candidates[j].score
			}
			if candidates[i].layer != candidates[j].layer {
				return candidates[i].layer < candidates[j].layer
			}
			return candidates[i].idx < candidates[j].idx
		})

		maxPrune := int(math.Floor(float64(m.ActiveEdges()) * cfg.MaxPruneFraction))
		if maxPrune < 1 {
			maxPrune = 1
		}
		if len(candidates) > maxPrune {
			candidates = candidates[:maxPrune]
		}

		if len(candidates) > 0 {
			baseSnap := m.Snapshot()
			bestK, bestLoss := m.findMaxSafePrunePrefix(validation, baseSnap, candidates, maxAllowed)
			if bestK > 0 {
				m.Restore(baseSnap)
				m.applyPrunePrefix(candidates[:bestK])
				for _, c := range candidates[:bestK] {
					justPruned[edgeKey(c.layer, c.idx)] = true
					events = append(events, Event{
						Kind:   "prune",
						Layer:  c.layer,
						Edge:   c.idx,
						Before: current,
						After:  bestLoss,
						Reason: "deep gauss-newton ranked group pruning within cumulative tolerance",
					})
				}
				current = bestLoss
				pruned = bestK
			}
		}

		// Adaptive degree demotion (3->2, 2->1) across all layers.
		if m.EdgeKind == EdgeAdaptive {
			demote := make([]globalEdgeScore, 0)
			for li, l := range m.Layers {
				for o := 0; o < l.OutDim; o++ {
					base := o * l.InDim
					for _, i := range l.activeCols[o] {
						idx := base + i
						if l.Degree[idx] >= 2 {
							demote = append(demote, globalEdgeScore{
								layer: li,
								idx:   idx,
								score: demoteDelta[li][idx],
							})
						}
					}
				}
			}
			sort.Slice(demote, func(i, j int) bool {
				if demote[i].score != demote[j].score {
					return demote[i].score < demote[j].score
				}
				if demote[i].layer != demote[j].layer {
					return demote[i].layer < demote[j].layer
				}
				return demote[i].idx < demote[j].idx
			})
			maxDemote := int(math.Floor(float64(m.ActiveEdges()) * cfg.MaxPruneFraction))
			if maxDemote < 1 {
				maxDemote = 1
			}
			if len(demote) > maxDemote {
				demote = demote[:maxDemote]
			}
			if len(demote) > 0 {
				baseSnap := m.Snapshot()
				bestK, bestLoss := m.findMaxSafeDemotePrefix(validation, baseSnap, demote, maxAllowed)
				if bestK > 0 {
					m.Restore(baseSnap)
					m.applyDemotePrefix(demote[:bestK])
					for _, c := range demote[:bestK] {
						events = append(events, Event{
							Kind:   "demote_degree",
							Layer:  c.layer,
							Edge:   c.idx,
							Degree: m.Layers[c.layer].Degree[c.idx],
							Before: current,
							After:  bestLoss,
							Reason: "deep gauss-newton degree demotion within cumulative tolerance",
						})
					}
					current = bestLoss
					demoted = bestK
				}
			}
		}
	}

	// Dynamic capacity reallocation: reinvest freed degree/edge budget into top-gradient
	// degree promotions (1->2, 2->3) and edge regrowth in a function-preserving batch.
	if cfg.Reallocate && cfg.AllowRegrow && (pruned > 0 || demoted > 0) {
		budget := pruned + demoted
		if budget > 0 {
			evs := m.reallocateFunctionPreserving(validation, current, budget, justPruned)
			events = append(events, evs...)
		}
		return events
	}

	// Plateau-triggered function-preserving regrowth / degree promotion.
	overfitting := cfg.TrainLoss > 0 && cfg.PrevTrainLoss > 0 && cfg.PrevValLoss > 0 &&
		baseline > cfg.PrevValLoss*1.02 && cfg.TrainLoss < cfg.PrevTrainLoss*0.98
	if cfg.AllowRegrow && pruned == 0 && !overfitting && IsFinite(bestValSoFar) && bestValSoFar > 0 {
		if baseline >= bestValSoFar*(1.0-cfg.PlateauThreshold) {
			if ev, ok := m.expandFunctionPreserving(validation, current); ok {
				events = append(events, ev)
			}
		}
	}

	return events
}

func (m *MLP) applyPrunePrefix(candidates []globalEdgeScore) {
	touched := make([]bool, len(m.Layers))
	for _, c := range candidates {
		l := m.Layers[c.layer]
		o := c.idx / l.InDim
		// Keep at least 1 active incoming edge per output neuron.
		activeForO := 0
		base := o * l.InDim
		for i := 0; i < l.InDim; i++ {
			if l.Degree[base+i] > 0 {
				activeForO++
			}
		}
		if activeForO <= 1 {
			continue
		}
		l.Degree[c.idx] = 0
		l.A[c.idx] = 0
		l.B[c.idx] = 0
		l.C[c.idx] = 0
		touched[c.layer] = true
	}
	for li, ok := range touched {
		if ok {
			m.Layers[li].RebuildIndex()
		}
	}
}

func (m *MLP) applyDemotePrefix(candidates []globalEdgeScore) {
	for _, c := range candidates {
		l := m.Layers[c.layer]
		if l.Degree[c.idx] == 3 {
			l.C[c.idx] = 0
			l.Degree[c.idx] = 2
		} else if l.Degree[c.idx] == 2 {
			l.B[c.idx] = 0
			l.Degree[c.idx] = 1
		}
	}
}

func (m *MLP) findMaxSafePrunePrefix(val []Sample, baseSnap MLPSnapshot, candidates []globalEdgeScore, maxAllowed float64) (int, float64) {
	k := len(candidates)
	m.applyPrunePrefix(candidates[:k])
	loss, _, ops := m.Evaluate(val)
	m.Compute.EvolveOps += ops
	if IsFinite(loss) && loss <= maxAllowed {
		m.Restore(baseSnap)
		return k, loss
	}

	lo, hi := 0, k-1
	bestK := 0
	bestLoss := maxAllowed
	for lo < hi {
		mid := (lo + hi + 1) / 2
		m.Restore(baseSnap)
		m.applyPrunePrefix(candidates[:mid])
		l, _, vops := m.Evaluate(val)
		m.Compute.EvolveOps += vops
		if IsFinite(l) && l <= maxAllowed {
			lo = mid
			bestK = mid
			bestLoss = l
		} else {
			hi = mid - 1
		}
	}
	m.Restore(baseSnap)
	return bestK, bestLoss
}

func (m *MLP) findMaxSafeDemotePrefix(val []Sample, baseSnap MLPSnapshot, candidates []globalEdgeScore, maxAllowed float64) (int, float64) {
	k := len(candidates)
	m.applyDemotePrefix(candidates[:k])
	loss, _, ops := m.Evaluate(val)
	m.Compute.EvolveOps += ops
	if IsFinite(loss) && loss <= maxAllowed {
		m.Restore(baseSnap)
		return k, loss
	}

	lo, hi := 0, k-1
	bestK := 0
	bestLoss := maxAllowed
	for lo < hi {
		mid := (lo + hi + 1) / 2
		m.Restore(baseSnap)
		m.applyDemotePrefix(candidates[:mid])
		l, _, vops := m.Evaluate(val)
		m.Compute.EvolveOps += vops
		if IsFinite(l) && l <= maxAllowed {
			lo = mid
			bestK = mid
			bestLoss = l
		} else {
			hi = mid - 1
		}
	}
	m.Restore(baseSnap)
	return bestK, bestLoss
}

func (m *MLP) expandFunctionPreserving(val []Sample, current float64) (Event, bool) {
	inactiveMag, promoteMag, gops, err := m.computeDeepExpansionGradients(val)
	m.Compute.EvolveOps += gops
	if err != nil {
		return Event{}, false
	}

	bestRegL, bestRegIdx := -1, -1
	bestRegMag := -1.0
	bestPromL, bestPromIdx := -1, -1
	bestPromMag := -1.0

	for li, l := range m.Layers {
		for idx, deg := range l.Degree {
			if deg == 0 {
				if inactiveMag[li][idx] > bestRegMag {
					bestRegMag = inactiveMag[li][idx]
					bestRegL = li
					bestRegIdx = idx
				}
			} else if m.EdgeKind == EdgeAdaptive && deg < l.MaxDegree {
				if promoteMag[li][idx] > bestPromMag {
					bestPromMag = promoteMag[li][idx]
					bestPromL = li
					bestPromIdx = idx
				}
			}
		}
	}

	if bestPromL >= 0 && bestPromMag >= bestRegMag {
		l := m.Layers[bestPromL]
		l.Degree[bestPromIdx]++
		if l.Degree[bestPromIdx] == 2 {
			l.B[bestPromIdx] = 0
			l.mB[bestPromIdx], l.vB[bestPromIdx], l.tB[bestPromIdx] = 0, 0, 0
		} else if l.Degree[bestPromIdx] == 3 {
			l.C[bestPromIdx] = 0
			l.mC[bestPromIdx], l.vC[bestPromIdx], l.tC[bestPromIdx] = 0, 0, 0
		}
		after, _, ops := m.Evaluate(val)
		m.Compute.EvolveOps += ops
		return Event{
			Kind:   "promote_degree",
			Layer:  bestPromL,
			Edge:   bestPromIdx,
			Degree: l.Degree[bestPromIdx],
			Before: current,
			After:  after,
			Reason: "plateau-triggered gradient-guided function-preserving degree promotion",
		}, true
	}

	if bestRegL < 0 {
		return Event{}, false
	}
	l := m.Layers[bestRegL]
	initDeg := DefaultInitDegree(m.EdgeKind)
	l.Degree[bestRegIdx] = initDeg
	l.A[bestRegIdx], l.B[bestRegIdx], l.C[bestRegIdx] = 0, 0, 0
	l.ResetEdgeAdam(bestRegIdx)
	l.RebuildIndex()

	after, _, ops := m.Evaluate(val)
	m.Compute.EvolveOps += ops
	return Event{
		Kind:   "regrow_edge",
		Layer:  bestRegL,
		Edge:   bestRegIdx,
		Degree: initDeg,
		Before: current,
		After:  after,
		Reason: "plateau-triggered gradient-guided function-preserving edge regrowth",
	}, true
}

// reallocateFunctionPreserving ranks all eligible degree promotions (1->2, 2->3)
// and inactive edges (0->initDeg) by validation gradient magnitude in one O(1)
// pass and applies up to `budget` function-preserving expansions (zero-initialized).
func (m *MLP) reallocateFunctionPreserving(val []Sample, current float64, budget int, exclude map[int64]bool) []Event {
	inactiveMag, promoteMag, gops, err := m.computeDeepExpansionGradients(val)
	m.Compute.EvolveOps += gops
	if err != nil {
		return nil
	}

	type expandCand struct {
		promote bool
		layer   int
		idx     int
		mag     float64
	}
	cands := make([]expandCand, 0)
	for li, l := range m.Layers {
		for idx, deg := range l.Degree {
			if deg == 0 {
				if exclude[int64(li)<<32|int64(idx)] {
					continue
				}
				if inactiveMag[li][idx] > 0 {
					cands = append(cands, expandCand{promote: false, layer: li, idx: idx, mag: inactiveMag[li][idx]})
				}
			} else if m.EdgeKind == EdgeAdaptive && deg < l.MaxDegree {
				if promoteMag[li][idx] > 0 {
					cands = append(cands, expandCand{promote: true, layer: li, idx: idx, mag: promoteMag[li][idx]})
				}
			}
		}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].mag != cands[j].mag {
			return cands[i].mag > cands[j].mag
		}
		if cands[i].layer != cands[j].layer {
			return cands[i].layer < cands[j].layer
		}
		return cands[i].idx < cands[j].idx
	})
	if len(cands) > budget {
		cands = cands[:budget]
	}

	touched := make([]bool, len(m.Layers))
	events := make([]Event, 0, len(cands))
	initDeg := DefaultInitDegree(m.EdgeKind)

	for _, c := range cands {
		l := m.Layers[c.layer]
		if c.promote {
			if l.Degree[c.idx] == 0 || l.Degree[c.idx] >= l.MaxDegree {
				continue
			}
			l.Degree[c.idx]++
			if l.Degree[c.idx] == 2 {
				l.B[c.idx] = 0
				l.mB[c.idx], l.vB[c.idx], l.tB[c.idx] = 0, 0, 0
			} else if l.Degree[c.idx] == 3 {
				l.C[c.idx] = 0
				l.mC[c.idx], l.vC[c.idx], l.tC[c.idx] = 0, 0, 0
			}
			events = append(events, Event{
				Kind:   "promote_degree",
				Layer:  c.layer,
				Edge:   c.idx,
				Degree: l.Degree[c.idx],
				Before: current,
				After:  current,
				Reason: "dynamic reallocation: promoted high-gradient edge degree",
			})
		} else {
			if l.Degree[c.idx] != 0 {
				continue
			}
			l.Degree[c.idx] = initDeg
			l.A[c.idx], l.B[c.idx], l.C[c.idx] = 0, 0, 0
			l.ResetEdgeAdam(c.idx)
			touched[c.layer] = true
			events = append(events, Event{
				Kind:   "regrow_edge",
				Layer:  c.layer,
				Edge:   c.idx,
				Degree: initDeg,
				Before: current,
				After:  current,
				Reason: "dynamic reallocation: regrew high-gradient inactive edge",
			})
		}
	}
	for li, ok := range touched {
		if ok {
			m.Layers[li].RebuildIndex()
		}
	}
	return events
}
