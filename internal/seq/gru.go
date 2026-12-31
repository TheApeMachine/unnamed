package seq

import (
	"fmt"
	"math"
	"sort"

	"unnamed/internal/substrate"
)

// PolyGRU is a gated recurrent language model whose candidate transition and
// output head are evolving orthogonal-Legendre PolyLayers. Because both the
// token embeddings tanh(E[tok]) and recurrent state h_t stay strictly in (-1, 1),
// the Legendre basis P1/P2/P3 remains orthogonal at every timestep.
type PolyGRU struct {
	VocabSize int                    `json:"vocab_size"`
	EmbedDim  int                    `json:"embed_dim"`
	HiddenDim int                    `json:"hidden_dim"`
	EdgeKind  substrate.EdgeKind     `json:"edge_kind"`
	Embed     []float64              `json:"embed"` // [V * D]
	Wz        []float64              `json:"wz"`    // [H * (D+H)] update gate weights
	Bz        []float64              `json:"bz"`    // [H] update gate biases
	Cand      *substrate.PolyLayer   `json:"cand"`  // (D+H) -> H with tanh
	Out       *substrate.PolyLayer   `json:"out"`   // H -> V logits
	Compute   substrate.ComputeStats `json:"compute"`

	// Gradient & Adam buffers for Embed and Update Gate.
	gEmbed, mEmbed, vEmbed []float64
	tEmbed                 []int
	touched                []bool
	gWz, mWz, vWz          []float64
	tWz                    []int
	gBz, mBz, vBz          []float64
	tBz                    []int

	// Reusable per-step scratch buffers.
	uBuf   []float64
	hBuf   []float64
	probs  []float64
	dLogit []float64
	rng    *substrate.RNG
}

func NewPolyGRU(vocabSize, embedDim, hiddenDim int, kind substrate.EdgeKind, seed int64) (*PolyGRU, error) {
	if vocabSize < 2 || embedDim < 1 || hiddenDim < 1 {
		return nil, fmt.Errorf("invalid PolyGRU dimensions: V=%d D=%d H=%d", vocabSize, embedDim, hiddenDim)
	}
	if kind == "" {
		kind = substrate.EdgeAdaptive
	}
	r := substrate.NewRNG(seed)
	inDim := embedDim + hiddenDim
	embN := vocabSize * embedDim
	wzN := hiddenDim * inDim

	embed := make([]float64, embN)
	embScale := 0.5 / math.Sqrt(float64(embedDim))
	for i := range embed {
		embed[i] = (r.Float64()*2 - 1) * embScale
	}

	wz := make([]float64, wzN)
	wzScale := 0.5 / math.Sqrt(float64(inDim))
	for i := range wz {
		wz[i] = (r.Float64()*2 - 1) * wzScale
	}
	bz := make([]float64, hiddenDim)

	cand := substrate.NewPolyLayer(inDim, hiddenDim, kind, true, r)
	out := substrate.NewPolyLayer(hiddenDim, vocabSize, kind, false, r)

	return &PolyGRU{
		VocabSize: vocabSize,
		EmbedDim:  embedDim,
		HiddenDim: hiddenDim,
		EdgeKind:  kind,
		Embed:     embed,
		Wz:        wz,
		Bz:        bz,
		Cand:      cand,
		Out:       out,
		gEmbed:    make([]float64, embN),
		mEmbed:    make([]float64, embN),
		vEmbed:    make([]float64, embN),
		tEmbed:    make([]int, embN),
		touched:   make([]bool, vocabSize),
		gWz:       make([]float64, wzN),
		mWz:       make([]float64, wzN),
		vWz:       make([]float64, wzN),
		tWz:       make([]int, wzN),
		gBz:       make([]float64, hiddenDim),
		mBz:       make([]float64, hiddenDim),
		vBz:       make([]float64, hiddenDim),
		tBz:       make([]int, hiddenDim),
		uBuf:      make([]float64, inDim),
		hBuf:      make([]float64, hiddenDim),
		probs:     make([]float64, vocabSize),
		dLogit:    make([]float64, vocabSize),
		rng:       r,
	}, nil
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1.0 + e)
}

// stepForward advances the recurrent state by one token tok, updating h in-place
// and returning logits and exact ops.
func (g *PolyGRU) stepForward(tok int, h []float64) ([]float64, int64) {
	if tok < 0 || tok >= g.VocabSize {
		tok = 0
	}
	var ops int64
	ebase := tok * g.EmbedDim
	for d := 0; d < g.EmbedDim; d++ {
		g.uBuf[d] = math.Tanh(g.Embed[ebase+d])
		ops += 10
	}
	copy(g.uBuf[g.EmbedDim:], h)

	inDim := g.EmbedDim + g.HiddenDim
	cand, cops := g.Cand.Forward(g.uBuf)
	ops += cops

	for j := 0; j < g.HiddenDim; j++ {
		sum := g.Bz[j]
		row := j * inDim
		for k := 0; k < inDim; k++ {
			sum += g.Wz[row+k] * g.uBuf[k]
		}
		ops += int64(inDim * 2)
		z := sigmoid(sum)
		h[j] = (1.0-z)*h[j] + z*cand[j]
		ops += 12
	}

	logits, oops := g.Out.Forward(h)
	ops += oops
	return logits, ops
}

// Evaluate computes mean cross-entropy, BPC, next-char accuracy, and ops over a
// contiguous token sequence (predicting ids[t+1] from ids[0..t]).
func (g *PolyGRU) Evaluate(ids []int) (ce, bpc, acc float64, ops int64) {
	if len(ids) < 2 {
		return math.Inf(1), math.Inf(1), 0, 0
	}
	clear(g.hBuf)
	correct := 0
	n := len(ids) - 1
	for t := 0; t < n; t++ {
		logits, fops := g.stepForward(ids[t], g.hBuf)
		ops += fops
		ops += softmaxProbs(logits, g.probs)
		target := ids[t+1]
		p := g.probs[target]
		if p < 1e-15 {
			p = 1e-15
		}
		ce += -math.Log(p)
		bestK := 0
		for k := 1; k < len(logits); k++ {
			if logits[k] > logits[bestK] {
				bestK = k
			}
		}
		if bestK == target {
			correct++
		}
	}
	nf := float64(n)
	ce /= nf
	bpc = ce / math.Ln2
	acc = float64(correct) / nf
	return ce, bpc, acc, ops
}

// ComputeBatchChunkGradients runs exact truncated BPTT over a mini-batch of
// chunks, averaging gradients across chunks for lower-variance Adam updates.
func (g *PolyGRU) ComputeBatchChunkGradients(chunks [][]int) (float64, int64, error) {
	if len(chunks) == 0 {
		return 0, 0, fmt.Errorf("empty chunk batch")
	}
	if len(chunks) == 1 {
		return g.ComputeChunkGradients(chunks[0])
	}
	g.Cand.ZeroGrads()
	g.Out.ZeroGrads()
	clear(g.gEmbed)
	clear(g.touched)
	clear(g.gWz)
	clear(g.gBz)

	// Accumulate across chunks by scaling each chunk's loss/grads by 1/len(chunks).
	// Reuse ComputeChunkGradients logic inline via scale.
	var totalOps int64
	totalLoss := 0.0
	invB := 1.0 / float64(len(chunks))
	for _, chunk := range chunks {
		l, ops, err := g.accumChunkGradients(chunk, invB)
		totalOps += ops
		if err != nil {
			return 0, totalOps, err
		}
		totalLoss += l
	}
	return totalLoss, totalOps, nil
}

// ComputeChunkGradients runs exact truncated BPTT over a contiguous token chunk
// (length T+1, predicting chunk[1..T] from chunk[0..T-1]), accumulating gradients
// into Embed, Wz, Bz, Cand, and Out.
func (g *PolyGRU) ComputeChunkGradients(chunk []int) (float64, int64, error) {
	g.Cand.ZeroGrads()
	g.Out.ZeroGrads()
	clear(g.gEmbed)
	clear(g.touched)
	clear(g.gWz)
	clear(g.gBz)
	return g.accumChunkGradients(chunk, 1.0)
}

func (g *PolyGRU) accumChunkGradients(chunk []int, batchScale float64) (float64, int64, error) {
	if len(chunk) < 2 {
		return 0, 0, fmt.Errorf("chunk too short: %d", len(chunk))
	}

	T := len(chunk) - 1
	inDim := g.EmbedDim + g.HiddenDim
	H := g.HiddenDim
	V := g.VocabSize

	uCache := make([][]float64, T)
	zCache := make([][]float64, T)
	candCache := make([][]float64, T)
	hCache := make([][]float64, T+1)
	logitsCache := make([][]float64, T)
	hCache[0] = make([]float64, H)

	var ops int64
	totalLoss := 0.0
	invT := batchScale / float64(T)

	// Forward pass over T steps.
	for t := 0; t < T; t++ {
		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		u := make([]float64, inDim)
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			u[d] = math.Tanh(g.Embed[ebase+d])
			ops += 10
		}
		copy(u[g.EmbedDim:], hCache[t])
		uCache[t] = u

		candOut, cops := g.Cand.Forward(u)
		ops += cops
		candCopy := make([]float64, H)
		copy(candCopy, candOut)
		candCache[t] = candCopy

		z := make([]float64, H)
		hNext := make([]float64, H)
		for j := 0; j < H; j++ {
			sum := g.Bz[j]
			row := j * inDim
			for k := 0; k < inDim; k++ {
				sum += g.Wz[row+k] * u[k]
			}
			ops += int64(inDim * 2)
			zj := sigmoid(sum)
			z[j] = zj
			hNext[j] = (1.0-zj)*hCache[t][j] + zj*candCopy[j]
			ops += 12
		}
		zCache[t] = z
		hCache[t+1] = hNext

		logits, oops := g.Out.Forward(hNext)
		ops += oops
		lCopy := make([]float64, V)
		copy(lCopy, logits)
		logitsCache[t] = lCopy

		ops += softmaxProbs(lCopy, g.probs)
		p := g.probs[chunk[t+1]]
		if p < 1e-15 {
			p = 1e-15
		}
		totalLoss += -math.Log(p) * invT
	}

	// Backward pass (BPTT from T-1 down to 0).
	dhNext := make([]float64, H)
	dCand := make([]float64, H)
	duGate := make([]float64, inDim)
	dhPrev := make([]float64, H)

	for t := T - 1; t >= 0; t-- {
		ops += softmaxProbs(logitsCache[t], g.probs)
		for k := 0; k < V; k++ {
			g.dLogit[k] = g.probs[k] * invT
		}
		g.dLogit[chunk[t+1]] -= invT
		ops += int64(V * 2)

		g.Out.SetIO(hCache[t+1], logitsCache[t])
		dhOut, oops := g.Out.Backward(g.dLogit, 1.0, true)
		ops += oops

		clear(duGate)
		for j := 0; j < H; j++ {
			dh := dhOut[j] + dhNext[j]
			zj := zCache[t][j]
			dCand[j] = dh * zj
			dz := dh * (candCache[t][j] - hCache[t][j])
			dzPre := dz * zj * (1.0 - zj)
			dhPrev[j] = dh * (1.0 - zj)
			g.gBz[j] += dzPre
			row := j * inDim
			u := uCache[t]
			for k := 0; k < inDim; k++ {
				g.gWz[row+k] += dzPre * u[k]
				duGate[k] += dzPre * g.Wz[row+k]
			}
			ops += int64(inDim*4 + 8)
		}

		g.Cand.SetIO(uCache[t], candCache[t])
		duCand, cops := g.Cand.Backward(dCand, 1.0, true)
		ops += cops

		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		g.touched[tok] = true
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			y := uCache[t][d]
			du := duGate[d] + duCand[d]
			g.gEmbed[ebase+d] += du * (1.0 - y*y)
			ops += 4
		}
		for j := 0; j < H; j++ {
			dhNext[j] = dhPrev[j] + duGate[g.EmbedDim+j] + duCand[g.EmbedDim+j]
		}
		ops += int64(H * 2)
	}

	return totalLoss, ops, nil
}

func adamStepSlice(w, g, m, v []float64, t []int, lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	for i := range w {
		t[i]++
		gi := g[i]
		m[i] = beta1*m[i] + (1-beta1)*gi
		v[i] = beta2*v[i] + (1-beta2)*gi*gi
		mh := m[i] / (1 - math.Pow(beta1, float64(t[i])))
		vh := v[i] / (1 - math.Pow(beta2, float64(t[i])))
		w[i] -= lr * mh / (math.Sqrt(vh) + eps)
	}
	return int64(len(w) * 10)
}

func (g *PolyGRU) applyAdam(lr float64) int64 {
	var ops int64
	ops += g.Cand.ApplyAdam(lr)
	ops += g.Out.ApplyAdam(lr)
	ops += adamStepSlice(g.Wz, g.gWz, g.mWz, g.vWz, g.tWz, lr)
	ops += adamStepSlice(g.Bz, g.gBz, g.mBz, g.vBz, g.tBz, lr)

	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	for tok := 0; tok < g.VocabSize; tok++ {
		if !g.touched[tok] {
			continue
		}
		base := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			idx := base + d
			g.tEmbed[idx]++
			gi := g.gEmbed[idx]
			g.mEmbed[idx] = beta1*g.mEmbed[idx] + (1-beta1)*gi
			g.vEmbed[idx] = beta2*g.vEmbed[idx] + (1-beta2)*gi*gi
			mh := g.mEmbed[idx] / (1 - math.Pow(beta1, float64(g.tEmbed[idx])))
			vh := g.vEmbed[idx] / (1 - math.Pow(beta2, float64(g.tEmbed[idx])))
			g.Embed[idx] -= lr * mh / (math.Sqrt(vh) + eps)
			ops += 10
		}
	}
	return ops
}

func (g *PolyGRU) TrainBudget(
	trainIDs, valIDs []int,
	maxTotalOps int64,
	chunkLen int,
	valInterval int,
	baseLR float64,
	evolveFracs []float64,
	ecfg substrate.EvolveConfig,
) (int, []substrate.Event, error) {
	if len(trainIDs) <= chunkLen {
		return 0, nil, fmt.Errorf("training sequence too short for chunkLen=%d", chunkLen)
	}
	if valInterval <= 0 {
		valInterval = 40
	}
	minLR := baseLR * 0.25

	bestVal, _, _, vops := g.Evaluate(valIDs)
	g.Compute.EvolveOps += vops
	bestSnap := g.Snapshot()
	nextEv := 0
	allEvents := make([]substrate.Event, 0)

	maxStart := len(trainIDs) - chunkLen - 1
	const batchChunks = 4
	chunks := make([][]int, batchChunks)
	steps := 0

	for g.Compute.TotalOps() < maxTotalOps {
		for b := 0; b < batchChunks; b++ {
			start := g.rng.Intn(maxStart + 1)
			chunks[b] = trainIDs[start : start+chunkLen+1]
		}

		progress := float64(g.Compute.TotalOps()) / float64(maxTotalOps)
		if progress > 1 {
			progress = 1
		}
		lr := minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))

		_, bops, err := g.ComputeBatchChunkGradients(chunks)
		g.Compute.TrainOps += bops
		if err != nil {
			return steps, allEvents, err
		}
		g.Compute.TrainOps += g.applyAdam(lr)
		if !g.IsFinite() {
			return steps, allEvents, fmt.Errorf("non-finite parameters in PolyGRU")
		}
		steps++

		if len(valIDs) >= 2 && steps%valInterval == 0 && g.Compute.TotalOps() < maxTotalOps {
			v, _, _, eops := g.Evaluate(valIDs)
			g.Compute.EvolveOps += eops
			if substrate.IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = g.Snapshot()
			}
		}

		if nextEv < len(evolveFracs) && float64(g.Compute.TotalOps()) >= evolveFracs[nextEv]*float64(maxTotalOps) {
			evs := g.Evolve(valIDs, ecfg)
			allEvents = append(allEvents, evs...)
			v, _, _, eops := g.Evaluate(valIDs)
			g.Compute.EvolveOps += eops
			if substrate.IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = g.Snapshot()
			}
			nextEv++
		}
	}

	if len(valIDs) >= 2 {
		v, _, _, eops := g.Evaluate(valIDs)
		g.Compute.EvolveOps += eops
		if substrate.IsFinite(v) && v < bestVal {
			bestSnap = g.Snapshot()
		}
		g.Restore(bestSnap)
	}
	return steps, allEvents, nil
}

// Evolve runs one O(1) 2nd-order Gauss-Newton pruning + adaptive degree
// demotion + function-preserving degree/edge reallocation pass over Cand & Out.
func (g *PolyGRU) Evolve(valIDs []int, cfg substrate.EvolveConfig) []substrate.Event {
	events := make([]substrate.Event, 0)
	if !cfg.AllowPrune || len(valIDs) < 2 {
		return events
	}
	baseline, _, _, ops := g.Evaluate(valIDs)
	g.Compute.EvolveOps += ops
	if !substrate.IsFinite(baseline) {
		return events
	}
	maxAllowed := baseline * (1.0 + cfg.RelTolerance)

	// Single O(1) pass over valIDs computing per-edge Gauss-Newton saliency for Out and Cand.
	layers := []*substrate.PolyLayer{g.Cand, g.Out}
	edgeDelta := make([][]float64, 2)
	demoteDelta := make([][]float64, 2)
	expandMag := make([][]float64, 2)
	promMag := make([][]float64, 2)
	for li, l := range layers {
		edgeDelta[li] = make([]float64, len(l.Degree))
		demoteDelta[li] = make([]float64, len(l.Degree))
		expandMag[li] = make([]float64, len(l.Degree))
		promMag[li] = make([]float64, len(l.Degree))
	}

	clear(g.hBuf)
	n := len(valIDs) - 1
	invN := 1.0 / float64(n)
	inDim := g.EmbedDim + g.HiddenDim
	H := g.HiddenDim

	dH := make([]float64, H)
	hH := make([]float64, H)
	hPrev := make([]float64, H)

	for t := 0; t < n; t++ {
		copy(hPrev, g.hBuf)
		tok := valIDs[t]
		if tok < 0 || tok >= g.VocabSize {
			tok = 0
		}
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			g.uBuf[d] = math.Tanh(g.Embed[ebase+d])
		}
		copy(g.uBuf[g.EmbedDim:], hPrev)

		candOut, cops := g.Cand.Forward(g.uBuf)
		g.Compute.EvolveOps += cops
		z := make([]float64, H)
		for j := 0; j < H; j++ {
			sum := g.Bz[j]
			row := j * inDim
			for k := 0; k < inDim; k++ {
				sum += g.Wz[row+k] * g.uBuf[k]
			}
			z[j] = sigmoid(sum)
			g.hBuf[j] = (1.0-z[j])*hPrev[j] + z[j]*candOut[j]
		}
		logits, oops := g.Out.Forward(g.hBuf)
		g.Compute.EvolveOps += oops + int64(H*inDim*2+H*12)
		g.Compute.EvolveOps += softmaxProbs(logits, g.probs)

		clear(dH)
		clear(hH)
		target := valIDs[t+1]

		// OutLayer saliency & backprop to h_t.
		for o := 0; o < g.Out.OutDim; o++ {
			p := g.probs[o]
			dp := p
			if o == target {
				dp -= 1.0
			}
			hp := p * (1.0 - p)
			base := o * g.Out.InDim
			for i := 0; i < g.Out.InDim; i++ {
				idx := base + i
				deg := g.Out.Degree[idx]
				v := g.hBuf[i]
				if deg == 0 {
					expandMag[1][idx] += math.Abs(dp*v) * invN
					continue
				}
				var val, deriv, top float64
				switch deg {
				case 1:
					val = g.Out.A[idx] * v
					deriv = g.Out.A[idx]
				case 2:
					top = g.Out.B[idx] * (1.5*v*v - 0.5)
					val = g.Out.A[idx]*v + top
					deriv = g.Out.A[idx] + 3*g.Out.B[idx]*v
				case 3:
					v2 := v * v
					top = g.Out.C[idx] * (2.5*v2*v - 1.5*v)
					val = g.Out.A[idx]*v + g.Out.B[idx]*(1.5*v2-0.5) + top
					deriv = g.Out.A[idx] + 3*g.Out.B[idx]*v + g.Out.C[idx]*(7.5*v2-1.5)
				}
				dz := -val
				edgeDelta[1][idx] += (dp*dz + 0.5*hp*dz*dz) * invN
				if deg >= 2 {
					dzt := -top
					demoteDelta[1][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invN
				}
				if deg < g.Out.MaxDegree {
					if deg == 1 {
						promMag[1][idx] += math.Abs(dp*(1.5*v*v-0.5)) * invN
					} else if deg == 2 {
						promMag[1][idx] += math.Abs(dp*(2.5*v*v*v-1.5*v)) * invN
					}
				}
				dH[i] += dp * deriv
				hH[i] += hp * deriv * deriv
			}
		}

		// CandLayer saliency.
		for j := 0; j < H; j++ {
			tp := 1.0 - candOut[j]*candOut[j]
			dp := dH[j] * z[j] * tp
			hp := hH[j] * z[j] * z[j] * tp * tp
			base := j * inDim
			for i := 0; i < inDim; i++ {
				idx := base + i
				deg := g.Cand.Degree[idx]
				v := g.uBuf[i]
				if deg == 0 {
					expandMag[0][idx] += math.Abs(dp*v) * invN
					continue
				}
				var val, top float64
				switch deg {
				case 1:
					val = g.Cand.A[idx] * v
				case 2:
					top = g.Cand.B[idx] * (1.5*v*v - 0.5)
					val = g.Cand.A[idx]*v + top
				case 3:
					v2 := v * v
					top = g.Cand.C[idx] * (2.5*v2*v - 1.5*v)
					val = g.Cand.A[idx]*v + g.Cand.B[idx]*(1.5*v2-0.5) + top
				}
				dz := -val
				edgeDelta[0][idx] += (dp*dz + 0.5*hp*dz*dz) * invN
				if deg >= 2 {
					dzt := -top
					demoteDelta[0][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invN
				}
				if deg < g.Cand.MaxDegree {
					if deg == 1 {
						promMag[0][idx] += math.Abs(dp*(1.5*v*v-0.5)) * invN
					} else if deg == 2 {
						promMag[0][idx] += math.Abs(dp*(2.5*v*v*v-1.5*v)) * invN
					}
				}
			}
		}
		g.Compute.EvolveOps += int64((g.Out.ActiveEdges() + g.Cand.ActiveEdges()) * 6)
	}

	type cand struct {
		li    int
		idx   int
		score float64
	}
	activeTotal := g.Cand.ActiveEdges() + g.Out.ActiveEdges()
	maxStep := int(math.Floor(float64(activeTotal) * cfg.MaxPruneFraction))
	if maxStep < 1 {
		maxStep = 1
	}

	// 1. Group-verified pruning.
	pruneCands := make([]cand, 0, activeTotal)
	for li, l := range layers {
		cols := l.ActiveCols()
		for o := 0; o < l.OutDim; o++ {
			if len(cols[o]) <= 1 {
				continue
			}
			base := o * l.InDim
			for _, i := range cols[o] {
				idx := base + i
				pruneCands = append(pruneCands, cand{li: li, idx: idx, score: edgeDelta[li][idx]})
			}
		}
	}
	sort.Slice(pruneCands, func(i, j int) bool { return pruneCands[i].score < pruneCands[j].score })
	if len(pruneCands) > maxStep {
		pruneCands = pruneCands[:maxStep]
	}

	applyPrune := func(m int) {
		for _, c := range pruneCands[:m] {
			l := layers[c.li]
			o := c.idx / l.InDim
			cnt := 0
			base := o * l.InDim
			for i := 0; i < l.InDim; i++ {
				if l.Degree[base+i] > 0 {
					cnt++
				}
			}
			if cnt <= 1 {
				continue
			}
			l.Degree[c.idx] = 0
			l.A[c.idx], l.B[c.idx], l.C[c.idx] = 0, 0, 0
		}
		g.Cand.RebuildIndex()
		g.Out.RebuildIndex()
	}

	// 1. O(1)-pass Gauss-Newton budget selection + 1-2 pass verification.
	tolBudget := baseline * cfg.RelTolerance
	selectPrefix := func(cands []cand) int {
		sumDelta := 0.0
		k := 0
		for _, c := range cands {
			if c.score < 0 || sumDelta+c.score <= tolBudget {
				if c.score > 0 {
					sumDelta += c.score
				}
				k++
			} else {
				break
			}
		}
		return k
	}

	pruned := 0
	if len(pruneCands) > 0 {
		k := selectPrefix(pruneCands)
		if k > 0 {
			snap := g.Snapshot()
			for k > 0 {
				g.Restore(snap)
				applyPrune(k)
				l, _, _, vops := g.Evaluate(valIDs)
				g.Compute.EvolveOps += vops
				if substrate.IsFinite(l) && l <= maxAllowed {
					pruned = k
					for _, c := range pruneCands[:k] {
						events = append(events, EventOrWrap("prune", c.li, c.idx, 0))
					}
					break
				}
				k /= 2
			}
			if pruned == 0 {
				g.Restore(snap)
			}
		}
	}

	// 2. O(1)-pass Gauss-Newton degree demotion (3->2, 2->1) + 1-2 pass verification.
	demoted := 0
	if g.EdgeKind == substrate.EdgeAdaptive {
		demCands := make([]cand, 0)
		for li, l := range layers {
			for idx, deg := range l.Degree {
				if deg >= 2 {
					demCands = append(demCands, cand{li: li, idx: idx, score: demoteDelta[li][idx]})
				}
			}
		}
		sort.Slice(demCands, func(i, j int) bool { return demCands[i].score < demCands[j].score })
		if len(demCands) > maxStep {
			demCands = demCands[:maxStep]
		}
		applyDem := func(m int) {
			for _, c := range demCands[:m] {
				l := layers[c.li]
				if l.Degree[c.idx] == 3 {
					l.C[c.idx] = 0
					l.Degree[c.idx] = 2
				} else if l.Degree[c.idx] == 2 {
					l.B[c.idx] = 0
					l.Degree[c.idx] = 1
				}
			}
		}
		if len(demCands) > 0 {
			k := selectPrefix(demCands)
			if k > 0 {
				snap := g.Snapshot()
				for k > 0 {
					g.Restore(snap)
					applyDem(k)
					l, _, _, vops := g.Evaluate(valIDs)
					g.Compute.EvolveOps += vops
					if substrate.IsFinite(l) && l <= maxAllowed {
						demoted = k
						for _, c := range demCands[:k] {
							events = append(events, EventOrWrap("demote_degree", c.li, c.idx, layers[c.li].Degree[c.idx]))
						}
						break
					}
					k /= 2
				}
				if demoted == 0 {
					g.Restore(snap)
				}
			}
		}
	}

	// 3. Function-preserving reallocation: promote top-gradient edges (1->2, 2->3)
	// or regrow top-gradient inactive edges up to freed budget.
	if cfg.Reallocate && (pruned+demoted) > 0 {
		type expCand struct {
			promote bool
			li      int
			idx     int
			mag     float64
		}
		exp := make([]expCand, 0)
		for li, l := range layers {
			for idx, deg := range l.Degree {
				if deg == 0 && expandMag[li][idx] > 0 {
					exp = append(exp, expCand{promote: false, li: li, idx: idx, mag: expandMag[li][idx]})
				} else if g.EdgeKind == substrate.EdgeAdaptive && deg > 0 && deg < l.MaxDegree && promMag[li][idx] > 0 {
					exp = append(exp, expCand{promote: true, li: li, idx: idx, mag: promMag[li][idx]})
				}
			}
		}
		sort.Slice(exp, func(i, j int) bool { return exp[i].mag > exp[j].mag })
		budget := pruned + demoted
		if len(exp) > budget {
			exp = exp[:budget]
		}
		initDeg := substrate.DefaultInitDegree(g.EdgeKind)
		for _, c := range exp {
			l := layers[c.li]
			if c.promote && l.Degree[c.idx] > 0 && l.Degree[c.idx] < l.MaxDegree {
				l.Degree[c.idx]++
				if l.Degree[c.idx] == 2 {
					l.B[c.idx] = 0
				} else {
					l.C[c.idx] = 0
				}
				events = append(events, EventOrWrap("promote_degree", c.li, c.idx, l.Degree[c.idx]))
			} else if !c.promote && l.Degree[c.idx] == 0 {
				l.Degree[c.idx] = initDeg
				l.A[c.idx], l.B[c.idx], l.C[c.idx] = 0, 0, 0
				l.ResetEdgeAdam(c.idx)
				events = append(events, EventOrWrap("regrow_edge", c.li, c.idx, initDeg))
			}
		}
		g.Cand.RebuildIndex()
		g.Out.RebuildIndex()
	}

	return events
}

func EventOrWrap(kind string, layer, edge int, deg uint8) substrate.Event {
	return substrate.Event{Kind: kind, Layer: layer, Edge: edge, Degree: deg}
}

func (g *PolyGRU) Parameters() int {
	return len(g.Embed) + len(g.Wz) + len(g.Bz) + g.Cand.Parameters() + g.Out.Parameters()
}

func (g *PolyGRU) DegreeHistogram() [4]int {
	var h [4]int
	for _, l := range []*substrate.PolyLayer{g.Cand, g.Out} {
		for _, d := range l.Degree {
			if d > 3 {
				d = 3
			}
			h[d]++
		}
	}
	return h
}

func (g *PolyGRU) IsFinite() bool {
	for _, v := range g.Embed {
		if !substrate.IsFinite(v) {
			return false
		}
	}
	for _, v := range g.Wz {
		if !substrate.IsFinite(v) {
			return false
		}
	}
	for _, v := range g.Bz {
		if !substrate.IsFinite(v) {
			return false
		}
	}
	return g.Cand.IsFinite() && g.Out.IsFinite()
}

type PolyGRUSnapshot struct {
	Embed []float64
	Wz    []float64
	Bz    []float64
	Cand  substrate.LayerSnapshot
	Out   substrate.LayerSnapshot
}

func (g *PolyGRU) Snapshot() PolyGRUSnapshot {
	emb := append([]float64(nil), g.Embed...)
	wz := append([]float64(nil), g.Wz...)
	bz := append([]float64(nil), g.Bz...)
	return PolyGRUSnapshot{Embed: emb, Wz: wz, Bz: bz, Cand: g.Cand.Snapshot(), Out: g.Out.Snapshot()}
}

func (g *PolyGRU) Restore(s PolyGRUSnapshot) {
	copy(g.Embed, s.Embed)
	copy(g.Wz, s.Wz)
	copy(g.Bz, s.Bz)
	g.Cand.Restore(s.Cand)
	g.Out.Restore(s.Out)
}

func (g *PolyGRU) Generate(vocab *Vocab, prompt string, maxTokens int, temp float64, topK int, seed int64) (string, []TokenTrace) {
	if temp <= 0 {
		temp = 1.0
	}
	if topK <= 0 || topK > vocab.Size() {
		topK = vocab.Size()
	}
	r := substrate.NewRNG(seed)
	ids := vocab.Encode(prompt)
	h := make([]float64, g.HiddenDim)
	var logits []float64
	for _, tok := range ids {
		logits, _ = g.stepForward(tok, h)
	}
	if len(logits) == 0 {
		logits, _ = g.stepForward(0, h)
	}

	type kv struct {
		id int
		p  float64
	}
	scaled := make([]float64, vocab.Size())
	probs := make([]float64, vocab.Size())
	genIDs := make([]int, 0, maxTokens)
	traces := make([]TokenTrace, 0, maxTokens)

	for step := 0; step < maxTokens; step++ {
		for k, v := range logits {
			scaled[k] = v / temp
		}
		softmaxProbs(scaled, probs)

		ent := 0.0
		for _, p := range probs {
			if p > 1e-12 {
				ent -= p * math.Log2(p)
			}
		}
		cands := make([]kv, vocab.Size())
		for k, p := range probs {
			cands[k] = kv{id: k, p: p}
		}
		sort.Slice(cands, func(i, j int) bool { return cands[i].p > cands[j].p })
		if topK < len(cands) {
			cands = cands[:topK]
		}
		sumP := 0.0
		for _, c := range cands {
			sumP += c.p
		}
		u := r.Float64() * sumP
		chosen := cands[0].id
		acc := 0.0
		for _, c := range cands {
			acc += c.p
			if u <= acc {
				chosen = c.id
				break
			}
		}

		genIDs = append(genIDs, chosen)
		traces = append(traces, TokenTrace{
			Char:    vocab.Decode([]int{chosen}),
			Prob:    probs[chosen],
			Entropy: ent,
		})
		logits, _ = g.stepForward(chosen, h)
	}
	return vocab.Decode(genIDs), traces
}
