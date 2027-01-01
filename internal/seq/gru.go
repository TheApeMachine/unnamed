package seq

import (
	"fmt"
	"math"
	"sort"
	"sync"

	"unnamed/internal/substrate"
)

// PolyGRU is a gated recurrent language model whose candidate transition and
// output head are evolving orthogonal-Legendre PolyLayers. It supports
// function-preserving progressive hidden-unit growth (ActiveHidden <= HiddenDim),
// deterministic parallel mini-batch BPTT, and O(1) BPTT-scored Gauss-Newton
// structural evolution.
type PolyGRU struct {
	VocabSize    int                    `json:"vocab_size"`
	EmbedDim     int                    `json:"embed_dim"`
	HiddenDim    int                    `json:"hidden_dim"`
	ActiveHidden int                    `json:"active_hidden"`
	EdgeKind     substrate.EdgeKind     `json:"edge_kind"`
	Embed        []float64              `json:"embed"` // [V * D]
	Wz           []float64              `json:"wz"`    // [H * (D+H)] update gate weights
	Bz           []float64              `json:"bz"`    // [H] update gate biases
	Cand         *substrate.PolyLayer   `json:"cand"`  // (D+H) -> H with tanh
	Out          *substrate.PolyLayer   `json:"out"`   // H -> V logits
	Compute      substrate.ComputeStats `json:"compute"`

	// Gradient & Adam buffers for Embed and Update Gate.
	gEmbed, mEmbed, vEmbed []float64
	tEmbed                 []int
	touched                []bool
	gWz, mWz, vWz          []float64
	tWz                    []int
	gBz, mBz, vBz          []float64
	tBz                    []int

	// Reusable per-step scratch buffers & parallel BPTT worker pool.
	uBuf    []float64
	hBuf    []float64
	probs   []float64
	workers []*chunkWorker
	rng     *substrate.RNG
}

func NewPolyGRU(vocabSize, embedDim, hiddenDim int, kind substrate.EdgeKind, seed int64) (*PolyGRU, error) {
	return NewPolyGRUWithInit(vocabSize, embedDim, hiddenDim, hiddenDim, kind, seed)
}

func NewPolyGRUWithInit(vocabSize, embedDim, hiddenDim, initHidden int, kind substrate.EdgeKind, seed int64) (*PolyGRU, error) {
	if vocabSize < 2 || embedDim < 1 || hiddenDim < 1 {
		return nil, fmt.Errorf("invalid PolyGRU dimensions: V=%d D=%d H=%d", vocabSize, embedDim, hiddenDim)
	}
	if initHidden <= 0 || initHidden > hiddenDim {
		initHidden = hiddenDim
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

	activeIn := embedDim + initHidden
	wz := make([]float64, wzN)
	wzScale := 0.5 / math.Sqrt(float64(activeIn))
	for j := 0; j < initHidden; j++ {
		row := j * inDim
		for k := 0; k < activeIn; k++ {
			wz[row+k] = (r.Float64()*2 - 1) * wzScale
		}
	}
	bz := make([]float64, hiddenDim)

	cand := substrate.NewPolyLayer(inDim, hiddenDim, kind, true, r)
	out := substrate.NewPolyLayer(hiddenDim, vocabSize, kind, false, r)

	// Deactivate dormant units [initHidden..hiddenDim-1] so they cost zero FLOPs and params.
	if initHidden < hiddenDim {
		for o := 0; o < hiddenDim; o++ {
			base := o * inDim
			for i := 0; i < inDim; i++ {
				if o >= initHidden || i >= activeIn {
					idx := base + i
					cand.Degree[idx] = 0
					cand.A[idx], cand.B[idx], cand.C[idx] = 0, 0, 0
				}
			}
		}
		for o := 0; o < vocabSize; o++ {
			base := o * hiddenDim
			for i := initHidden; i < hiddenDim; i++ {
				idx := base + i
				out.Degree[idx] = 0
				out.A[idx], out.B[idx], out.C[idx] = 0, 0, 0
			}
		}
		cand.RebuildIndex()
		out.RebuildIndex()
	}

	return &PolyGRU{
		VocabSize:    vocabSize,
		EmbedDim:     embedDim,
		HiddenDim:    hiddenDim,
		ActiveHidden: initHidden,
		EdgeKind:     kind,
		Embed:        embed,
		Wz:           wz,
		Bz:           bz,
		Cand:         cand,
		Out:          out,
		gEmbed:       make([]float64, embN),
		mEmbed:       make([]float64, embN),
		vEmbed:       make([]float64, embN),
		tEmbed:       make([]int, embN),
		touched:      make([]bool, vocabSize),
		gWz:          make([]float64, wzN),
		mWz:          make([]float64, wzN),
		vWz:          make([]float64, wzN),
		tWz:          make([]int, wzN),
		gBz:          make([]float64, hiddenDim),
		mBz:          make([]float64, hiddenDim),
		vBz:          make([]float64, hiddenDim),
		tBz:          make([]int, hiddenDim),
		uBuf:         make([]float64, inDim),
		hBuf:         make([]float64, hiddenDim),
		probs:        make([]float64, vocabSize),
		rng:          r,
	}, nil
}

// GrowHidden activates addUnits dormant hidden units in a strictly
// function-preserving manner: incoming weights to new units are randomly
// initialized so they produce rich non-zero states immediately, while all
// outgoing weights into Out and into existing hidden units are zero-initialized.
func (g *PolyGRU) GrowHidden(addUnits int) int {
	if addUnits <= 0 || g.ActiveHidden >= g.HiddenDim {
		return 0
	}
	oldH := g.ActiveHidden
	newH := oldH + addUnits
	if newH > g.HiddenDim {
		newH = g.HiddenDim
	}
	inDim := g.EmbedDim + g.HiddenDim
	newActiveIn := g.EmbedDim + newH
	oldActiveIn := g.EmbedDim + oldH
	initDeg := substrate.DefaultInitDegree(g.EdgeKind)
	scale := 1.0 / math.Sqrt(float64(newActiveIn))

	// 1. Initialize incoming weights for new units j in [oldH..newH-1].
	for j := oldH; j < newH; j++ {
		g.Bz[j] = 0
		g.mBz[j], g.vBz[j], g.tBz[j] = 0, 0, 0
		g.Cand.Bias[j] = 0
		g.Cand.ResetBiasAdam(j)

		row := j * inDim
		for k := 0; k < newActiveIn; k++ {
			idx := row + k
			g.Wz[idx] = (g.rng.Float64()*2 - 1) * 0.5 * scale
			g.mWz[idx], g.vWz[idx], g.tWz[idx] = 0, 0, 0

			g.Cand.Degree[idx] = initDeg
			g.Cand.A[idx] = (g.rng.Float64()*2 - 1) * 0.6 * scale
			if initDeg >= 2 {
				g.Cand.B[idx] = (g.rng.Float64()*2 - 1) * 0.12 * scale
			} else {
				g.Cand.B[idx] = 0
			}
			g.Cand.C[idx] = 0
			g.Cand.ResetEdgeAdam(idx)
		}
	}

	// 2. Zero-initialize outgoing recurrent edges from new units into existing units [0..oldH-1].
	for j := 0; j < oldH; j++ {
		row := j * inDim
		for k := oldActiveIn; k < newActiveIn; k++ {
			idx := row + k
			g.Wz[idx] = 0
			g.mWz[idx], g.vWz[idx], g.tWz[idx] = 0, 0, 0

			g.Cand.Degree[idx] = initDeg
			g.Cand.A[idx], g.Cand.B[idx], g.Cand.C[idx] = 0, 0, 0
			g.Cand.ResetEdgeAdam(idx)
		}
	}

	// 3. Zero-initialize outgoing edges from new units into Out [0..V-1].
	for o := 0; o < g.VocabSize; o++ {
		base := o * g.HiddenDim
		for j := oldH; j < newH; j++ {
			idx := base + j
			g.Out.Degree[idx] = initDeg
			g.Out.A[idx], g.Out.B[idx], g.Out.C[idx] = 0, 0, 0
			g.Out.ResetEdgeAdam(idx)
		}
	}

	g.ActiveHidden = newH
	g.Cand.RebuildIndex()
	g.Out.RebuildIndex()
	return newH - oldH
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1.0 + e)
}

func evalPolyEdge(l *substrate.PolyLayer, idx int, v float64) (float64, int64) {
	switch l.Degree[idx] {
	case 1:
		return l.A[idx] * v, 2
	case 2:
		return l.A[idx]*v + l.B[idx]*(1.5*v*v-0.5), 7
	case 3:
		v2 := v * v
		return l.A[idx]*v + l.B[idx]*(1.5*v2-0.5) + l.C[idx]*(2.5*v2*v-1.5*v), 12
	default:
		return 0, 0
	}
}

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
	H := g.ActiveHidden
	inDim := g.EmbedDim + g.HiddenDim
	activeIn := g.EmbedDim + H
	copy(g.uBuf[g.EmbedDim:activeIn], h[:H])

	candCols := g.Cand.ActiveCols()
	for j := 0; j < H; j++ {
		csum := g.Cand.Bias[j]
		cbase := j * inDim
		for _, i := range candCols[j] {
			val, eops := evalPolyEdge(g.Cand, cbase+i, g.uBuf[i])
			csum += val
			ops += eops
		}
		candVal := math.Tanh(csum)
		ops += 10

		zsum := g.Bz[j]
		row := j * inDim
		for k := 0; k < activeIn; k++ {
			zsum += g.Wz[row+k] * g.uBuf[k]
		}
		ops += int64(activeIn * 2)
		z := sigmoid(zsum)
		h[j] = (1.0-z)*h[j] + z*candVal
		ops += 12
	}

	outCols := g.Out.ActiveCols()
	logits := make([]float64, g.VocabSize)
	for o := 0; o < g.VocabSize; o++ {
		sum := g.Out.Bias[o]
		base := o * g.HiddenDim
		for _, i := range outCols[o] {
			val, eops := evalPolyEdge(g.Out, base+i, h[i])
			sum += val
			ops += eops
		}
		logits[o] = sum
	}
	return logits, ops
}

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

// chunkWorker holds reusable thread-local BPTT gradient and activation buffers
// so parallel mini-batch BPTT performs zero heap allocations in the hot loop.
type chunkWorker struct {
	loss    float64
	ops     int64
	err     error
	gEmbed  []float64
	touched []bool
	gWz     []float64
	gBz     []float64
	candGA  []float64
	candGB  []float64
	candGC  []float64
	candGBi []float64
	outGA   []float64
	outGB   []float64
	outGC   []float64
	outGBi  []float64

	// Reusable per-chunk flat activation/gradient scratch buffers.
	uFlat      []float64
	zFlat      []float64
	candFlat   []float64
	hFlat      []float64
	logitsFlat []float64
	probs      []float64
	dhNext     []float64
	dhOut      []float64
	dCand      []float64
	duTotal    []float64
	dhPrev     []float64
}

func (g *PolyGRU) ensureWorkers(n, T int) {
	inDim := g.EmbedDim + g.HiddenDim
	H := g.HiddenDim
	V := g.VocabSize
	if len(g.workers) < n {
		for len(g.workers) < n {
			g.workers = append(g.workers, &chunkWorker{
				gEmbed:  make([]float64, len(g.Embed)),
				touched: make([]bool, V),
				gWz:     make([]float64, len(g.Wz)),
				gBz:     make([]float64, len(g.Bz)),
				candGA:  make([]float64, len(g.Cand.A)),
				candGB:  make([]float64, len(g.Cand.B)),
				candGC:  make([]float64, len(g.Cand.C)),
				candGBi: make([]float64, len(g.Cand.Bias)),
				outGA:   make([]float64, len(g.Out.A)),
				outGB:   make([]float64, len(g.Out.B)),
				outGC:   make([]float64, len(g.Out.C)),
				outGBi:  make([]float64, len(g.Out.Bias)),
				probs:   make([]float64, V),
				dhNext:  make([]float64, H),
				dhOut:   make([]float64, H),
				dCand:   make([]float64, H),
				duTotal: make([]float64, inDim),
				dhPrev:  make([]float64, H),
			})
		}
	}
	for i := 0; i < n; i++ {
		w := g.workers[i]
		if cap(w.uFlat) < T*inDim {
			w.uFlat = make([]float64, T*inDim)
		}
		if cap(w.zFlat) < T*H {
			w.zFlat = make([]float64, T*H)
		}
		if cap(w.candFlat) < T*H {
			w.candFlat = make([]float64, T*H)
		}
		if cap(w.hFlat) < (T+1)*H {
			w.hFlat = make([]float64, (T+1)*H)
		}
		if cap(w.logitsFlat) < T*V {
			w.logitsFlat = make([]float64, T*V)
		}
	}
}

func (g *PolyGRU) computeChunkInto(cg *chunkWorker, chunk []int, batchScale float64) {
	cg.loss = 0
	cg.ops = 0
	cg.err = nil
	clear(cg.gEmbed)
	clear(cg.touched)
	clear(cg.gWz)
	clear(cg.gBz)
	clear(cg.candGA)
	clear(cg.candGB)
	clear(cg.candGC)
	clear(cg.candGBi)
	clear(cg.outGA)
	clear(cg.outGB)
	clear(cg.outGC)
	clear(cg.outGBi)

	if len(chunk) < 2 {
		cg.err = fmt.Errorf("chunk too short: %d", len(chunk))
		return
	}

	T := len(chunk) - 1
	H := g.ActiveHidden
	inDim := g.EmbedDim + g.HiddenDim
	activeIn := g.EmbedDim + H
	V := g.VocabSize
	candCols := g.Cand.ActiveCols()
	outCols := g.Out.ActiveCols()

	uFlat := cg.uFlat[:T*activeIn]
	zFlat := cg.zFlat[:T*H]
	candFlat := cg.candFlat[:T*H]
	hFlat := cg.hFlat[:(T+1)*H]
	clear(hFlat[:H]) // h_0 = 0
	logitsFlat := cg.logitsFlat[:T*V]
	probs := cg.probs

	var ops int64
	totalLoss := 0.0
	invT := batchScale / float64(T)

	// Forward pass over T steps (read-only on g, zero heap allocations).
	for t := 0; t < T; t++ {
		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		u := uFlat[t*activeIn : (t+1)*activeIn]
		hPrev := hFlat[t*H : (t+1)*H]
		hNext := hFlat[(t+1)*H : (t+2)*H]
		candVal := candFlat[t*H : (t+1)*H]
		z := zFlat[t*H : (t+1)*H]
		logits := logitsFlat[t*V : (t+1)*V]

		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			u[d] = math.Tanh(g.Embed[ebase+d])
			ops += 10
		}
		copy(u[g.EmbedDim:], hPrev)

		for j := 0; j < H; j++ {
			csum := g.Cand.Bias[j]
			cbase := j * inDim
			for _, i := range candCols[j] {
				val, eops := evalPolyEdge(g.Cand, cbase+i, u[i])
				csum += val
				ops += eops
			}
			cv := math.Tanh(csum)
			candVal[j] = cv
			ops += 10

			zsum := g.Bz[j]
			row := j * inDim
			for k := 0; k < activeIn; k++ {
				zsum += g.Wz[row+k] * u[k]
			}
			ops += int64(activeIn * 2)
			zj := sigmoid(zsum)
			z[j] = zj
			hNext[j] = (1.0-zj)*hPrev[j] + zj*cv
			ops += 12
		}

		for o := 0; o < V; o++ {
			sum := g.Out.Bias[o]
			base := o * g.HiddenDim
			for _, i := range outCols[o] {
				val, eops := evalPolyEdge(g.Out, base+i, hNext[i])
				sum += val
				ops += eops
			}
			logits[o] = sum
		}

		ops += softmaxProbs(logits, probs)
		p := probs[chunk[t+1]]
		if p < 1e-15 {
			p = 1e-15
		}
		totalLoss += -math.Log(p) * invT
	}

	// Backward pass (BPTT from T-1 down to 0).
	dhNext := cg.dhNext[:H]
	clear(dhNext)
	dhOut := cg.dhOut[:H]
	dCand := cg.dCand[:H]
	duTotal := cg.duTotal[:activeIn]
	dhPrev := cg.dhPrev[:H]

	for t := T - 1; t >= 0; t-- {
		logits := logitsFlat[t*V : (t+1)*V]
		hCur := hFlat[(t+1)*H : (t+2)*H]
		hPrv := hFlat[t*H : (t+1)*H]
		candVal := candFlat[t*H : (t+1)*H]
		z := zFlat[t*H : (t+1)*H]
		u := uFlat[t*activeIn : (t+1)*activeIn]

		ops += softmaxProbs(logits, probs)
		clear(dhOut)
		for o := 0; o < V; o++ {
			dp := probs[o] * invT
			if o == chunk[t+1] {
				dp -= invT
			}
			cg.outGBi[o] += dp
			base := o * g.HiddenDim
			for _, i := range outCols[o] {
				idx := base + i
				v := hCur[i]
				switch g.Out.Degree[idx] {
				case 1:
					cg.outGA[idx] += dp * v
					dhOut[i] += dp * g.Out.A[idx]
					ops += 4
				case 2:
					cg.outGA[idx] += dp * v
					cg.outGB[idx] += dp * (1.5*v*v - 0.5)
					dhOut[i] += dp * (g.Out.A[idx] + 3*g.Out.B[idx]*v)
					ops += 11
				case 3:
					v2 := v * v
					cg.outGA[idx] += dp * v
					cg.outGB[idx] += dp * (1.5*v2 - 0.5)
					cg.outGC[idx] += dp * (2.5*v2*v - 1.5*v)
					dhOut[i] += dp * (g.Out.A[idx] + 3*g.Out.B[idx]*v + g.Out.C[idx]*(7.5*v2-1.5))
					ops += 20
				}
			}
		}

		clear(duTotal)
		for j := 0; j < H; j++ {
			dh := dhOut[j] + dhNext[j]
			zj := z[j]
			dCand[j] = dh * zj
			dz := dh * (candVal[j] - hPrv[j])
			dzPre := dz * zj * (1.0 - zj)
			dhPrev[j] = dh * (1.0 - zj)
			cg.gBz[j] += dzPre
			row := j * inDim
			for k := 0; k < activeIn; k++ {
				cg.gWz[row+k] += dzPre * u[k]
				duTotal[k] += dzPre * g.Wz[row+k]
			}
			ops += int64(activeIn*4 + 8)
		}

		for j := 0; j < H; j++ {
			cv := candVal[j]
			dp := dCand[j] * (1.0 - cv*cv)
			cg.candGBi[j] += dp
			ops += 4
			cbase := j * inDim
			for _, i := range candCols[j] {
				idx := cbase + i
				v := u[i]
				switch g.Cand.Degree[idx] {
				case 1:
					cg.candGA[idx] += dp * v
					duTotal[i] += dp * g.Cand.A[idx]
					ops += 4
				case 2:
					cg.candGA[idx] += dp * v
					cg.candGB[idx] += dp * (1.5*v*v - 0.5)
					duTotal[i] += dp * (g.Cand.A[idx] + 3*g.Cand.B[idx]*v)
					ops += 11
				case 3:
					v2 := v * v
					cg.candGA[idx] += dp * v
					cg.candGB[idx] += dp * (1.5*v2 - 0.5)
					cg.candGC[idx] += dp * (2.5*v2*v - 1.5*v)
					duTotal[i] += dp * (g.Cand.A[idx] + 3*g.Cand.B[idx]*v + g.Cand.C[idx]*(7.5*v2-1.5))
					ops += 20
				}
			}
		}

		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		cg.touched[tok] = true
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			y := u[d]
			cg.gEmbed[ebase+d] += duTotal[d] * (1.0 - y*y)
			ops += 4
		}
		for j := 0; j < H; j++ {
			dhNext[j] = dhPrev[j] + duTotal[g.EmbedDim+j]
		}
		ops += int64(H)
	}

	cg.loss = totalLoss
	cg.ops = ops
}

// ComputeChunkGradients runs exact BPTT on a single chunk.
func (g *PolyGRU) ComputeChunkGradients(chunk []int) (float64, int64, error) {
	return g.ComputeBatchChunkGradients([][]int{chunk})
}

// ComputeBatchChunkGradients runs exact truncated BPTT across mini-batch chunks
// concurrently using pre-allocated worker scratch pools and reduces in strict
// deterministic order 0..B-1.
func (g *PolyGRU) ComputeBatchChunkGradients(chunks [][]int) (float64, int64, error) {
	if len(chunks) == 0 {
		return 0, 0, fmt.Errorf("empty chunk batch")
	}
	g.Cand.ZeroGrads()
	g.Out.ZeroGrads()
	clear(g.gEmbed)
	clear(g.touched)
	clear(g.gWz)
	clear(g.gBz)

	B := len(chunks)
	maxT := 1
	for _, ch := range chunks {
		if len(ch)-1 > maxT {
			maxT = len(ch) - 1
		}
	}
	g.ensureWorkers(B, maxT)
	invB := 1.0 / float64(B)

	if B == 1 {
		g.computeChunkInto(g.workers[0], chunks[0], 1.0)
	} else {
		var wg sync.WaitGroup
		wg.Add(B)
		for b := 0; b < B; b++ {
			go func(idx int) {
				defer wg.Done()
				g.computeChunkInto(g.workers[idx], chunks[idx], invB)
			}(b)
		}
		wg.Wait()
	}

	// Deterministic reduction in index order 0..B-1.
	totalLoss := 0.0
	var totalOps int64
	for b := 0; b < B; b++ {
		r := g.workers[b]
		totalOps += r.ops
		if r.err != nil {
			return 0, totalOps, r.err
		}
		totalLoss += r.loss
		for i := range g.gEmbed {
			g.gEmbed[i] += r.gEmbed[i]
		}
		for tok, ok := range r.touched {
			if ok {
				g.touched[tok] = true
			}
		}
		for i := range g.gWz {
			g.gWz[i] += r.gWz[i]
		}
		for j := range g.gBz {
			g.gBz[j] += r.gBz[j]
		}
		g.Cand.AddGrads(r.candGA, r.candGB, r.candGC, r.candGBi)
		g.Out.AddGrads(r.outGA, r.outGB, r.outGC, r.outGBi)
	}
	return totalLoss, totalOps, nil
}

func (g *PolyGRU) applyAdam(lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	var ops int64
	ops += g.Cand.ApplyAdam(lr)
	ops += g.Out.ApplyAdam(lr)

	H := g.ActiveHidden
	inDim := g.EmbedDim + g.HiddenDim
	activeIn := g.EmbedDim + H
	for j := 0; j < H; j++ {
		g.tBz[j]++
		gb := g.gBz[j]
		g.mBz[j] = beta1*g.mBz[j] + (1-beta1)*gb
		g.vBz[j] = beta2*g.vBz[j] + (1-beta2)*gb*gb
		mh := g.mBz[j] / (1 - math.Pow(beta1, float64(g.tBz[j])))
		vh := g.vBz[j] / (1 - math.Pow(beta2, float64(g.tBz[j])))
		g.Bz[j] -= lr * mh / (math.Sqrt(vh) + eps)
		ops += 10

		row := j * inDim
		for k := 0; k < activeIn; k++ {
			idx := row + k
			g.tWz[idx]++
			gi := g.gWz[idx]
			g.mWz[idx] = beta1*g.mWz[idx] + (1-beta1)*gi
			g.vWz[idx] = beta2*g.vWz[idx] + (1-beta2)*gi*gi
			mhw := g.mWz[idx] / (1 - math.Pow(beta1, float64(g.tWz[idx])))
			vhw := g.vWz[idx] / (1 - math.Pow(beta2, float64(g.tWz[idx])))
			g.Wz[idx] -= lr * mhw / (math.Sqrt(vhw) + eps)
			ops += 10
		}
	}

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

	// Calculate progressive hidden-unit growth per evolution checkpoint if starting smaller than HiddenDim.
	growPerPass := 0
	if len(evolveFracs) > 0 && g.ActiveHidden < g.HiddenDim {
		rem := g.HiddenDim - g.ActiveHidden
		growPerPass = (rem + len(evolveFracs) - 1) / len(evolveFracs)
	}

	maxStart := len(trainIDs) - chunkLen - 1
	const batchChunks = 8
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
			// 1. Demote linear edges / prune redundant edges via BPTT-scored Gauss-Newton.
			evs := g.Evolve(valIDs, ecfg)
			allEvents = append(allEvents, evs...)

			// 2. Function-preserving progressive hidden-unit growth when under capacity.
			if growPerPass > 0 && g.ActiveHidden < g.HiddenDim {
				added := g.GrowHidden(growPerPass)
				if added > 0 {
					allEvents = append(allEvents, substrate.Event{
						Kind:   "grow_hidden",
						Edge:   g.ActiveHidden,
						Reason: "function-preserving progressive hidden-unit growth",
					})
				}
			}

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

// Evolve runs one O(1) BPTT-scored 2nd-order Gauss-Newton pass over valIDs
// to demote linear edges (deg 2->1, 3->2), optionally prune redundant edges
// (guarding tokens absent from valIDs), and reallocate capacity using signed
// gradient sums without self-lobotomizing just-pruned edges.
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

	// Guard #1: count target token appearances in valIDs so absent tokens are never pruned.
	tokSeen := make([]int, g.VocabSize)
	for t := 1; t < len(valIDs); t++ {
		if valIDs[t] >= 0 && valIDs[t] < g.VocabSize {
			tokSeen[valIDs[t]]++
		}
	}

	layers := []*substrate.PolyLayer{g.Cand, g.Out}
	edgeDelta := make([][]float64, 2)
	demoteDelta := make([][]float64, 2)
	expandSigned := make([][]float64, 2)
	promSigned := make([][]float64, 2)
	for li, l := range layers {
		edgeDelta[li] = make([]float64, len(l.Degree))
		demoteDelta[li] = make([]float64, len(l.Degree))
		expandSigned[li] = make([]float64, len(l.Degree))
		promSigned[li] = make([]float64, len(l.Degree))
	}

	// Single BPTT forward+backward pass over valIDs for true recurrent Cand & Out saliency.
	T := len(valIDs) - 1
	invT := 1.0 / float64(T)
	H := g.ActiveHidden
	inDim := g.EmbedDim + g.HiddenDim
	activeIn := g.EmbedDim + H
	V := g.VocabSize
	candCols := g.Cand.ActiveCols()
	outCols := g.Out.ActiveCols()

	uCache := make([][]float64, T)
	zCache := make([][]float64, T)
	candCache := make([][]float64, T)
	hCache := make([][]float64, T+1)
	logitsCache := make([][]float64, T)
	hCache[0] = make([]float64, H)

	for t := 0; t < T; t++ {
		tok := valIDs[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		u := make([]float64, activeIn)
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			u[d] = math.Tanh(g.Embed[ebase+d])
		}
		copy(u[g.EmbedDim:], hCache[t])
		uCache[t] = u

		cv := make([]float64, H)
		z := make([]float64, H)
		hNext := make([]float64, H)
		for j := 0; j < H; j++ {
			csum := g.Cand.Bias[j]
			cbase := j * inDim
			for _, i := range candCols[j] {
				val, eops := evalPolyEdge(g.Cand, cbase+i, u[i])
				csum += val
				g.Compute.EvolveOps += eops
			}
			cv[j] = math.Tanh(csum)
			zsum := g.Bz[j]
			row := j * inDim
			for k := 0; k < activeIn; k++ {
				zsum += g.Wz[row+k] * u[k]
			}
			z[j] = sigmoid(zsum)
			hNext[j] = (1.0-z[j])*hCache[t][j] + z[j]*cv[j]
		}
		candCache[t] = cv
		zCache[t] = z
		hCache[t+1] = hNext

		logits := make([]float64, V)
		for o := 0; o < V; o++ {
			sum := g.Out.Bias[o]
			base := o * g.HiddenDim
			for _, i := range outCols[o] {
				val, eops := evalPolyEdge(g.Out, base+i, hNext[i])
				sum += val
				g.Compute.EvolveOps += eops
			}
			logits[o] = sum
		}
		logitsCache[t] = logits
		g.Compute.EvolveOps += int64(H*activeIn*2 + H*22)
	}

	// BPTT backward pass propagating dhNext & hhNext across time.
	dhNext := make([]float64, H)
	hhNext := make([]float64, H)
	dhOut := make([]float64, H)
	hhOut := make([]float64, H)
	duH := make([]float64, H)
	huH := make([]float64, H)

	for t := T - 1; t >= 0; t-- {
		g.Compute.EvolveOps += softmaxProbs(logitsCache[t], g.probs)
		clear(dhOut)
		clear(hhOut)
		hCur := hCache[t+1]
		target := valIDs[t+1]

		for o := 0; o < V; o++ {
			p := g.probs[o]
			dp := p
			if o == target {
				dp -= 1.0
			}
			hp := p * (1.0 - p)
			base := o * g.HiddenDim
			for i := 0; i < H; i++ {
				idx := base + i
				deg := g.Out.Degree[idx]
				v := hCur[i]
				if deg == 0 {
					expandSigned[1][idx] += dp * v * invT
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
				edgeDelta[1][idx] += (dp*dz + 0.5*hp*dz*dz) * invT
				if deg >= 2 {
					dzt := -top
					demoteDelta[1][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invT
				}
				if deg < g.Out.MaxDegree {
					if deg == 1 {
						promSigned[1][idx] += dp * (1.5*v*v - 0.5) * invT
					} else if deg == 2 {
						promSigned[1][idx] += dp * (2.5*v*v*v - 1.5*v) * invT
					}
				}
				dhOut[i] += dp * deriv
				hhOut[i] += hp * deriv * deriv
			}
		}

		clear(duH)
		clear(huH)
		u := uCache[t]
		for j := 0; j < H; j++ {
			dh := dhOut[j] + dhNext[j]
			hh := hhOut[j] + hhNext[j]
			zj := zCache[t][j]
			tp := 1.0 - candCache[t][j]*candCache[t][j]
			dp := dh * zj * tp
			hp := hh * zj * zj * tp * tp

			cbase := j * inDim
			for i := 0; i < activeIn; i++ {
				idx := cbase + i
				deg := g.Cand.Degree[idx]
				v := u[i]
				if deg == 0 {
					expandSigned[0][idx] += dp * v * invT
					continue
				}
				var val, deriv, top float64
				switch deg {
				case 1:
					val = g.Cand.A[idx] * v
					deriv = g.Cand.A[idx]
				case 2:
					top = g.Cand.B[idx] * (1.5*v*v - 0.5)
					val = g.Cand.A[idx]*v + top
					deriv = g.Cand.A[idx] + 3*g.Cand.B[idx]*v
				case 3:
					v2 := v * v
					top = g.Cand.C[idx] * (2.5*v2*v - 1.5*v)
					val = g.Cand.A[idx]*v + g.Cand.B[idx]*(1.5*v2-0.5) + top
					deriv = g.Cand.A[idx] + 3*g.Cand.B[idx]*v + g.Cand.C[idx]*(7.5*v2-1.5)
				}
				dz := -val
				edgeDelta[0][idx] += (dp*dz + 0.5*hp*dz*dz) * invT
				if deg >= 2 {
					dzt := -top
					demoteDelta[0][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invT
				}
				if deg < g.Cand.MaxDegree {
					if deg == 1 {
						promSigned[0][idx] += dp * (1.5*v*v - 0.5) * invT
					} else if deg == 2 {
						promSigned[0][idx] += dp * (2.5*v*v*v - 1.5*v) * invT
					}
				}
				if i >= g.EmbedDim {
					hj := i - g.EmbedDim
					duH[hj] += dp * deriv
					huH[hj] += hp * deriv * deriv
				}
			}

			// Carry (1 - z_j) directly to h_{t-1}.
			omz := 1.0 - zj
			duH[j] += dh * omz
			huH[j] += hh * omz * omz
		}
		copy(dhNext, duH)
		copy(hhNext, huH)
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

	// 1. Adaptive degree demotion (3->2, 2->1) first: saves FLOPs without disconnecting pathways!
	demoted := 0
	if g.EdgeKind == substrate.EdgeAdaptive {
		demCands := make([]cand, 0)
		for li, l := range layers {
			for idx, deg := range l.Degree {
				if deg < 2 {
					continue
				}
				if li == 1 && tokSeen[idx/l.InDim] == 0 {
					continue // Guard #1: never demote absent vocab tokens
				}
				demCands = append(demCands, cand{li: li, idx: idx, score: demoteDelta[li][idx]})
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

	// 2. Conservative pruning of truly redundant edges (guarding absent vocab tokens).
	justPruned := make(map[int64]bool)
	pruneCands := make([]cand, 0, activeTotal)
	for li, l := range layers {
		cols := l.ActiveCols()
		for o := 0; o < l.OutDim; o++ {
			if len(cols[o]) <= 1 {
				continue
			}
			if li == 1 && tokSeen[o] == 0 {
				continue // Guard #1: never prune absent vocab tokens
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
						justPruned[int64(c.li)<<32|int64(c.idx)] = true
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

	// 3. Reallocation using SIGNED gradient magnitudes |sum_t g|, excluding justPruned,
	// and capping cubic promotions to at most 25% of freed budget so demotion still saves FLOPs.
	if cfg.Reallocate && (pruned+demoted) > 0 {
		type expCand struct {
			promote bool
			li      int
			idx     int
			mag     float64
		}
		exp := make([]expCand, 0)
		for li, l := range layers {
			for o := 0; o < l.OutDim; o++ {
				if li == 0 && o >= H {
					continue // dormant hidden unit
				}
				maxCol := activeIn
				if li == 1 {
					maxCol = H
				}
				base := o * l.InDim
				for i := 0; i < maxCol; i++ {
					idx := base + i
					deg := l.Degree[idx]
					if deg == 0 {
						if justPruned[int64(li)<<32|int64(idx)] {
							continue // Guard #2a: never regrow just-pruned edges
						}
						mag := math.Abs(expandSigned[li][idx])
						if mag > 0 {
							exp = append(exp, expCand{promote: false, li: li, idx: idx, mag: mag})
						}
					} else if g.EdgeKind == substrate.EdgeAdaptive && deg < l.MaxDegree {
						mag := math.Abs(promSigned[li][idx])
						if mag > 0 {
							exp = append(exp, expCand{promote: true, li: li, idx: idx, mag: mag})
						}
					}
				}
			}
		}
		sort.Slice(exp, func(i, j int) bool { return exp[i].mag > exp[j].mag })
		budget := (pruned + demoted) / 4
		if budget > len(exp) {
			budget = len(exp)
		}
		initDeg := substrate.DefaultInitDegree(g.EdgeKind)
		for _, c := range exp[:budget] {
			l := layers[c.li]
			if c.promote && l.Degree[c.idx] > 0 && l.Degree[c.idx] < l.MaxDegree {
				l.Degree[c.idx]++
				if l.Degree[c.idx] == 2 {
					l.B[c.idx] = 0
					l.ResetEdgeDegreeAdam(c.idx, 2)
				} else {
					l.C[c.idx] = 0
					l.ResetEdgeDegreeAdam(c.idx, 3)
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
	H := g.ActiveHidden
	activeWz := H * (g.EmbedDim + H)
	candParams := H // active cand biases
	for o := 0; o < H; o++ {
		base := o * g.Cand.InDim
		for _, i := range g.Cand.ActiveCols()[o] {
			candParams += int(g.Cand.Degree[base+i])
		}
	}
	return len(g.Embed) + activeWz + H + candParams + g.Out.Parameters()
}

func (g *PolyGRU) DegreeHistogram() [4]int {
	var h [4]int
	H := g.ActiveHidden
	activeIn := g.EmbedDim + H
	for o := 0; o < H; o++ {
		base := o * g.Cand.InDim
		for i := 0; i < activeIn; i++ {
			d := g.Cand.Degree[base+i]
			if d > 3 {
				d = 3
			}
			h[d]++
		}
	}
	for o := 0; o < g.Out.OutDim; o++ {
		base := o * g.Out.InDim
		for i := 0; i < H; i++ {
			d := g.Out.Degree[base+i]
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
	ActiveHidden int
	Embed        []float64
	Wz           []float64
	Bz           []float64
	Cand         substrate.LayerSnapshot
	Out          substrate.LayerSnapshot
}

func (g *PolyGRU) Snapshot() PolyGRUSnapshot {
	emb := append([]float64(nil), g.Embed...)
	wz := append([]float64(nil), g.Wz...)
	bz := append([]float64(nil), g.Bz...)
	return PolyGRUSnapshot{
		ActiveHidden: g.ActiveHidden,
		Embed:        emb,
		Wz:           wz,
		Bz:           bz,
		Cand:         g.Cand.Snapshot(),
		Out:          g.Out.Snapshot(),
	}
}

func (g *PolyGRU) Restore(s PolyGRUSnapshot) {
	g.ActiveHidden = s.ActiveHidden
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
