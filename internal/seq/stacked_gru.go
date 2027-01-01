package seq

import (
	"fmt"
	"math"
	"sort"
	"sync"

	"unnamed/internal/substrate"
)

// GRUCell holds one gated orthogonal-Legendre recurrent layer (InDim+H -> H).
type GRUCell struct {
	InDim  int                  `json:"in_dim"` // external input dim (EmbedDim for L0, HiddenDim for L1+)
	H      int                  `json:"h"`      // max hidden dim
	Wz     []float64            `json:"wz"`     // [H * (InDim+H)]
	Bz     []float64            `json:"bz"`     // [H]
	Cand   *substrate.PolyLayer `json:"cand"`   // (InDim+H) -> H with tanh

	gWz, mWz, vWz []float64
	tWz           []int
	gBz, mBz, vBz []float64
	tBz           []int
}

func newGRUCell(inDim, hiddenDim, initHidden int, isFirst bool, kind substrate.EdgeKind, r *substrate.RNG) *GRUCell {
	totalIn := inDim + hiddenDim
	wzN := hiddenDim * totalIn
	wz := make([]float64, wzN)
	activeExt := inDim
	if !isFirst {
		activeExt = initHidden
	}
	activeIn := activeExt + initHidden
	scale := 0.5 / math.Sqrt(float64(activeIn))
	for j := 0; j < initHidden; j++ {
		row := j * totalIn
		for k := 0; k < activeExt; k++ {
			wz[row+k] = (r.Float64()*2 - 1) * scale
		}
		for k := 0; k < initHidden; k++ {
			wz[row+inDim+k] = (r.Float64()*2 - 1) * scale
		}
	}
	cand := substrate.NewPolyLayer(totalIn, hiddenDim, kind, true, r)
	if initHidden < hiddenDim {
		for o := 0; o < hiddenDim; o++ {
			base := o * totalIn
			for i := 0; i < totalIn; i++ {
				extInactive := !isFirst && i < inDim && i >= initHidden
				recInactive := i >= inDim+initHidden
				if o >= initHidden || extInactive || recInactive {
					idx := base + i
					cand.Degree[idx] = 0
					cand.A[idx], cand.B[idx], cand.C[idx] = 0, 0, 0
				}
			}
		}
		cand.RebuildIndex()
	}
	return &GRUCell{
		InDim: inDim,
		H:     hiddenDim,
		Wz:    wz,
		Bz:    make([]float64, hiddenDim),
		Cand:  cand,
		gWz:   make([]float64, wzN),
		mWz:   make([]float64, wzN),
		vWz:   make([]float64, wzN),
		tWz:   make([]int, wzN),
		gBz:   make([]float64, hiddenDim),
		mBz:   make([]float64, hiddenDim),
		vBz:   make([]float64, hiddenDim),
		tBz:   make([]int, hiddenDim),
	}
}

// StackedPolyGRU is a 2-layer stacked gated orthogonal-Legendre recurrent LM
// with a bounded residual highway h_out = 0.5*(h0_t + h1_t) in (-1, 1).
type StackedPolyGRU struct {
	VocabSize    int                    `json:"vocab_size"`
	EmbedDim     int                    `json:"embed_dim"`
	HiddenDim    int                    `json:"hidden_dim"`
	ActiveHidden int                    `json:"active_hidden"`
	EdgeKind     substrate.EdgeKind     `json:"edge_kind"`
	Embed        []float64              `json:"embed"`
	L0           *GRUCell               `json:"l0"` // (EmbedDim + H) -> H
	L1           *GRUCell               `json:"l1"` // (H + H) -> H
	Out          *substrate.PolyLayer   `json:"out"`
	Compute      substrate.ComputeStats `json:"compute"`

	gEmbed, mEmbed, vEmbed []float64
	tEmbed                 []int
	touched                []bool

	h0Buf   []float64
	h1Buf   []float64
	u0Buf   []float64
	u1Buf   []float64
	hOutBuf []float64
	probs   []float64
	workers []*stackedWorker
	rng     *substrate.RNG
}

func NewStackedPolyGRU(vocabSize, embedDim, hiddenDim, initHidden int, kind substrate.EdgeKind, seed int64) (*StackedPolyGRU, error) {
	if vocabSize < 2 || embedDim < 1 || hiddenDim < 1 {
		return nil, fmt.Errorf("invalid StackedPolyGRU dimensions: V=%d D=%d H=%d", vocabSize, embedDim, hiddenDim)
	}
	if initHidden <= 0 || initHidden > hiddenDim {
		initHidden = hiddenDim
	}
	if kind == "" {
		kind = substrate.EdgeAdaptive
	}
	r := substrate.NewRNG(seed)
	embN := vocabSize * embedDim
	embed := make([]float64, embN)
	embScale := 0.5 / math.Sqrt(float64(embedDim))
	for i := range embed {
		embed[i] = (r.Float64()*2 - 1) * embScale
	}

	l0 := newGRUCell(embedDim, hiddenDim, initHidden, true, kind, r)
	l1 := newGRUCell(hiddenDim, hiddenDim, initHidden, false, kind, r)
	out := substrate.NewPolyLayer(hiddenDim, vocabSize, kind, false, r)
	if initHidden < hiddenDim {
		for o := 0; o < vocabSize; o++ {
			base := o * hiddenDim
			for i := initHidden; i < hiddenDim; i++ {
				idx := base + i
				out.Degree[idx] = 0
				out.A[idx], out.B[idx], out.C[idx] = 0, 0, 0
			}
		}
		out.RebuildIndex()
	}

	return &StackedPolyGRU{
		VocabSize:    vocabSize,
		EmbedDim:     embedDim,
		HiddenDim:    hiddenDim,
		ActiveHidden: initHidden,
		EdgeKind:     kind,
		Embed:        embed,
		L0:           l0,
		L1:           l1,
		Out:          out,
		gEmbed:       make([]float64, embN),
		mEmbed:       make([]float64, embN),
		vEmbed:       make([]float64, embN),
		tEmbed:       make([]int, embN),
		touched:      make([]bool, vocabSize),
		h0Buf:        make([]float64, hiddenDim),
		h1Buf:        make([]float64, hiddenDim),
		u0Buf:        make([]float64, embedDim+hiddenDim),
		u1Buf:        make([]float64, hiddenDim+hiddenDim),
		hOutBuf:      make([]float64, hiddenDim),
		probs:        make([]float64, vocabSize),
		rng:          r,
	}, nil
}

// GrowHidden activates addUnits dormant hidden units in BOTH L0 and L1 in a
// strictly function-preserving manner (zero outgoing weights into Out and
// existing hidden units).
func (g *StackedPolyGRU) GrowHidden(addUnits int) int {
	if addUnits <= 0 || g.ActiveHidden >= g.HiddenDim {
		return 0
	}
	oldH := g.ActiveHidden
	newH := oldH + addUnits
	if newH > g.HiddenDim {
		newH = g.HiddenDim
	}
	initDeg := substrate.DefaultInitDegree(g.EdgeKind)

	growCell := func(c *GRUCell, isFirst bool) {
		totalIn := c.InDim + c.H
		extLimit := c.InDim
		if !isFirst {
			extLimit = newH
		}
		scale := 1.0 / math.Sqrt(float64(extLimit+newH))

		// Incoming weights for new units j in [oldH..newH-1]: random init.
		for j := oldH; j < newH; j++ {
			c.Bz[j] = 0
			c.mBz[j], c.vBz[j], c.tBz[j] = 0, 0, 0
			c.Cand.Bias[j] = 0
			c.Cand.ResetBiasAdam(j)

			row := j * totalIn
			for k := 0; k < extLimit; k++ {
				idx := row + k
				c.Wz[idx] = (g.rng.Float64()*2 - 1) * 0.5 * scale
				c.mWz[idx], c.vWz[idx], c.tWz[idx] = 0, 0, 0
				c.Cand.Degree[idx] = initDeg
				c.Cand.A[idx] = (g.rng.Float64()*2 - 1) * 0.6 * scale
				if initDeg >= 2 {
					c.Cand.B[idx] = (g.rng.Float64()*2 - 1) * 0.12 * scale
				} else {
					c.Cand.B[idx] = 0
				}
				c.Cand.C[idx] = 0
				c.Cand.ResetEdgeAdam(idx)
			}
			for k := 0; k < newH; k++ {
				idx := row + c.InDim + k
				c.Wz[idx] = (g.rng.Float64()*2 - 1) * 0.5 * scale
				c.mWz[idx], c.vWz[idx], c.tWz[idx] = 0, 0, 0
				c.Cand.Degree[idx] = initDeg
				c.Cand.A[idx] = (g.rng.Float64()*2 - 1) * 0.6 * scale
				if initDeg >= 2 {
					c.Cand.B[idx] = (g.rng.Float64()*2 - 1) * 0.12 * scale
				} else {
					c.Cand.B[idx] = 0
				}
				c.Cand.C[idx] = 0
				c.Cand.ResetEdgeAdam(idx)
			}
		}

		// Outgoing columns from new units into existing units [0..oldH-1]: exact ZERO.
		for j := 0; j < oldH; j++ {
			row := j * totalIn
			if !isFirst {
				for k := oldH; k < newH; k++ {
					idx := row + k
					c.Wz[idx] = 0
					c.mWz[idx], c.vWz[idx], c.tWz[idx] = 0, 0, 0
					c.Cand.Degree[idx] = initDeg
					c.Cand.A[idx], c.Cand.B[idx], c.Cand.C[idx] = 0, 0, 0
					c.Cand.ResetEdgeAdam(idx)
				}
			}
			for k := oldH; k < newH; k++ {
				idx := row + c.InDim + k
				c.Wz[idx] = 0
				c.mWz[idx], c.vWz[idx], c.tWz[idx] = 0, 0, 0
				c.Cand.Degree[idx] = initDeg
				c.Cand.A[idx], c.Cand.B[idx], c.Cand.C[idx] = 0, 0, 0
				c.Cand.ResetEdgeAdam(idx)
			}
		}
		c.Cand.RebuildIndex()
	}

	growCell(g.L0, true)
	growCell(g.L1, false)

	// Zero-initialize outgoing edges into Out from new units.
	for o := 0; o < g.VocabSize; o++ {
		base := o * g.HiddenDim
		for j := oldH; j < newH; j++ {
			idx := base + j
			g.Out.Degree[idx] = initDeg
			g.Out.A[idx], g.Out.B[idx], g.Out.C[idx] = 0, 0, 0
			g.Out.ResetEdgeAdam(idx)
		}
	}
	g.Out.RebuildIndex()
	g.ActiveHidden = newH
	return newH - oldH
}

// computeLegendreBasis fills p2[i]=P2(v[i]) and p3[i]=P3(v[i]) once per source
// node so edge loops never recompute polynomials per edge.
func computeLegendreBasis(v, p2, p3 []float64, maxDeg uint8) int64 {
	if maxDeg < 2 {
		return 0
	}
	if maxDeg == 2 {
		for i, x := range v {
			p2[i] = 1.5*x*x - 0.5
		}
		return int64(len(v) * 4)
	}
	for i, x := range v {
		x2 := x * x
		p2[i] = 1.5*x2 - 0.5
		p3[i] = x * (2.5*x2 - 1.5)
	}
	return int64(len(v) * 8)
}

// evalHoistedEdge evaluates an active edge using precomputed source-node basis
// values p2 and p3. Cost is strictly 2*degree FLOPs per edge.
func evalHoistedEdge(l *substrate.PolyLayer, idx int, v, p2, p3 float64) (float64, int64) {
	switch l.Degree[idx] {
	case 1:
		return l.A[idx] * v, 2
	case 2:
		return l.A[idx]*v + l.B[idx]*p2, 4
	case 3:
		return l.A[idx]*v + l.B[idx]*p2 + l.C[idx]*p3, 6
	default:
		return 0, 0
	}
}

func (g *StackedPolyGRU) stepForward(tok int, h0, h1 []float64) ([]float64, int64) {
	if tok < 0 || tok >= g.VocabSize {
		tok = 0
	}
	var ops int64
	H := g.ActiveHidden
	ebase := tok * g.EmbedDim
	for d := 0; d < g.EmbedDim; d++ {
		g.u0Buf[d] = math.Tanh(g.Embed[ebase+d])
		ops += 10
	}
	copy(g.u0Buf[g.EmbedDim:g.EmbedDim+H], h0[:H])

	// Hoist source-node basis for Layer 0 inputs.
	in0 := g.L0.InDim + g.L0.H
	u0Slice := g.u0Buf[:g.EmbedDim+H]
	p20 := make([]float64, len(u0Slice))
	p30 := make([]float64, len(u0Slice))
	ops += computeLegendreBasis(u0Slice, p20, p30, g.L0.Cand.MaxDegree)

	// Layer 0
	cols0 := g.L0.Cand.ActiveCols()
	for j := 0; j < H; j++ {
		csum := g.L0.Cand.Bias[j]
		cbase := j * in0
		for _, i := range cols0[j] {
			val, eops := evalHoistedEdge(g.L0.Cand, cbase+i, u0Slice[i], p20[i], p30[i])
			csum += val
			ops += eops
		}
		cv := math.Tanh(csum)
		ops += 10

		zsum := g.L0.Bz[j]
		row := j * in0
		for k := 0; k < g.EmbedDim+H; k++ {
			zsum += g.L0.Wz[row+k] * u0Slice[k]
		}
		ops += int64((g.EmbedDim + H) * 2)
		z := sigmoid(zsum)
		h0[j] = (1.0-z)*h0[j] + z*cv
		ops += 12
	}

	// Layer 1 takes [h0[:H], h1[:H]]
	copy(g.u1Buf[:H], h0[:H])
	copy(g.u1Buf[g.HiddenDim:g.HiddenDim+H], h1[:H])
	in1 := g.L1.InDim + g.L1.H
	p21h0 := make([]float64, H)
	p31h0 := make([]float64, H)
	p21h1 := make([]float64, H)
	p31h1 := make([]float64, H)
	ops += computeLegendreBasis(h0[:H], p21h0, p31h0, g.L1.Cand.MaxDegree)
	ops += computeLegendreBasis(h1[:H], p21h1, p31h1, g.L1.Cand.MaxDegree)

	cols1 := g.L1.Cand.ActiveCols()
	for j := 0; j < H; j++ {
		csum := g.L1.Cand.Bias[j]
		cbase := j * in1
		for _, i := range cols1[j] {
			var p2v, p3v float64
			if i < g.HiddenDim {
				p2v, p3v = p21h0[i], p31h0[i]
			} else {
				hi := i - g.HiddenDim
				p2v, p3v = p21h1[hi], p31h1[hi]
			}
			val, eops := evalHoistedEdge(g.L1.Cand, cbase+i, g.u1Buf[i], p2v, p3v)
			csum += val
			ops += eops
		}
		cv := math.Tanh(csum)
		ops += 10

		zsum := g.L1.Bz[j]
		row := j * in1
		for k := 0; k < H; k++ {
			zsum += g.L1.Wz[row+k]*g.u1Buf[k] + g.L1.Wz[row+g.HiddenDim+k]*g.u1Buf[g.HiddenDim+k]
		}
		ops += int64(H * 4)
		z := sigmoid(zsum)
		h1[j] = (1.0-z)*h1[j] + z*cv
		ops += 12
	}

	// Bounded residual highway: h_out = 0.5*(h0 + h1) in (-1, 1).
	for j := 0; j < H; j++ {
		g.hOutBuf[j] = 0.5 * (h0[j] + h1[j])
	}
	ops += int64(H * 2)

	p2o := make([]float64, H)
	p3o := make([]float64, H)
	ops += computeLegendreBasis(g.hOutBuf[:H], p2o, p3o, g.Out.MaxDegree)

	outCols := g.Out.ActiveCols()
	logits := make([]float64, g.VocabSize)
	for o := 0; o < g.VocabSize; o++ {
		sum := g.Out.Bias[o]
		base := o * g.HiddenDim
		for _, i := range outCols[o] {
			val, eops := evalHoistedEdge(g.Out, base+i, g.hOutBuf[i], p2o[i], p3o[i])
			sum += val
			ops += eops
		}
		logits[o] = sum
	}
	return logits, ops
}

func (g *StackedPolyGRU) Evaluate(ids []int) (ce, bpc, acc float64, ops int64) {
	if len(ids) < 2 {
		return math.Inf(1), math.Inf(1), 0, 0
	}
	clear(g.h0Buf)
	clear(g.h1Buf)
	correct := 0
	n := len(ids) - 1
	for t := 0; t < n; t++ {
		logits, fops := g.stepForward(ids[t], g.h0Buf, g.h1Buf)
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

type stackedWorker struct {
	loss    float64
	ops     int64
	err     error
	gEmbed  []float64
	touched []bool
	l0GWz   []float64
	l0GBz   []float64
	l0GA    []float64
	l0GB    []float64
	l0GC    []float64
	l0GBi   []float64
	l1GWz   []float64
	l1GBz   []float64
	l1GA    []float64
	l1GB    []float64
	l1GC    []float64
	l1GBi   []float64
	outGA   []float64
	outGB   []float64
	outGC   []float64
	outGBi  []float64

	// Flat reusable caches.
	u0Flat     []float64
	z0Flat     []float64
	c0Flat     []float64
	h0Flat     []float64
	u1Flat     []float64
	z1Flat     []float64
	c1Flat     []float64
	h1Flat     []float64
	hOutFlat   []float64
	logitsFlat []float64
	// Hoisted source-node Legendre basis caches & node-factored gradients.
	p2u0Flat []float64
	p3u0Flat []float64
	p2u1Flat []float64
	p3u1Flat []float64
	p2hoFlat []float64
	p3hoFlat []float64
	dP1      []float64
	dP2      []float64
	dP3      []float64
	probs    []float64
	dh0Next  []float64
	dh1Next  []float64
	dhOut    []float64
	dCand    []float64
	du0      []float64
	du1      []float64
	dhPrev   []float64
}

func (g *StackedPolyGRU) ensureWorkers(n, T int) {
	H := g.HiddenDim
	V := g.VocabSize
	in0 := g.L0.InDim + H
	in1 := g.L1.InDim + H
	maxNode := in0
	if in1 > maxNode {
		maxNode = in1
	}
	for len(g.workers) < n {
		g.workers = append(g.workers, &stackedWorker{
			gEmbed:  make([]float64, len(g.Embed)),
			touched: make([]bool, V),
			l0GWz:   make([]float64, len(g.L0.Wz)),
			l0GBz:   make([]float64, H),
			l0GA:    make([]float64, len(g.L0.Cand.A)),
			l0GB:    make([]float64, len(g.L0.Cand.B)),
			l0GC:    make([]float64, len(g.L0.Cand.C)),
			l0GBi:   make([]float64, H),
			l1GWz:   make([]float64, len(g.L1.Wz)),
			l1GBz:   make([]float64, H),
			l1GA:    make([]float64, len(g.L1.Cand.A)),
			l1GB:    make([]float64, len(g.L1.Cand.B)),
			l1GC:    make([]float64, len(g.L1.Cand.C)),
			l1GBi:   make([]float64, H),
			outGA:   make([]float64, len(g.Out.A)),
			outGB:   make([]float64, len(g.Out.B)),
			outGC:   make([]float64, len(g.Out.C)),
			outGBi:  make([]float64, V),
			dP1:     make([]float64, maxNode),
			dP2:     make([]float64, maxNode),
			dP3:     make([]float64, maxNode),
			probs:   make([]float64, V),
			dh0Next: make([]float64, H),
			dh1Next: make([]float64, H),
			dhOut:   make([]float64, H),
			dCand:   make([]float64, H),
			du0:     make([]float64, in0),
			du1:     make([]float64, in1),
			dhPrev:  make([]float64, H),
		})
	}
	for i := 0; i < n; i++ {
		w := g.workers[i]
		if cap(w.u0Flat) < T*in0 {
			w.u0Flat = make([]float64, T*in0)
			w.p2u0Flat = make([]float64, T*in0)
			w.p3u0Flat = make([]float64, T*in0)
		}
		if cap(w.z0Flat) < T*H {
			w.z0Flat = make([]float64, T*H)
		}
		if cap(w.c0Flat) < T*H {
			w.c0Flat = make([]float64, T*H)
		}
		if cap(w.h0Flat) < (T+1)*H {
			w.h0Flat = make([]float64, (T+1)*H)
		}
		if cap(w.u1Flat) < T*in1 {
			w.u1Flat = make([]float64, T*in1)
			w.p2u1Flat = make([]float64, T*in1)
			w.p3u1Flat = make([]float64, T*in1)
		}
		if cap(w.z1Flat) < T*H {
			w.z1Flat = make([]float64, T*H)
		}
		if cap(w.c1Flat) < T*H {
			w.c1Flat = make([]float64, T*H)
		}
		if cap(w.h1Flat) < (T+1)*H {
			w.h1Flat = make([]float64, (T+1)*H)
		}
		if cap(w.hOutFlat) < T*H {
			w.hOutFlat = make([]float64, T*H)
			w.p2hoFlat = make([]float64, T*H)
			w.p3hoFlat = make([]float64, T*H)
		}
		if cap(w.logitsFlat) < T*V {
			w.logitsFlat = make([]float64, T*V)
		}
	}
}

func (g *StackedPolyGRU) computeChunkInto(w *stackedWorker, chunk []int, batchScale float64) {
	w.loss, w.ops, w.err = 0, 0, nil
	clear(w.gEmbed)
	clear(w.touched)
	clear(w.l0GWz)
	clear(w.l0GBz)
	clear(w.l0GA)
	clear(w.l0GB)
	clear(w.l0GC)
	clear(w.l0GBi)
	clear(w.l1GWz)
	clear(w.l1GBz)
	clear(w.l1GA)
	clear(w.l1GB)
	clear(w.l1GC)
	clear(w.l1GBi)
	clear(w.outGA)
	clear(w.outGB)
	clear(w.outGC)
	clear(w.outGBi)

	if len(chunk) < 2 {
		w.err = fmt.Errorf("chunk too short: %d", len(chunk))
		return
	}

	T := len(chunk) - 1
	H := g.ActiveHidden
	maxH := g.HiddenDim
	V := g.VocabSize
	in0 := g.L0.InDim + maxH
	in1 := g.L1.InDim + maxH
	cols0 := g.L0.Cand.ActiveCols()
	cols1 := g.L1.Cand.ActiveCols()
	outCols := g.Out.ActiveCols()

	u0Flat := w.u0Flat[:T*in0]
	p2u0Flat := w.p2u0Flat[:T*in0]
	p3u0Flat := w.p3u0Flat[:T*in0]
	z0Flat := w.z0Flat[:T*H]
	c0Flat := w.c0Flat[:T*H]
	h0Flat := w.h0Flat[:(T+1)*H]
	clear(h0Flat[:H])

	u1Flat := w.u1Flat[:T*in1]
	p2u1Flat := w.p2u1Flat[:T*in1]
	p3u1Flat := w.p3u1Flat[:T*in1]
	z1Flat := w.z1Flat[:T*H]
	c1Flat := w.c1Flat[:T*H]
	h1Flat := w.h1Flat[:(T+1)*H]
	clear(h1Flat[:H])

	hOutFlat := w.hOutFlat[:T*H]
	p2hoFlat := w.p2hoFlat[:T*H]
	p3hoFlat := w.p3hoFlat[:T*H]
	logitsFlat := w.logitsFlat[:T*V]
	probs := w.probs
	activeIn0 := g.EmbedDim + H

	var ops int64
	totalLoss := 0.0
	invT := batchScale / float64(T)

	// Forward pass with source-node hoisted Legendre basis (strictly 2*d_e FLOPs/edge).
	for t := 0; t < T; t++ {
		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		u0 := u0Flat[t*in0 : (t+1)*in0]
		p2u0 := p2u0Flat[t*in0 : (t+1)*in0]
		p3u0 := p3u0Flat[t*in0 : (t+1)*in0]
		h0Prev := h0Flat[t*H : (t+1)*H]
		h0Next := h0Flat[(t+1)*H : (t+2)*H]
		c0 := c0Flat[t*H : (t+1)*H]
		z0 := z0Flat[t*H : (t+1)*H]

		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			u0[d] = math.Tanh(g.Embed[ebase+d])
			ops += 10
		}
		copy(u0[g.EmbedDim:activeIn0], h0Prev)
		ops += computeLegendreBasis(u0[:activeIn0], p2u0[:activeIn0], p3u0[:activeIn0], g.L0.Cand.MaxDegree)

		for j := 0; j < H; j++ {
			csum := g.L0.Cand.Bias[j]
			cbase := j * in0
			for _, i := range cols0[j] {
				val, eops := evalHoistedEdge(g.L0.Cand, cbase+i, u0[i], p2u0[i], p3u0[i])
				csum += val
				ops += eops
			}
			cv := math.Tanh(csum)
			c0[j] = cv
			ops += 10

			zsum := g.L0.Bz[j]
			row := j * in0
			for k := 0; k < activeIn0; k++ {
				zsum += g.L0.Wz[row+k] * u0[k]
			}
			ops += int64(activeIn0 * 2)
			zj := sigmoid(zsum)
			z0[j] = zj
			h0Next[j] = (1.0-zj)*h0Prev[j] + zj*cv
			ops += 12
		}

		// Layer 1.
		u1 := u1Flat[t*in1 : (t+1)*in1]
		p2u1 := p2u1Flat[t*in1 : (t+1)*in1]
		p3u1 := p3u1Flat[t*in1 : (t+1)*in1]
		h1Prev := h1Flat[t*H : (t+1)*H]
		h1Next := h1Flat[(t+1)*H : (t+2)*H]
		c1 := c1Flat[t*H : (t+1)*H]
		z1 := z1Flat[t*H : (t+1)*H]
		copy(u1[:H], h0Next)
		copy(u1[maxH:maxH+H], h1Prev)
		ops += computeLegendreBasis(u1[:H], p2u1[:H], p3u1[:H], g.L1.Cand.MaxDegree)
		ops += computeLegendreBasis(u1[maxH:maxH+H], p2u1[maxH:maxH+H], p3u1[maxH:maxH+H], g.L1.Cand.MaxDegree)

		for j := 0; j < H; j++ {
			csum := g.L1.Cand.Bias[j]
			cbase := j * in1
			for _, i := range cols1[j] {
				val, eops := evalHoistedEdge(g.L1.Cand, cbase+i, u1[i], p2u1[i], p3u1[i])
				csum += val
				ops += eops
			}
			cv := math.Tanh(csum)
			c1[j] = cv
			ops += 10

			zsum := g.L1.Bz[j]
			row := j * in1
			for k := 0; k < H; k++ {
				zsum += g.L1.Wz[row+k]*u1[k] + g.L1.Wz[row+maxH+k]*u1[maxH+k]
			}
			ops += int64(H * 4)
			zj := sigmoid(zsum)
			z1[j] = zj
			h1Next[j] = (1.0-zj)*h1Prev[j] + zj*cv
			ops += 12
		}

		hOut := hOutFlat[t*H : (t+1)*H]
		p2ho := p2hoFlat[t*H : (t+1)*H]
		p3ho := p3hoFlat[t*H : (t+1)*H]
		for j := 0; j < H; j++ {
			hOut[j] = 0.5 * (h0Next[j] + h1Next[j])
		}
		ops += int64(H * 2)
		ops += computeLegendreBasis(hOut, p2ho, p3ho, g.Out.MaxDegree)

		logits := logitsFlat[t*V : (t+1)*V]
		for o := 0; o < V; o++ {
			sum := g.Out.Bias[o]
			base := o * maxH
			for _, i := range outCols[o] {
				val, eops := evalHoistedEdge(g.Out, base+i, hOut[i], p2ho[i], p3ho[i])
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

	// Backward pass factored through source-node basis gradients (dP1, dP2, dP3).
	dh0Next := w.dh0Next[:H]
	dh1Next := w.dh1Next[:H]
	clear(dh0Next)
	clear(dh1Next)
	dhOut := w.dhOut[:H]
	dCand := w.dCand[:H]
	du0 := w.du0[:in0]
	du1 := w.du1[:in1]
	dhPrev := w.dhPrev[:H]

	for t := T - 1; t >= 0; t-- {
		logits := logitsFlat[t*V : (t+1)*V]
		hOut := hOutFlat[t*H : (t+1)*H]
		p2ho := p2hoFlat[t*H : (t+1)*H]
		p3ho := p3hoFlat[t*H : (t+1)*H]
		ops += softmaxProbs(logits, probs)

		dP1 := w.dP1[:H]
		dP2 := w.dP2[:H]
		dP3 := w.dP3[:H]
		clear(dP1)
		clear(dP2)
		clear(dP3)
		for o := 0; o < V; o++ {
			dp := probs[o] * invT
			if o == chunk[t+1] {
				dp -= invT
			}
			w.outGBi[o] += dp
			base := o * maxH
			for _, i := range outCols[o] {
				idx := base + i
				switch g.Out.Degree[idx] {
				case 1:
					w.outGA[idx] += dp * hOut[i]
					dP1[i] += dp * g.Out.A[idx]
					ops += 4
				case 2:
					w.outGA[idx] += dp * hOut[i]
					w.outGB[idx] += dp * p2ho[i]
					dP1[i] += dp * g.Out.A[idx]
					dP2[i] += dp * g.Out.B[idx]
					ops += 8
				case 3:
					w.outGA[idx] += dp * hOut[i]
					w.outGB[idx] += dp * p2ho[i]
					w.outGC[idx] += dp * p3ho[i]
					dP1[i] += dp * g.Out.A[idx]
					dP2[i] += dp * g.Out.B[idx]
					dP3[i] += dp * g.Out.C[idx]
					ops += 12
				}
			}
		}
		for i := 0; i < H; i++ {
			v := hOut[i]
			dhOut[i] = dP1[i] + dP2[i]*(3*v) + dP3[i]*(7.5*v*v-1.5)
		}
		if g.Out.MaxDegree >= 3 {
			ops += int64(H * 8)
		} else if g.Out.MaxDegree == 2 {
			ops += int64(H * 3)
		}

		// Layer 1 backward.
		u1 := u1Flat[t*in1 : (t+1)*in1]
		p2u1 := p2u1Flat[t*in1 : (t+1)*in1]
		p3u1 := p3u1Flat[t*in1 : (t+1)*in1]
		h1Prev := h1Flat[t*H : (t+1)*H]
		c1 := c1Flat[t*H : (t+1)*H]
		z1 := z1Flat[t*H : (t+1)*H]
		clear(du1)

		for j := 0; j < H; j++ {
			dh := 0.5*dhOut[j] + dh1Next[j]
			zj := z1[j]
			dCand[j] = dh * zj
			dz := dh * (c1[j] - h1Prev[j])
			dzPre := dz * zj * (1.0 - zj)
			dhPrev[j] = dh * (1.0 - zj)
			w.l1GBz[j] += dzPre
			row := j * in1
			for k := 0; k < H; k++ {
				w.l1GWz[row+k] += dzPre * u1[k]
				du1[k] += dzPre * g.L1.Wz[row+k]
				w.l1GWz[row+maxH+k] += dzPre * u1[maxH+k]
				du1[maxH+k] += dzPre * g.L1.Wz[row+maxH+k]
			}
			ops += int64(H*8 + 8)
		}
		dP1 = w.dP1[:in1]
		dP2 = w.dP2[:in1]
		dP3 = w.dP3[:in1]
		clear(dP1)
		clear(dP2)
		clear(dP3)
		for j := 0; j < H; j++ {
			cv := c1[j]
			dp := dCand[j] * (1.0 - cv*cv)
			w.l1GBi[j] += dp
			ops += 4
			cbase := j * in1
			for _, i := range cols1[j] {
				idx := cbase + i
				switch g.L1.Cand.Degree[idx] {
				case 1:
					w.l1GA[idx] += dp * u1[i]
					dP1[i] += dp * g.L1.Cand.A[idx]
					ops += 4
				case 2:
					w.l1GA[idx] += dp * u1[i]
					w.l1GB[idx] += dp * p2u1[i]
					dP1[i] += dp * g.L1.Cand.A[idx]
					dP2[i] += dp * g.L1.Cand.B[idx]
					ops += 8
				case 3:
					w.l1GA[idx] += dp * u1[i]
					w.l1GB[idx] += dp * p2u1[i]
					w.l1GC[idx] += dp * p3u1[i]
					dP1[i] += dp * g.L1.Cand.A[idx]
					dP2[i] += dp * g.L1.Cand.B[idx]
					dP3[i] += dp * g.L1.Cand.C[idx]
					ops += 12
				}
			}
		}
		for i := 0; i < H; i++ {
			v0 := u1[i]
			du1[i] += dP1[i] + dP2[i]*(3*v0) + dP3[i]*(7.5*v0*v0-1.5)
			v1 := u1[maxH+i]
			du1[maxH+i] += dP1[maxH+i] + dP2[maxH+i]*(3*v1) + dP3[maxH+i]*(7.5*v1*v1-1.5)
		}
		if g.L1.Cand.MaxDegree >= 3 {
			ops += int64(H * 16)
		} else if g.L1.Cand.MaxDegree == 2 {
			ops += int64(H * 6)
		}
		for j := 0; j < H; j++ {
			dh1Next[j] = dhPrev[j] + du1[maxH+j]
		}

		// Layer 0 backward receives 0.5*dhOut + du1[:H] + dh0Next.
		u0 := u0Flat[t*in0 : (t+1)*in0]
		p2u0 := p2u0Flat[t*in0 : (t+1)*in0]
		p3u0 := p3u0Flat[t*in0 : (t+1)*in0]
		h0Prev := h0Flat[t*H : (t+1)*H]
		c0 := c0Flat[t*H : (t+1)*H]
		z0 := z0Flat[t*H : (t+1)*H]
		clear(du0)

		for j := 0; j < H; j++ {
			dh := 0.5*dhOut[j] + du1[j] + dh0Next[j]
			zj := z0[j]
			dCand[j] = dh * zj
			dz := dh * (c0[j] - h0Prev[j])
			dzPre := dz * zj * (1.0 - zj)
			dhPrev[j] = dh * (1.0 - zj)
			w.l0GBz[j] += dzPre
			row := j * in0
			for k := 0; k < activeIn0; k++ {
				w.l0GWz[row+k] += dzPre * u0[k]
				du0[k] += dzPre * g.L0.Wz[row+k]
			}
			ops += int64(activeIn0*4 + 8)
		}
		dP1 = w.dP1[:activeIn0]
		dP2 = w.dP2[:activeIn0]
		dP3 = w.dP3[:activeIn0]
		clear(dP1)
		clear(dP2)
		clear(dP3)
		for j := 0; j < H; j++ {
			cv := c0[j]
			dp := dCand[j] * (1.0 - cv*cv)
			w.l0GBi[j] += dp
			ops += 4
			cbase := j * in0
			for _, i := range cols0[j] {
				idx := cbase + i
				switch g.L0.Cand.Degree[idx] {
				case 1:
					w.l0GA[idx] += dp * u0[i]
					dP1[i] += dp * g.L0.Cand.A[idx]
					ops += 4
				case 2:
					w.l0GA[idx] += dp * u0[i]
					w.l0GB[idx] += dp * p2u0[i]
					dP1[i] += dp * g.L0.Cand.A[idx]
					dP2[i] += dp * g.L0.Cand.B[idx]
					ops += 8
				case 3:
					w.l0GA[idx] += dp * u0[i]
					w.l0GB[idx] += dp * p2u0[i]
					w.l0GC[idx] += dp * p3u0[i]
					dP1[i] += dp * g.L0.Cand.A[idx]
					dP2[i] += dp * g.L0.Cand.B[idx]
					dP3[i] += dp * g.L0.Cand.C[idx]
					ops += 12
				}
			}
		}
		for i := 0; i < activeIn0; i++ {
			v := u0[i]
			du0[i] += dP1[i] + dP2[i]*(3*v) + dP3[i]*(7.5*v*v-1.5)
		}
		if g.L0.Cand.MaxDegree >= 3 {
			ops += int64(activeIn0 * 8)
		} else if g.L0.Cand.MaxDegree == 2 {
			ops += int64(activeIn0 * 3)
		}

		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		w.touched[tok] = true
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			y := u0[d]
			w.gEmbed[ebase+d] += du0[d] * (1.0 - y*y)
			ops += 4
		}
		for j := 0; j < H; j++ {
			dh0Next[j] = dhPrev[j] + du0[g.EmbedDim+j]
		}
		ops += int64(H)
	}

	w.loss = totalLoss
	w.ops = ops
}

func (g *StackedPolyGRU) ComputeBatchChunkGradients(chunks [][]int) (float64, int64, error) {
	if len(chunks) == 0 {
		return 0, 0, fmt.Errorf("empty chunk batch")
	}
	g.L0.Cand.ZeroGrads()
	g.L1.Cand.ZeroGrads()
	g.Out.ZeroGrads()
	clear(g.L0.gWz)
	clear(g.L0.gBz)
	clear(g.L1.gWz)
	clear(g.L1.gBz)
	clear(g.gEmbed)
	clear(g.touched)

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

	totalLoss := 0.0
	var totalOps int64
	for b := 0; b < B; b++ {
		w := g.workers[b]
		totalOps += w.ops
		if w.err != nil {
			return 0, totalOps, w.err
		}
		totalLoss += w.loss
		for i := range g.gEmbed {
			g.gEmbed[i] += w.gEmbed[i]
		}
		for tok, ok := range w.touched {
			if ok {
				g.touched[tok] = true
			}
		}
		for i := range g.L0.gWz {
			g.L0.gWz[i] += w.l0GWz[i]
		}
		for j := range g.L0.gBz {
			g.L0.gBz[j] += w.l0GBz[j]
		}
		for i := range g.L1.gWz {
			g.L1.gWz[i] += w.l1GWz[i]
		}
		for j := range g.L1.gBz {
			g.L1.gBz[j] += w.l1GBz[j]
		}
		g.L0.Cand.AddGrads(w.l0GA, w.l0GB, w.l0GC, w.l0GBi)
		g.L1.Cand.AddGrads(w.l1GA, w.l1GB, w.l1GC, w.l1GBi)
		g.Out.AddGrads(w.outGA, w.outGB, w.outGC, w.outGBi)
	}
	return totalLoss, totalOps, nil
}

func applyCellAdam(c *GRUCell, activeH int, isFirst bool, lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	ops := c.Cand.ApplyAdam(lr)
	totalIn := c.InDim + c.H
	extLimit := c.InDim
	if !isFirst {
		extLimit = activeH
	}
	for j := 0; j < activeH; j++ {
		c.tBz[j]++
		gb := c.gBz[j]
		c.mBz[j] = beta1*c.mBz[j] + (1-beta1)*gb
		c.vBz[j] = beta2*c.vBz[j] + (1-beta2)*gb*gb
		mh := c.mBz[j] / (1 - math.Pow(beta1, float64(c.tBz[j])))
		vh := c.vBz[j] / (1 - math.Pow(beta2, float64(c.tBz[j])))
		c.Bz[j] -= lr * mh / (math.Sqrt(vh) + eps)
		ops += 10

		row := j * totalIn
		for k := 0; k < extLimit; k++ {
			idx := row + k
			c.tWz[idx]++
			gi := c.gWz[idx]
			c.mWz[idx] = beta1*c.mWz[idx] + (1-beta1)*gi
			c.vWz[idx] = beta2*c.vWz[idx] + (1-beta2)*gi*gi
			mhw := c.mWz[idx] / (1 - math.Pow(beta1, float64(c.tWz[idx])))
			vhw := c.vWz[idx] / (1 - math.Pow(beta2, float64(c.tWz[idx])))
			c.Wz[idx] -= lr * mhw / (math.Sqrt(vhw) + eps)
			ops += 10
		}
		for k := 0; k < activeH; k++ {
			idx := row + c.InDim + k
			c.tWz[idx]++
			gi := c.gWz[idx]
			c.mWz[idx] = beta1*c.mWz[idx] + (1-beta1)*gi
			c.vWz[idx] = beta2*c.vWz[idx] + (1-beta2)*gi*gi
			mhw := c.mWz[idx] / (1 - math.Pow(beta1, float64(c.tWz[idx])))
			vhw := c.vWz[idx] / (1 - math.Pow(beta2, float64(c.tWz[idx])))
			c.Wz[idx] -= lr * mhw / (math.Sqrt(vhw) + eps)
			ops += 10
		}
	}
	return ops
}

func (g *StackedPolyGRU) clipGradients(maxNorm float64) {
	if maxNorm <= 0 {
		return
	}
	sumSq := 0.0
	addSq := func(s []float64) {
		for _, v := range s {
			sumSq += v * v
		}
	}
	addSq(g.gEmbed)
	addSq(g.L0.gWz)
	addSq(g.L0.gBz)
	addSq(g.L1.gWz)
	addSq(g.L1.gBz)
	for _, l := range []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out} {
		gA, gB, gC, gBi := l.Grads()
		addSq(gA)
		addSq(gB)
		addSq(gC)
		addSq(gBi)
	}
	norm := math.Sqrt(sumSq)
	if norm <= maxNorm || !substrate.IsFinite(norm) {
		return
	}
	scale := maxNorm / norm
	mulSlice := func(s []float64) {
		for i := range s {
			s[i] *= scale
		}
	}
	mulSlice(g.gEmbed)
	mulSlice(g.L0.gWz)
	mulSlice(g.L0.gBz)
	mulSlice(g.L1.gWz)
	mulSlice(g.L1.gBz)
	for _, l := range []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out} {
		gA, gB, gC, gBi := l.Grads()
		mulSlice(gA)
		mulSlice(gB)
		mulSlice(gC)
		mulSlice(gBi)
	}
}

func (g *StackedPolyGRU) applyAdam(lr float64) int64 {
	g.clipGradients(2.0)
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	var ops int64
	ops += applyCellAdam(g.L0, g.ActiveHidden, true, lr)
	ops += applyCellAdam(g.L1, g.ActiveHidden, false, lr)
	ops += g.Out.ApplyAdam(lr)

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

type GrowEvent struct {
	Step         int     `json:"step"`
	BudgetFrac   float64 `json:"budget_frac"`
	ActiveHidden int     `json:"active_hidden"`
	ValBPC       float64 `json:"val_bpc"`
}

func (g *StackedPolyGRU) TrainBudget(
	trainIDs, valIDs []int,
	maxTotalOps int64,
	chunkLen int,
	valInterval int,
	baseLR float64,
	growStep int,
	plateauTol float64,
	evolveFracs []float64,
	ecfg substrate.EvolveConfig,
) (int, []GrowEvent, []substrate.Event, error) {
	if len(trainIDs) <= chunkLen {
		return 0, nil, nil, fmt.Errorf("training sequence too short")
	}
	if valInterval <= 0 {
		valInterval = 80
	}
	if plateauTol <= 0 {
		plateauTol = 0.008
	}
	minLR := baseLR * 0.15
	bestVal, _, _, vops := g.Evaluate(valIDs)
	g.Compute.EvolveOps += vops
	bestSnap := g.Snapshot()
	refVal := bestVal

	// If growStep > 0 and evolveFracs is set, also support scheduled progressive
	// growth at evolveFracs if plateau hasn't already grown to HiddenDim.
	maxStart := len(trainIDs) - chunkLen - 1
	const batchChunks = 8
	chunks := make([][]int, batchChunks)
	growEvents := make([]GrowEvent, 0)
	allEvents := make([]substrate.Event, 0)
	staleChecks := 0
	nextEv := 0
	nextLogPct := 10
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
		// Linear warmup over first 3% of FLOPs, then cosine decay to minLR.
		var lr float64
		if progress < 0.03 {
			lr = baseLR * (0.1 + 0.9*(progress/0.03))
		} else {
			p := (progress - 0.03) / 0.97
			lr = minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*p))
		}

		_, bops, err := g.ComputeBatchChunkGradients(chunks)
		g.Compute.TrainOps += bops
		if err != nil {
			return steps, growEvents, allEvents, err
		}
		g.Compute.TrainOps += g.applyAdam(lr)
		steps++

		if len(valIDs) >= 2 && steps%valInterval == 0 && g.Compute.TotalOps() < maxTotalOps {
			v, vbpc, _, eops := g.Evaluate(valIDs)
			g.Compute.EvolveOps += eops
			if substrate.IsFinite(v) {
				if v < bestVal {
					bestVal = v
					bestSnap = g.Snapshot()
				}
				if v < refVal*(1.0-plateauTol) {
					refVal = v
					staleChecks = 0
				} else {
					staleChecks++
				}

				if growStep > 0 && g.ActiveHidden < g.HiddenDim && staleChecks >= 2 && progress < 0.85 {
					if g.GrowHidden(growStep) > 0 {
						growEvents = append(growEvents, GrowEvent{
							Step:         steps,
							BudgetFrac:   progress,
							ActiveHidden: g.ActiveHidden,
							ValBPC:       vbpc,
						})
						staleChecks = 0
						refVal = v
					}
				}
			}
		}

		if nextEv < len(evolveFracs) && float64(g.Compute.TotalOps()) >= evolveFracs[nextEv]*float64(maxTotalOps) {
			evs := g.Evolve(valIDs, ecfg)
			allEvents = append(allEvents, evs...)
			if growStep > 0 && g.ActiveHidden < g.HiddenDim {
				if g.GrowHidden(growStep) > 0 {
					_, vbpc, _, eops := g.Evaluate(valIDs)
					g.Compute.EvolveOps += eops
					growEvents = append(growEvents, GrowEvent{
						Step:         steps,
						BudgetFrac:   progress,
						ActiveHidden: g.ActiveHidden,
						ValBPC:       vbpc,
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

		if int(progress*100) >= nextLogPct {
			_, vbpc, _, _ := g.Evaluate(valIDs)
			fmt.Printf("    [%3d%%] step=%4d H=%3d lr=%.4f val_bpc=%.4f params=%d deg=%v\n",
				nextLogPct, steps, g.ActiveHidden, lr, vbpc, g.Parameters(), g.DegreeHistogram())
			nextLogPct += 20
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
	return steps, growEvents, allEvents, nil
}

// Evolve runs one O(1) 2-layer BPTT Gauss-Newton pass over valIDs to demote
// linear edges (deg 2->1, 3->2), conservatively prune redundant edges (guarding
// absent vocab tokens), and promote top signed-gradient edges (deg 1->2, 2->3).
func (g *StackedPolyGRU) Evolve(valIDs []int, cfg substrate.EvolveConfig) []substrate.Event {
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

	tokSeen := make([]int, g.VocabSize)
	for t := 1; t < len(valIDs); t++ {
		if valIDs[t] >= 0 && valIDs[t] < g.VocabSize {
			tokSeen[valIDs[t]]++
		}
	}

	layers := []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out}
	edgeDelta := make([][]float64, 3)
	demoteDelta := make([][]float64, 3)
	promSigned := make([][]float64, 3)
	for li, l := range layers {
		edgeDelta[li] = make([]float64, len(l.Degree))
		demoteDelta[li] = make([]float64, len(l.Degree))
		promSigned[li] = make([]float64, len(l.Degree))
	}

	T := len(valIDs) - 1
	invT := 1.0 / float64(T)
	H := g.ActiveHidden
	maxH := g.HiddenDim
	V := g.VocabSize
	in0 := g.L0.InDim + maxH
	in1 := g.L1.InDim + maxH
	cols0 := g.L0.Cand.ActiveCols()
	cols1 := g.L1.Cand.ActiveCols()
	outCols := g.Out.ActiveCols()

	g.ensureWorkers(1, T)
	w := g.workers[0]
	u0Flat := w.u0Flat[:T*in0]
	z0Flat := w.z0Flat[:T*H]
	c0Flat := w.c0Flat[:T*H]
	h0Flat := w.h0Flat[:(T+1)*H]
	clear(h0Flat[:H])
	u1Flat := w.u1Flat[:T*in1]
	z1Flat := w.z1Flat[:T*H]
	c1Flat := w.c1Flat[:T*H]
	h1Flat := w.h1Flat[:(T+1)*H]
	clear(h1Flat[:H])
	hOutFlat := w.hOutFlat[:T*H]
	logitsFlat := w.logitsFlat[:T*V]
	probs := w.probs

	// Forward pass.
	for t := 0; t < T; t++ {
		tok := valIDs[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		u0 := u0Flat[t*in0 : (t+1)*in0]
		h0Prev := h0Flat[t*H : (t+1)*H]
		h0Next := h0Flat[(t+1)*H : (t+2)*H]
		c0 := c0Flat[t*H : (t+1)*H]
		z0 := z0Flat[t*H : (t+1)*H]
		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			u0[d] = math.Tanh(g.Embed[ebase+d])
		}
		copy(u0[g.EmbedDim:g.EmbedDim+H], h0Prev)
		for j := 0; j < H; j++ {
			csum := g.L0.Cand.Bias[j]
			cbase := j * in0
			for _, i := range cols0[j] {
				val, eops := evalPolyEdge(g.L0.Cand, cbase+i, u0[i])
				csum += val
				g.Compute.EvolveOps += eops
			}
			c0[j] = math.Tanh(csum)
			zsum := g.L0.Bz[j]
			row := j * in0
			for k := 0; k < g.EmbedDim+H; k++ {
				zsum += g.L0.Wz[row+k] * u0[k]
			}
			z0[j] = sigmoid(zsum)
			h0Next[j] = (1.0-z0[j])*h0Prev[j] + z0[j]*c0[j]
		}

		u1 := u1Flat[t*in1 : (t+1)*in1]
		h1Prev := h1Flat[t*H : (t+1)*H]
		h1Next := h1Flat[(t+1)*H : (t+2)*H]
		c1 := c1Flat[t*H : (t+1)*H]
		z1 := z1Flat[t*H : (t+1)*H]
		copy(u1[:H], h0Next)
		copy(u1[maxH:maxH+H], h1Prev)
		for j := 0; j < H; j++ {
			csum := g.L1.Cand.Bias[j]
			cbase := j * in1
			for _, i := range cols1[j] {
				val, eops := evalPolyEdge(g.L1.Cand, cbase+i, u1[i])
				csum += val
				g.Compute.EvolveOps += eops
			}
			c1[j] = math.Tanh(csum)
			zsum := g.L1.Bz[j]
			row := j * in1
			for k := 0; k < H; k++ {
				zsum += g.L1.Wz[row+k]*u1[k] + g.L1.Wz[row+maxH+k]*u1[maxH+k]
			}
			z1[j] = sigmoid(zsum)
			h1Next[j] = (1.0-z1[j])*h1Prev[j] + z1[j]*c1[j]
		}

		hOut := hOutFlat[t*H : (t+1)*H]
		for j := 0; j < H; j++ {
			hOut[j] = 0.5 * (h0Next[j] + h1Next[j])
		}
		logits := logitsFlat[t*V : (t+1)*V]
		for o := 0; o < V; o++ {
			sum := g.Out.Bias[o]
			base := o * maxH
			for _, i := range outCols[o] {
				val, eops := evalPolyEdge(g.Out, base+i, hOut[i])
				sum += val
				g.Compute.EvolveOps += eops
			}
			logits[o] = sum
		}
		g.Compute.EvolveOps += int64(H*(g.EmbedDim+H)*2 + H*H*4 + H*44)
	}

	// Backward 2-layer BPTT saliency pass.
	dh0Next := make([]float64, H)
	hh0Next := make([]float64, H)
	dh1Next := make([]float64, H)
	hh1Next := make([]float64, H)
	dhOut := make([]float64, H)
	hhOut := make([]float64, H)
	du1H0 := make([]float64, H)
	hu1H0 := make([]float64, H)
	du1H1 := make([]float64, H)
	hu1H1 := make([]float64, H)
	du0H0 := make([]float64, H)
	hu0H0 := make([]float64, H)

	for t := T - 1; t >= 0; t-- {
		logits := logitsFlat[t*V : (t+1)*V]
		hOut := hOutFlat[t*H : (t+1)*H]
		g.Compute.EvolveOps += softmaxProbs(logits, probs)
		clear(dhOut)
		clear(hhOut)
		target := valIDs[t+1]

		// Out saliency (li = 2).
		for o := 0; o < V; o++ {
			p := probs[o]
			dp := p
			if o == target {
				dp -= 1.0
			}
			hp := p * (1.0 - p)
			base := o * maxH
			for _, i := range outCols[o] {
				idx := base + i
				v := hOut[i]
				deg := g.Out.Degree[idx]
				var val, deriv, top float64
				switch deg {
				case 1:
					val, deriv = g.Out.A[idx]*v, g.Out.A[idx]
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
				edgeDelta[2][idx] += (dp*dz + 0.5*hp*dz*dz) * invT
				if deg >= 2 {
					dzt := -top
					demoteDelta[2][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invT
				}
				if deg < g.Out.MaxDegree {
					if deg == 1 {
						promSigned[2][idx] += dp * (1.5*v*v - 0.5) * invT
					} else if deg == 2 {
						promSigned[2][idx] += dp * (2.5*v*v*v - 1.5*v) * invT
					}
				}
				dhOut[i] += dp * deriv
				hhOut[i] += hp * deriv * deriv
			}
		}

		// L1 saliency (li = 1).
		u1 := u1Flat[t*in1 : (t+1)*in1]
		c1 := c1Flat[t*H : (t+1)*H]
		z1 := z1Flat[t*H : (t+1)*H]
		clear(du1H0)
		clear(hu1H0)
		clear(du1H1)
		clear(hu1H1)
		for j := 0; j < H; j++ {
			dh := 0.5*dhOut[j] + dh1Next[j]
			hh := 0.25*hhOut[j] + hh1Next[j]
			zj := z1[j]
			tp := 1.0 - c1[j]*c1[j]
			dp := dh * zj * tp
			hp := hh * zj * zj * tp * tp
			cbase := j * in1
			for _, i := range cols1[j] {
				idx := cbase + i
				v := u1[i]
				deg := g.L1.Cand.Degree[idx]
				var val, deriv, top float64
				switch deg {
				case 1:
					val, deriv = g.L1.Cand.A[idx]*v, g.L1.Cand.A[idx]
				case 2:
					top = g.L1.Cand.B[idx] * (1.5*v*v - 0.5)
					val = g.L1.Cand.A[idx]*v + top
					deriv = g.L1.Cand.A[idx] + 3*g.L1.Cand.B[idx]*v
				case 3:
					v2 := v * v
					top = g.L1.Cand.C[idx] * (2.5*v2*v - 1.5*v)
					val = g.L1.Cand.A[idx]*v + g.L1.Cand.B[idx]*(1.5*v2-0.5) + top
					deriv = g.L1.Cand.A[idx] + 3*g.L1.Cand.B[idx]*v + g.L1.Cand.C[idx]*(7.5*v2-1.5)
				}
				dz := -val
				edgeDelta[1][idx] += (dp*dz + 0.5*hp*dz*dz) * invT
				if deg >= 2 {
					dzt := -top
					demoteDelta[1][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invT
				}
				if deg < g.L1.Cand.MaxDegree {
					if deg == 1 {
						promSigned[1][idx] += dp * (1.5*v*v - 0.5) * invT
					} else if deg == 2 {
						promSigned[1][idx] += dp * (2.5*v*v*v - 1.5*v) * invT
					}
				}
				if i < H {
					du1H0[i] += dp * deriv
					hu1H0[i] += hp * deriv * deriv
				} else if i >= maxH && i < maxH+H {
					hi := i - maxH
					du1H1[hi] += dp * deriv
					hu1H1[hi] += hp * deriv * deriv
				}
			}
			omz := 1.0 - zj
			du1H1[j] += dh * omz
			hu1H1[j] += hh * omz * omz
		}
		copy(dh1Next, du1H1)
		copy(hh1Next, hu1H1)

		// L0 saliency (li = 0).
		u0 := u0Flat[t*in0 : (t+1)*in0]
		c0 := c0Flat[t*H : (t+1)*H]
		z0 := z0Flat[t*H : (t+1)*H]
		clear(du0H0)
		clear(hu0H0)
		for j := 0; j < H; j++ {
			dh := 0.5*dhOut[j] + du1H0[j] + dh0Next[j]
			hh := 0.25*hhOut[j] + hu1H0[j] + hh0Next[j]
			zj := z0[j]
			tp := 1.0 - c0[j]*c0[j]
			dp := dh * zj * tp
			hp := hh * zj * zj * tp * tp
			cbase := j * in0
			for _, i := range cols0[j] {
				idx := cbase + i
				v := u0[i]
				deg := g.L0.Cand.Degree[idx]
				var val, deriv, top float64
				switch deg {
				case 1:
					val, deriv = g.L0.Cand.A[idx]*v, g.L0.Cand.A[idx]
				case 2:
					top = g.L0.Cand.B[idx] * (1.5*v*v - 0.5)
					val = g.L0.Cand.A[idx]*v + top
					deriv = g.L0.Cand.A[idx] + 3*g.L0.Cand.B[idx]*v
				case 3:
					v2 := v * v
					top = g.L0.Cand.C[idx] * (2.5*v2*v - 1.5*v)
					val = g.L0.Cand.A[idx]*v + g.L0.Cand.B[idx]*(1.5*v2-0.5) + top
					deriv = g.L0.Cand.A[idx] + 3*g.L0.Cand.B[idx]*v + g.L0.Cand.C[idx]*(7.5*v2-1.5)
				}
				dz := -val
				edgeDelta[0][idx] += (dp*dz + 0.5*hp*dz*dz) * invT
				if deg >= 2 {
					dzt := -top
					demoteDelta[0][idx] += (dp*dzt + 0.5*hp*dzt*dzt) * invT
				}
				if deg < g.L0.Cand.MaxDegree {
					if deg == 1 {
						promSigned[0][idx] += dp * (1.5*v*v - 0.5) * invT
					} else if deg == 2 {
						promSigned[0][idx] += dp * (2.5*v*v*v - 1.5*v) * invT
					}
				}
				if i >= g.EmbedDim && i < g.EmbedDim+H {
					hi := i - g.EmbedDim
					du0H0[hi] += dp * deriv
					hu0H0[hi] += hp * deriv * deriv
				}
			}
			omz := 1.0 - zj
			du0H0[j] += dh * omz
			hu0H0[j] += hh * omz * omz
		}
		copy(dh0Next, du0H0)
		copy(hh0Next, hu0H0)
		g.Compute.EvolveOps += int64((g.Out.ActiveEdges() + g.L1.Cand.ActiveEdges() + g.L0.Cand.ActiveEdges()) * 6)
	}

	type cand struct {
		li    int
		idx   int
		score float64
	}
	activeTotal := g.L0.Cand.ActiveEdges() + g.L1.Cand.ActiveEdges() + g.Out.ActiveEdges()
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

	// 1. Adaptive degree demotion (3->2, 2->1) first: slashes FLOPs while keeping full connectivity!
	demoted := 0
	if g.EdgeKind == substrate.EdgeAdaptive {
		demCands := make([]cand, 0)
		for li, l := range layers {
			for idx, deg := range l.Degree {
				if deg < 2 {
					continue
				}
				if li == 2 && tokSeen[idx/l.InDim] == 0 {
					continue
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
	pruneCands := make([]cand, 0, activeTotal)
	for li, l := range layers {
		cols := l.ActiveCols()
		for o := 0; o < l.OutDim; o++ {
			if len(cols[o]) <= 1 {
				continue
			}
			if li == 2 && tokSeen[o] == 0 {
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
		g.L0.Cand.RebuildIndex()
		g.L1.Cand.RebuildIndex()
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

	// 3. Signed-gradient cubic promotion (capped at 20% of freed degree/edge budget so net FLOPs drop).
	if cfg.Reallocate && g.EdgeKind == substrate.EdgeAdaptive && (pruned+demoted) > 0 {
		type promCand struct {
			li  int
			idx int
			mag float64
		}
		proms := make([]promCand, 0)
		for li, l := range layers {
			for idx, deg := range l.Degree {
				if deg > 0 && deg < l.MaxDegree {
					mag := math.Abs(promSigned[li][idx])
					if mag > 0 {
						proms = append(proms, promCand{li: li, idx: idx, mag: mag})
					}
				}
			}
		}
		sort.Slice(proms, func(i, j int) bool { return proms[i].mag > proms[j].mag })
		budget := (pruned + demoted) / 5
		if budget > len(proms) {
			budget = len(proms)
		}
		for _, c := range proms[:budget] {
			l := layers[c.li]
			l.Degree[c.idx]++
			if l.Degree[c.idx] == 2 {
				l.B[c.idx] = 0
				l.ResetEdgeDegreeAdam(c.idx, 2)
			} else {
				l.C[c.idx] = 0
				l.ResetEdgeDegreeAdam(c.idx, 3)
			}
			events = append(events, EventOrWrap("promote_degree", c.li, c.idx, l.Degree[c.idx]))
		}
	}

	return events
}

// SetActiveDegree sets the degree of every active edge to deg (clearing higher
// coefficients and resetting their Adam moments). Used to initialize bottom-up
// adaptive models at cheap scalar degree 1 with MaxDegree=2 or 3.
func (g *StackedPolyGRU) SetActiveDegree(deg, maxDeg uint8) {
	for _, l := range []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out} {
		l.MaxDegree = maxDeg
		for i, d := range l.Degree {
			if d == 0 {
				continue
			}
			l.Degree[i] = deg
			if deg < 2 {
				l.B[i] = 0
				l.ResetEdgeDegreeAdam(i, 2)
			}
			if deg < 3 {
				l.C[i] = 0
				l.ResetEdgeDegreeAdam(i, 3)
			}
		}
		l.RebuildIndex()
	}
}

// PromoteTopEdges performs one O(1) 2-layer BPTT signed-gradient pass over
// valIDs (reusing the hoisted worker scratch buffers) and promotes the top
// `promoteFrac` of active edges (guarding absent vocab tokens) by one Legendre
// degree (1->2 or 2->3) in a strictly function-preserving way (new coeff = 0).
func (g *StackedPolyGRU) PromoteTopEdges(valIDs []int, promoteFrac float64) []substrate.Event {
	if promoteFrac <= 0 || len(valIDs) < 2 {
		return nil
	}
	T := len(valIDs) - 1
	invT := 1.0 / float64(T)
	H := g.ActiveHidden
	maxH := g.HiddenDim
	V := g.VocabSize
	in0 := g.L0.InDim + maxH
	in1 := g.L1.InDim + maxH
	activeIn0 := g.EmbedDim + H
	cols0 := g.L0.Cand.ActiveCols()
	cols1 := g.L1.Cand.ActiveCols()
	outCols := g.Out.ActiveCols()

	tokSeen := make([]int, V)
	for t := 1; t < len(valIDs); t++ {
		if valIDs[t] >= 0 && valIDs[t] < V {
			tokSeen[valIDs[t]]++
		}
	}

	g.ensureWorkers(1, T)
	w := g.workers[0]
	// Run a single full-sequence forward+backward pass via computeChunkInto
	// to accumulate exact gradients for all active edges — and simultaneously
	// compute signed next-degree promotion gradients!
	// First run forward pass using hoisted basis.
	u0Flat := w.u0Flat[:T*in0]
	p2u0Flat := w.p2u0Flat[:T*in0]
	p3u0Flat := w.p3u0Flat[:T*in0]
	z0Flat := w.z0Flat[:T*H]
	c0Flat := w.c0Flat[:T*H]
	h0Flat := w.h0Flat[:(T+1)*H]
	clear(h0Flat[:H])

	u1Flat := w.u1Flat[:T*in1]
	p2u1Flat := w.p2u1Flat[:T*in1]
	p3u1Flat := w.p3u1Flat[:T*in1]
	z1Flat := w.z1Flat[:T*H]
	c1Flat := w.c1Flat[:T*H]
	h1Flat := w.h1Flat[:(T+1)*H]
	clear(h1Flat[:H])

	hOutFlat := w.hOutFlat[:T*H]
	p2hoFlat := w.p2hoFlat[:T*H]
	p3hoFlat := w.p3hoFlat[:T*H]
	logitsFlat := w.logitsFlat[:T*V]
	probs := w.probs

	layers := []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out}
	promSigned := make([][]float64, 3)
	for li, l := range layers {
		promSigned[li] = make([]float64, len(l.Degree))
	}

	var ops int64
	for t := 0; t < T; t++ {
		tok := valIDs[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		u0 := u0Flat[t*in0 : (t+1)*in0]
		p2u0 := p2u0Flat[t*in0 : (t+1)*in0]
		p3u0 := p3u0Flat[t*in0 : (t+1)*in0]
		h0Prev := h0Flat[t*H : (t+1)*H]
		h0Next := h0Flat[(t+1)*H : (t+2)*H]
		c0 := c0Flat[t*H : (t+1)*H]
		z0 := z0Flat[t*H : (t+1)*H]

		ebase := tok * g.EmbedDim
		for d := 0; d < g.EmbedDim; d++ {
			u0[d] = math.Tanh(g.Embed[ebase+d])
			ops += 10
		}
		copy(u0[g.EmbedDim:activeIn0], h0Prev)
		// Compute P2 (and P3 if needed) for promotion scoring.
		ops += computeLegendreBasis(u0[:activeIn0], p2u0[:activeIn0], p3u0[:activeIn0], 3)

		for j := 0; j < H; j++ {
			csum := g.L0.Cand.Bias[j]
			cbase := j * in0
			for _, i := range cols0[j] {
				val, eops := evalHoistedEdge(g.L0.Cand, cbase+i, u0[i], p2u0[i], p3u0[i])
				csum += val
				ops += eops
			}
			cv := math.Tanh(csum)
			c0[j] = cv
			zsum := g.L0.Bz[j]
			row := j * in0
			for k := 0; k < activeIn0; k++ {
				zsum += g.L0.Wz[row+k] * u0[k]
			}
			zj := sigmoid(zsum)
			z0[j] = zj
			h0Next[j] = (1.0-zj)*h0Prev[j] + zj*cv
			ops += int64(activeIn0*2 + 22)
		}

		u1 := u1Flat[t*in1 : (t+1)*in1]
		p2u1 := p2u1Flat[t*in1 : (t+1)*in1]
		p3u1 := p3u1Flat[t*in1 : (t+1)*in1]
		h1Prev := h1Flat[t*H : (t+1)*H]
		h1Next := h1Flat[(t+1)*H : (t+2)*H]
		c1 := c1Flat[t*H : (t+1)*H]
		z1 := z1Flat[t*H : (t+1)*H]
		copy(u1[:H], h0Next)
		copy(u1[maxH:maxH+H], h1Prev)
		ops += computeLegendreBasis(u1[:H], p2u1[:H], p3u1[:H], 3)
		ops += computeLegendreBasis(u1[maxH:maxH+H], p2u1[maxH:maxH+H], p3u1[maxH:maxH+H], 3)

		for j := 0; j < H; j++ {
			csum := g.L1.Cand.Bias[j]
			cbase := j * in1
			for _, i := range cols1[j] {
				val, eops := evalHoistedEdge(g.L1.Cand, cbase+i, u1[i], p2u1[i], p3u1[i])
				csum += val
				ops += eops
			}
			cv := math.Tanh(csum)
			c1[j] = cv
			zsum := g.L1.Bz[j]
			row := j * in1
			for k := 0; k < H; k++ {
				zsum += g.L1.Wz[row+k]*u1[k] + g.L1.Wz[row+maxH+k]*u1[maxH+k]
			}
			zj := sigmoid(zsum)
			z1[j] = zj
			h1Next[j] = (1.0-zj)*h1Prev[j] + zj*cv
			ops += int64(H*4 + 22)
		}

		hOut := hOutFlat[t*H : (t+1)*H]
		p2ho := p2hoFlat[t*H : (t+1)*H]
		p3ho := p3hoFlat[t*H : (t+1)*H]
		for j := 0; j < H; j++ {
			hOut[j] = 0.5 * (h0Next[j] + h1Next[j])
		}
		ops += computeLegendreBasis(hOut, p2ho, p3ho, 3)

		logits := logitsFlat[t*V : (t+1)*V]
		for o := 0; o < V; o++ {
			sum := g.Out.Bias[o]
			base := o * maxH
			for _, i := range outCols[o] {
				val, eops := evalHoistedEdge(g.Out, base+i, hOut[i], p2ho[i], p3ho[i])
				sum += val
				ops += eops
			}
			logits[o] = sum
		}
	}

	dh0Next := w.dh0Next[:H]
	dh1Next := w.dh1Next[:H]
	clear(dh0Next)
	clear(dh1Next)
	dhOut := w.dhOut[:H]
	dCand := w.dCand[:H]
	du0 := w.du0[:in0]
	du1 := w.du1[:in1]
	dhPrev := w.dhPrev[:H]

	for t := T - 1; t >= 0; t-- {
		logits := logitsFlat[t*V : (t+1)*V]
		hOut := hOutFlat[t*H : (t+1)*H]
		p2ho := p2hoFlat[t*H : (t+1)*H]
		p3ho := p3hoFlat[t*H : (t+1)*H]
		ops += softmaxProbs(logits, probs)

		dP1 := w.dP1[:H]
		dP2 := w.dP2[:H]
		dP3 := w.dP3[:H]
		clear(dP1)
		clear(dP2)
		clear(dP3)
		target := valIDs[t+1]
		for o := 0; o < V; o++ {
			dp := probs[o] * invT
			if o == target {
				dp -= invT
			}
			base := o * maxH
			for _, i := range outCols[o] {
				idx := base + i
				deg := g.Out.Degree[idx]
				if deg < g.Out.MaxDegree && tokSeen[o] > 0 {
					if deg == 1 {
						promSigned[2][idx] += dp * p2ho[i]
					} else if deg == 2 {
						promSigned[2][idx] += dp * p3ho[i]
					}
					ops += 2
				}
				dP1[i] += dp * g.Out.A[idx]
				if deg >= 2 {
					dP2[i] += dp * g.Out.B[idx]
				}
				if deg >= 3 {
					dP3[i] += dp * g.Out.C[idx]
				}
				ops += int64(deg * 2)
			}
		}
		for i := 0; i < H; i++ {
			v := hOut[i]
			dhOut[i] = dP1[i] + dP2[i]*(3*v) + dP3[i]*(7.5*v*v-1.5)
		}

		// L1 backward.
		u1 := u1Flat[t*in1 : (t+1)*in1]
		p2u1 := p2u1Flat[t*in1 : (t+1)*in1]
		p3u1 := p3u1Flat[t*in1 : (t+1)*in1]
		h1Prev := h1Flat[t*H : (t+1)*H]
		c1 := c1Flat[t*H : (t+1)*H]
		z1 := z1Flat[t*H : (t+1)*H]
		clear(du1)
		for j := 0; j < H; j++ {
			dh := 0.5*dhOut[j] + dh1Next[j]
			zj := z1[j]
			dCand[j] = dh * zj
			dz := dh * (c1[j] - h1Prev[j])
			dzPre := dz * zj * (1.0 - zj)
			dhPrev[j] = dh * (1.0 - zj)
			row := j * in1
			for k := 0; k < H; k++ {
				du1[k] += dzPre * g.L1.Wz[row+k]
				du1[maxH+k] += dzPre * g.L1.Wz[row+maxH+k]
			}
			ops += int64(H*4 + 8)
		}
		dP1 = w.dP1[:in1]
		dP2 = w.dP2[:in1]
		dP3 = w.dP3[:in1]
		clear(dP1)
		clear(dP2)
		clear(dP3)
		for j := 0; j < H; j++ {
			cv := c1[j]
			dp := dCand[j] * (1.0 - cv*cv)
			cbase := j * in1
			for _, i := range cols1[j] {
				idx := cbase + i
				deg := g.L1.Cand.Degree[idx]
				if deg < g.L1.Cand.MaxDegree {
					if deg == 1 {
						promSigned[1][idx] += dp * p2u1[i]
					} else if deg == 2 {
						promSigned[1][idx] += dp * p3u1[i]
					}
					ops += 2
				}
				dP1[i] += dp * g.L1.Cand.A[idx]
				if deg >= 2 {
					dP2[i] += dp * g.L1.Cand.B[idx]
				}
				if deg >= 3 {
					dP3[i] += dp * g.L1.Cand.C[idx]
				}
				ops += int64(deg * 2)
			}
		}
		for i := 0; i < H; i++ {
			v0 := u1[i]
			du1[i] += dP1[i] + dP2[i]*(3*v0) + dP3[i]*(7.5*v0*v0-1.5)
			v1 := u1[maxH+i]
			du1[maxH+i] += dP1[maxH+i] + dP2[maxH+i]*(3*v1) + dP3[maxH+i]*(7.5*v1*v1-1.5)
		}
		for j := 0; j < H; j++ {
			dh1Next[j] = dhPrev[j] + du1[maxH+j]
		}

		// L0 backward.
		u0 := u0Flat[t*in0 : (t+1)*in0]
		p2u0 := p2u0Flat[t*in0 : (t+1)*in0]
		p3u0 := p3u0Flat[t*in0 : (t+1)*in0]
		h0Prev := h0Flat[t*H : (t+1)*H]
		c0 := c0Flat[t*H : (t+1)*H]
		z0 := z0Flat[t*H : (t+1)*H]
		clear(du0)
		for j := 0; j < H; j++ {
			dh := 0.5*dhOut[j] + du1[j] + dh0Next[j]
			zj := z0[j]
			dCand[j] = dh * zj
			dz := dh * (c0[j] - h0Prev[j])
			dzPre := dz * zj * (1.0 - zj)
			dhPrev[j] = dh * (1.0 - zj)
			row := j * in0
			for k := 0; k < activeIn0; k++ {
				du0[k] += dzPre * g.L0.Wz[row+k]
			}
			ops += int64(activeIn0*2 + 8)
		}
		dP1 = w.dP1[:activeIn0]
		dP2 = w.dP2[:activeIn0]
		dP3 = w.dP3[:activeIn0]
		clear(dP1)
		clear(dP2)
		clear(dP3)
		for j := 0; j < H; j++ {
			cv := c0[j]
			dp := dCand[j] * (1.0 - cv*cv)
			cbase := j * in0
			for _, i := range cols0[j] {
				idx := cbase + i
				deg := g.L0.Cand.Degree[idx]
				if deg < g.L0.Cand.MaxDegree {
					if deg == 1 {
						promSigned[0][idx] += dp * p2u0[i]
					} else if deg == 2 {
						promSigned[0][idx] += dp * p3u0[i]
					}
					ops += 2
				}
				dP1[i] += dp * g.L0.Cand.A[idx]
				if deg >= 2 {
					dP2[i] += dp * g.L0.Cand.B[idx]
				}
				if deg >= 3 {
					dP3[i] += dp * g.L0.Cand.C[idx]
				}
				ops += int64(deg * 2)
			}
		}
		for i := 0; i < activeIn0; i++ {
			v := u0[i]
			du0[i] += dP1[i] + dP2[i]*(3*v) + dP3[i]*(7.5*v*v-1.5)
		}
		for j := 0; j < H; j++ {
			dh0Next[j] = dhPrev[j] + du0[g.EmbedDim+j]
		}
	}
	g.Compute.EvolveOps += ops

	type promCand struct {
		li  int
		idx int
		mag float64
	}
	cands := make([]promCand, 0)
	eligible := 0
	for li, l := range layers {
		for idx, deg := range l.Degree {
			if deg == 0 {
				continue
			}
			eligible++
			if deg < l.MaxDegree {
				if li == 2 && tokSeen[idx/l.InDim] == 0 {
					continue
				}
				mag := math.Abs(promSigned[li][idx])
				if mag > 0 {
					cands = append(cands, promCand{li: li, idx: idx, mag: mag})
				}
			}
		}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].mag != cands[j].mag {
			return cands[i].mag > cands[j].mag
		}
		if cands[i].li != cands[j].li {
			return cands[i].li < cands[j].li
		}
		return cands[i].idx < cands[j].idx
	})
	budget := int(math.Floor(float64(eligible) * promoteFrac))
	if budget > len(cands) {
		budget = len(cands)
	}
	events := make([]substrate.Event, 0, budget)
	for _, c := range cands[:budget] {
		l := layers[c.li]
		l.Degree[c.idx]++
		if l.Degree[c.idx] == 2 {
			l.B[c.idx] = 0
			l.ResetEdgeDegreeAdam(c.idx, 2)
		} else {
			l.C[c.idx] = 0
			l.ResetEdgeDegreeAdam(c.idx, 3)
		}
		events = append(events, EventOrWrap("promote_degree", c.li, c.idx, l.Degree[c.idx]))
	}
	return events
}

// TrainBudgetBottomUp starts at cheap scalar edges (d_e=1, maxDeg=maxDeg) and
// promotes the top promoteFrac edges at each checkpoint in promoFracs.
func (g *StackedPolyGRU) TrainBudgetBottomUp(
	trainIDs, valIDs []int,
	maxTotalOps int64,
	chunkLen int,
	valInterval int,
	baseLR float64,
	maxDeg uint8,
	promoFracs []float64,
	promotePerPass float64,
) (int, []substrate.Event, error) {
	g.SetActiveDegree(1, maxDeg)
	minLR := baseLR * 0.15
	bestVal, _, _, vops := g.Evaluate(valIDs)
	g.Compute.EvolveOps += vops
	bestSnap := g.Snapshot()

	maxStart := len(trainIDs) - chunkLen - 1
	const batchChunks = 8
	chunks := make([][]int, batchChunks)
	allEvents := make([]substrate.Event, 0)
	nextP := 0
	nextLogPct := 20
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
		var lr float64
		if progress < 0.03 {
			lr = baseLR * (0.1 + 0.9*(progress/0.03))
		} else {
			p := (progress - 0.03) / 0.97
			lr = minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*p))
		}

		_, bops, err := g.ComputeBatchChunkGradients(chunks)
		g.Compute.TrainOps += bops
		if err != nil {
			return steps, allEvents, err
		}
		g.Compute.TrainOps += g.applyAdam(lr)
		steps++

		if len(valIDs) >= 2 && steps%valInterval == 0 && g.Compute.TotalOps() < maxTotalOps {
			v, _, _, eops := g.Evaluate(valIDs)
			g.Compute.EvolveOps += eops
			if substrate.IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = g.Snapshot()
			}
		}

		if nextP < len(promoFracs) && progress >= promoFracs[nextP] {
			evs := g.PromoteTopEdges(valIDs, promotePerPass)
			allEvents = append(allEvents, evs...)
			v, vbpc, _, eops := g.Evaluate(valIDs)
			g.Compute.EvolveOps += eops
			fmt.Printf("    [promote @%2.0f%%] +%d edges -> deg=%v val_bpc=%.4f\n", progress*100, len(evs), g.DegreeHistogram(), vbpc)
			if substrate.IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = g.Snapshot()
			}
			nextP++
		}

		if int(progress*100) >= nextLogPct {
			_, vbpc, _, _ := g.Evaluate(valIDs)
			fmt.Printf("    [%3d%%] step=%4d lr=%.4f val_bpc=%.4f params=%d deg=%v\n",
				nextLogPct, steps, lr, vbpc, g.Parameters(), g.DegreeHistogram())
			nextLogPct += 20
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

// BasisStats reports empirical non-uniformity of hidden activations to test
// whether E[P2(h)] and E[h*P2(h)] drift away from zero inside deep recurrent layers.
type BasisStats struct {
	MeanH0    float64 `json:"mean_h0"`
	StdH0     float64 `json:"std_h0"`
	MeanP2H0  float64 `json:"mean_p2_h0"`
	MeanHP2H0 float64 `json:"mean_h_p2_h0"`
	MeanH1    float64 `json:"mean_h1"`
	StdH1     float64 `json:"std_h1"`
	MeanP2H1  float64 `json:"mean_p2_h1"`
	MeanHP2H1 float64 `json:"mean_h_p2_h1"`
	Samples   int     `json:"samples"`
}

func (g *StackedPolyGRU) MeasureBasisStats(ids []int) BasisStats {
	var s BasisStats
	if len(ids) < 2 {
		return s
	}
	h0 := make([]float64, g.HiddenDim)
	h1 := make([]float64, g.HiddenDim)
	H := g.ActiveHidden
	var sumH0, sqH0, sumP20, sumHP20 float64
	var sumH1, sqH1, sumP21, sumHP21 float64
	n := len(ids) - 1
	for t := 0; t < n; t++ {
		_, _ = g.stepForward(ids[t], h0, h1)
		for j := 0; j < H; j++ {
			v0 := h0[j]
			p20 := 1.5*v0*v0 - 0.5
			sumH0 += v0
			sqH0 += v0 * v0
			sumP20 += p20
			sumHP20 += v0 * p20

			v1 := h1[j]
			p21 := 1.5*v1*v1 - 0.5
			sumH1 += v1
			sqH1 += v1 * v1
			sumP21 += p21
			sumHP21 += v1 * p21
		}
	}
	total := float64(n * H)
	s.Samples = n * H
	s.MeanH0 = sumH0 / total
	s.StdH0 = math.Sqrt(math.Max(0, sqH0/total-s.MeanH0*s.MeanH0))
	s.MeanP2H0 = sumP20 / total
	s.MeanHP2H0 = sumHP20 / total
	s.MeanH1 = sumH1 / total
	s.StdH1 = math.Sqrt(math.Max(0, sqH1/total-s.MeanH1*s.MeanH1))
	s.MeanP2H1 = sumP21 / total
	s.MeanHP2H1 = sumHP21 / total
	return s
}

func (g *StackedPolyGRU) DegreeHistogram() [4]int {
	var h [4]int
	for _, l := range []*substrate.PolyLayer{g.L0.Cand, g.L1.Cand, g.Out} {
		for _, d := range l.Degree {
			if d > 3 {
				d = 3
			}
			h[d]++
		}
	}
	return h
}

func (g *StackedPolyGRU) Parameters() int {
	H := g.ActiveHidden
	l0Wz := H * (g.EmbedDim + H)
	l1Wz := H * (H + H)
	return len(g.Embed) + l0Wz + H + l1Wz + H + g.L0.Cand.Parameters() + g.L1.Cand.Parameters() + g.Out.Parameters()
}

type StackedSnapshot struct {
	ActiveHidden int
	Embed        []float64
	L0Wz, L0Bz   []float64
	L0Cand       substrate.LayerSnapshot
	L1Wz, L1Bz   []float64
	L1Cand       substrate.LayerSnapshot
	Out          substrate.LayerSnapshot
}

func (g *StackedPolyGRU) Snapshot() StackedSnapshot {
	return StackedSnapshot{
		ActiveHidden: g.ActiveHidden,
		Embed:        append([]float64(nil), g.Embed...),
		L0Wz:         append([]float64(nil), g.L0.Wz...),
		L0Bz:         append([]float64(nil), g.L0.Bz...),
		L0Cand:       g.L0.Cand.Snapshot(),
		L1Wz:         append([]float64(nil), g.L1.Wz...),
		L1Bz:         append([]float64(nil), g.L1.Bz...),
		L1Cand:       g.L1.Cand.Snapshot(),
		Out:          g.Out.Snapshot(),
	}
}

func (g *StackedPolyGRU) Restore(s StackedSnapshot) {
	g.ActiveHidden = s.ActiveHidden
	copy(g.Embed, s.Embed)
	copy(g.L0.Wz, s.L0Wz)
	copy(g.L0.Bz, s.L0Bz)
	g.L0.Cand.Restore(s.L0Cand)
	copy(g.L1.Wz, s.L1Wz)
	copy(g.L1.Bz, s.L1Bz)
	g.L1.Cand.Restore(s.L1Cand)
	g.Out.Restore(s.Out)
}

func (g *StackedPolyGRU) Generate(vocab *Vocab, prompt string, maxTokens int, temp float64, topK int, seed int64) (string, []TokenTrace) {
	if temp <= 0 {
		temp = 1.0
	}
	if topK <= 0 || topK > vocab.Size() {
		topK = vocab.Size()
	}
	r := substrate.NewRNG(seed)
	ids := vocab.Encode(prompt)
	h0 := make([]float64, g.HiddenDim)
	h1 := make([]float64, g.HiddenDim)
	var logits []float64
	for _, tok := range ids {
		logits, _ = g.stepForward(tok, h0, h1)
	}
	if len(logits) == 0 {
		logits, _ = g.stepForward(0, h0, h1)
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
		logits, _ = g.stepForward(chosen, h0, h1)
	}
	return vocab.Decode(genIDs), traces
}
