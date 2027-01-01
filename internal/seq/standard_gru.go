package seq

import (
	"fmt"
	"math"
	"sort"
	"sync"

	"unnamed/internal/substrate"
)

// TrueGRUCell implements a standard 2-gate Cho et al. (2014) GRU cell with
// both update gate z_t and reset gate r_t computing r_t * h_{t-1} inside the
// candidate state (introducing multiplicative 2nd-order interactions).
type TrueGRUCell struct {
	InDim int       `json:"in_dim"`
	H     int       `json:"h"`
	Wz    []float64 `json:"wz"` // [H * InDim]
	Uz    []float64 `json:"uz"` // [H * H]
	Bz    []float64 `json:"bz"` // [H]
	Wr    []float64 `json:"wr"` // [H * InDim]
	Ur    []float64 `json:"ur"` // [H * H]
	Br    []float64 `json:"br"` // [H]
	Wh    []float64 `json:"wh"` // [H * InDim]
	Uh    []float64 `json:"uh"` // [H * H]
	Bh    []float64 `json:"bh"` // [H]

	gWz, mWz, vWz []float64
	tWz           []int
	gUz, mUz, vUz []float64
	tUz           []int
	gBz, mBz, vBz []float64
	tBz           []int

	gWr, mWr, vWr []float64
	tWr           []int
	gUr, mUr, vUr []float64
	tUr           []int
	gBr, mBr, vBr []float64
	tBr           []int

	gWh, mWh, vWh []float64
	tWh           []int
	gUh, mUh, vUh []float64
	tUh           []int
	gBh, mBh, vBh []float64
	tBh           []int
}

func newTrueGRUCell(inDim, h int, r *substrate.RNG) *TrueGRUCell {
	inScale := 0.5 / math.Sqrt(float64(inDim+h))
	mk := func(n int, init bool) ([]float64, []float64, []float64, []float64, []int) {
		w := make([]float64, n)
		if init {
			for i := range w {
				w[i] = (r.Float64()*2 - 1) * inScale
			}
		}
		return w, make([]float64, n), make([]float64, n), make([]float64, n), make([]int, n)
	}
	wz, gwz, mwz, vwz, twz := mk(h*inDim, true)
	uz, guz, muz, vuz, tuz := mk(h*h, true)
	bz, gbz, mbz, vbz, tbz := mk(h, false)

	wr, gwr, mwr, vwr, twr := mk(h*inDim, true)
	ur, gur, mur, vur, tur := mk(h*h, true)
	br, gbr, mbr, vbr, tbr := mk(h, false)

	wh, gwh, mwh, vwh, twh := mk(h*inDim, true)
	uh, guh, muh, vuh, tuh := mk(h*h, true)
	bh, gbh, mbh, vbh, tbh := mk(h, false)

	return &TrueGRUCell{
		InDim: inDim, H: h,
		Wz: wz, gWz: gwz, mWz: mwz, vWz: vwz, tWz: twz,
		Uz: uz, gUz: guz, mUz: muz, vUz: vuz, tUz: tuz,
		Bz: bz, gBz: gbz, mBz: mbz, vBz: vbz, tBz: tbz,
		Wr: wr, gWr: gwr, mWr: mwr, vWr: vwr, tWr: twr,
		Ur: ur, gUr: gur, mUr: mur, vUr: vur, tUr: tur,
		Br: br, gBr: gbr, mBr: mbr, vBr: vbr, tBr: tbr,
		Wh: wh, gWh: gwh, mWh: mwh, vWh: vwh, tWh: twh,
		Uh: uh, gUh: guh, mUh: muh, vUh: vuh, tUh: tuh,
		Bh: bh, gBh: gbh, mBh: mbh, vBh: vbh, tBh: tbh,
	}
}

func (c *TrueGRUCell) zeroGrads() {
	clear(c.gWz)
	clear(c.gUz)
	clear(c.gBz)
	clear(c.gWr)
	clear(c.gUr)
	clear(c.gBr)
	clear(c.gWh)
	clear(c.gUh)
	clear(c.gBh)
}

func (c *TrueGRUCell) params() int {
	return 3 * (c.H*c.InDim + c.H*c.H + c.H)
}

type trueGRUCellGrads struct {
	gWz, gUz, gBz []float64
	gWr, gUr, gBr []float64
	gWh, gUh, gBh []float64
}

func newTrueGRUCellGrads(c *TrueGRUCell) trueGRUCellGrads {
	return trueGRUCellGrads{
		gWz: make([]float64, len(c.Wz)), gUz: make([]float64, len(c.Uz)), gBz: make([]float64, c.H),
		gWr: make([]float64, len(c.Wr)), gUr: make([]float64, len(c.Ur)), gBr: make([]float64, c.H),
		gWh: make([]float64, len(c.Wh)), gUh: make([]float64, len(c.Uh)), gBh: make([]float64, c.H),
	}
}

func (g *trueGRUCellGrads) clearAll() {
	clear(g.gWz)
	clear(g.gUz)
	clear(g.gBz)
	clear(g.gWr)
	clear(g.gUr)
	clear(g.gBr)
	clear(g.gWh)
	clear(g.gUh)
	clear(g.gBh)
}

func (c *TrueGRUCell) addGrads(cg trueGRUCellGrads) {
	for i := range cg.gWz {
		c.gWz[i] += cg.gWz[i]
		c.gWr[i] += cg.gWr[i]
		c.gWh[i] += cg.gWh[i]
	}
	for i := range cg.gUz {
		c.gUz[i] += cg.gUz[i]
		c.gUr[i] += cg.gUr[i]
		c.gUh[i] += cg.gUh[i]
	}
	for j := range cg.gBz {
		c.gBz[j] += cg.gBz[j]
		c.gBr[j] += cg.gBr[j]
		c.gBh[j] += cg.gBh[j]
	}
}

func (c *TrueGRUCell) forwardStep(x, hPrev, z, r, rh, cand, hNext []float64) int64 {
	inDim := c.InDim
	H := c.H
	for j := 0; j < H; j++ {
		wrow := j * inDim
		urow := j * H
		zs, rs := c.Bz[j], c.Br[j]
		for k := 0; k < inDim; k++ {
			xk := x[k]
			zs += c.Wz[wrow+k] * xk
			rs += c.Wr[wrow+k] * xk
		}
		for k := 0; k < H; k++ {
			hk := hPrev[k]
			zs += c.Uz[urow+k] * hk
			rs += c.Ur[urow+k] * hk
		}
		z[j] = sigmoid(zs)
		r[j] = sigmoid(rs)
		rh[j] = r[j] * hPrev[j]
	}
	for j := 0; j < H; j++ {
		wrow := j * inDim
		urow := j * H
		hs := c.Bh[j]
		for k := 0; k < inDim; k++ {
			hs += c.Wh[wrow+k] * x[k]
		}
		for k := 0; k < H; k++ {
			hs += c.Uh[urow+k] * rh[k]
		}
		cand[j] = math.Tanh(hs)
		hNext[j] = (1.0-z[j])*hPrev[j] + z[j]*cand[j]
	}
	// Exact ops: 3 gates * 2*(inDim+H)*H + 3H activations (~10 ops) + H (r*h) + 3H (blend)
	return int64(H * (6*(inDim+H) + 34))
}

func (c *TrueGRUCell) backwardStep(
	x, hPrev, z, r, rh, cand, dh, dx, dhPrev []float64,
	cg trueGRUCellGrads,
) int64 {
	inDim := c.InDim
	H := c.H
	drh := make([]float64, H)
	clear(dx)
	clear(dhPrev)

	for j := 0; j < H; j++ {
		dhj := dh[j]
		zj := z[j]
		dCand := dhj * zj
		dhPre := dCand * (1.0 - cand[j]*cand[j])
		dz := dhj * (cand[j] - hPrev[j])
		dzPre := dz * zj * (1.0 - zj)

		dhPrev[j] += dhj * (1.0 - zj)
		cg.gBh[j] += dhPre
		cg.gBz[j] += dzPre

		wrow := j * inDim
		urow := j * H
		for k := 0; k < inDim; k++ {
			xk := x[k]
			cg.gWh[wrow+k] += dhPre * xk
			dx[k] += dhPre * c.Wh[wrow+k]
			cg.gWz[wrow+k] += dzPre * xk
			dx[k] += dzPre * c.Wz[wrow+k]
		}
		for k := 0; k < H; k++ {
			cg.gUh[urow+k] += dhPre * rh[k]
			drh[k] += dhPre * c.Uh[urow+k]
			cg.gUz[urow+k] += dzPre * hPrev[k]
			dhPrev[k] += dzPre * c.Uz[urow+k]
		}
	}

	for j := 0; j < H; j++ {
		dr := drh[j] * hPrev[j]
		dhPrev[j] += drh[j] * r[j]
		drPre := dr * r[j] * (1.0 - r[j])
		cg.gBr[j] += drPre

		wrow := j * inDim
		urow := j * H
		for k := 0; k < inDim; k++ {
			cg.gWr[wrow+k] += drPre * x[k]
			dx[k] += drPre * c.Wr[wrow+k]
		}
		for k := 0; k < H; k++ {
			cg.gUr[urow+k] += drPre * hPrev[k]
			dhPrev[k] += drPre * c.Ur[urow+k]
		}
	}
	return int64(H * (12*(inDim+H) + 20))
}

func (c *TrueGRUCell) applyAdam(lr float64) int64 {
	var ops int64
	ops += adamSlice(c.Wz, c.gWz, c.mWz, c.vWz, c.tWz, lr)
	ops += adamSlice(c.Uz, c.gUz, c.mUz, c.vUz, c.tUz, lr)
	ops += adamSlice(c.Bz, c.gBz, c.mBz, c.vBz, c.tBz, lr)
	ops += adamSlice(c.Wr, c.gWr, c.mWr, c.vWr, c.tWr, lr)
	ops += adamSlice(c.Ur, c.gUr, c.mUr, c.vUr, c.tUr, lr)
	ops += adamSlice(c.Br, c.gBr, c.mBr, c.vBr, c.tBr, lr)
	ops += adamSlice(c.Wh, c.gWh, c.mWh, c.vWh, c.tWh, lr)
	ops += adamSlice(c.Uh, c.gUh, c.mUh, c.vUh, c.tUh, lr)
	ops += adamSlice(c.Bh, c.gBh, c.mBh, c.vBh, c.tBh, lr)
	return ops
}

func adamSlice(w, g, m, v []float64, t []int, lr float64) int64 {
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

// StackedTrueGRU is a 2-layer standard Cho et al. (2014) GRU with residual
// highway h_out = 0.5*(h0 + h1), tanh-bounded embeddings, and linear output head.
type StackedTrueGRU struct {
	VocabSize int                    `json:"vocab_size"`
	EmbedDim  int                    `json:"embed_dim"`
	HiddenDim int                    `json:"hidden_dim"`
	Embed     []float64              `json:"embed"`
	L0        *TrueGRUCell           `json:"l0"`
	L1        *TrueGRUCell           `json:"l1"`
	OutW      []float64              `json:"out_w"` // [V * H]
	OutB      []float64              `json:"out_b"` // [V]
	Compute   substrate.ComputeStats `json:"compute"`

	gEmbed, mEmbed, vEmbed []float64
	tEmbed                 []int
	touched                []bool
	gOutW, mOutW, vOutW    []float64
	tOutW                  []int
	gOutB, mOutB, vOutB    []float64
	tOutB                  []int

	xBuf    []float64
	h0Buf   []float64
	h1Buf   []float64
	hOutBuf []float64
	zTmp    []float64
	rTmp    []float64
	rhTmp   []float64
	cTmp    []float64
	hNext   []float64
	probs   []float64
	workers []*trueGRUWorker
	rng     *substrate.RNG
}

func NewStackedTrueGRU(vocabSize, embedDim, hiddenDim int, seed int64) (*StackedTrueGRU, error) {
	if vocabSize < 2 || embedDim < 1 || hiddenDim < 1 {
		return nil, fmt.Errorf("invalid StackedTrueGRU dims")
	}
	r := substrate.NewRNG(seed)
	embN := vocabSize * embedDim
	embed := make([]float64, embN)
	embScale := 0.5 / math.Sqrt(float64(embedDim))
	for i := range embed {
		embed[i] = (r.Float64()*2 - 1) * embScale
	}
	outN := vocabSize * hiddenDim
	outW := make([]float64, outN)
	outScale := 0.6 / math.Sqrt(float64(hiddenDim))
	for i := range outW {
		outW[i] = (r.Float64()*2 - 1) * outScale
	}
	return &StackedTrueGRU{
		VocabSize: vocabSize,
		EmbedDim:  embedDim,
		HiddenDim: hiddenDim,
		Embed:     embed,
		L0:        newTrueGRUCell(embedDim, hiddenDim, r),
		L1:        newTrueGRUCell(hiddenDim, hiddenDim, r),
		OutW:      outW,
		OutB:      make([]float64, vocabSize),
		gEmbed:    make([]float64, embN),
		mEmbed:    make([]float64, embN),
		vEmbed:    make([]float64, embN),
		tEmbed:    make([]int, embN),
		touched:   make([]bool, vocabSize),
		gOutW:     make([]float64, outN),
		mOutW:     make([]float64, outN),
		vOutW:     make([]float64, outN),
		tOutW:     make([]int, outN),
		gOutB:     make([]float64, vocabSize),
		mOutB:     make([]float64, vocabSize),
		vOutB:     make([]float64, vocabSize),
		tOutB:     make([]int, vocabSize),
		xBuf:      make([]float64, embedDim),
		h0Buf:     make([]float64, hiddenDim),
		h1Buf:     make([]float64, hiddenDim),
		hOutBuf:   make([]float64, hiddenDim),
		zTmp:      make([]float64, hiddenDim),
		rTmp:      make([]float64, hiddenDim),
		rhTmp:     make([]float64, hiddenDim),
		cTmp:      make([]float64, hiddenDim),
		hNext:     make([]float64, hiddenDim),
		probs:     make([]float64, vocabSize),
		rng:       r,
	}, nil
}

func (g *StackedTrueGRU) stepForward(tok int, h0, h1 []float64) ([]float64, int64) {
	if tok < 0 || tok >= g.VocabSize {
		tok = 0
	}
	var ops int64
	ebase := tok * g.EmbedDim
	for d := 0; d < g.EmbedDim; d++ {
		g.xBuf[d] = math.Tanh(g.Embed[ebase+d])
		ops += 10
	}
	ops += g.L0.forwardStep(g.xBuf, h0, g.zTmp, g.rTmp, g.rhTmp, g.cTmp, g.hNext)
	copy(h0, g.hNext)
	ops += g.L1.forwardStep(h0, h1, g.zTmp, g.rTmp, g.rhTmp, g.cTmp, g.hNext)
	copy(h1, g.hNext)

	H := g.HiddenDim
	for j := 0; j < H; j++ {
		g.hOutBuf[j] = 0.5 * (h0[j] + h1[j])
	}
	ops += int64(H * 2)

	logits := make([]float64, g.VocabSize)
	for o := 0; o < g.VocabSize; o++ {
		s := g.OutB[o]
		row := o * H
		for j := 0; j < H; j++ {
			s += g.OutW[row+j] * g.hOutBuf[j]
		}
		logits[o] = s
	}
	ops += int64(g.VocabSize * H * 2)
	return logits, ops
}

func (g *StackedTrueGRU) Evaluate(ids []int) (ce, bpc, acc float64, ops int64) {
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
	return ce / nf, (ce / nf) / math.Ln2, float64(correct) / nf, ops
}

type trueGRUWorker struct {
	loss    float64
	ops     int64
	err     error
	gEmbed  []float64
	touched []bool
	l0      trueGRUCellGrads
	l1      trueGRUCellGrads
	gOutW   []float64
	gOutB   []float64

	xFlat      []float64
	h0Flat     []float64
	z0Flat     []float64
	r0Flat     []float64
	rh0Flat    []float64
	c0Flat     []float64
	h1Flat     []float64
	z1Flat     []float64
	r1Flat     []float64
	rh1Flat    []float64
	c1Flat     []float64
	hOutFlat   []float64
	logitsFlat []float64
	probs      []float64
	dh0Next    []float64
	dh1Next    []float64
	dhOut      []float64
	dh1Tot     []float64
	dh0FromL1  []float64
	dh1Prev    []float64
	dh0Tot     []float64
	dx         []float64
	dh0Prev    []float64
}

func (g *StackedTrueGRU) ensureWorkers(n, T int) {
	H := g.HiddenDim
	D := g.EmbedDim
	V := g.VocabSize
	for len(g.workers) < n {
		g.workers = append(g.workers, &trueGRUWorker{
			gEmbed:    make([]float64, len(g.Embed)),
			touched:   make([]bool, V),
			l0:        newTrueGRUCellGrads(g.L0),
			l1:        newTrueGRUCellGrads(g.L1),
			gOutW:     make([]float64, len(g.OutW)),
			gOutB:     make([]float64, V),
			probs:     make([]float64, V),
			dh0Next:   make([]float64, H),
			dh1Next:   make([]float64, H),
			dhOut:     make([]float64, H),
			dh1Tot:    make([]float64, H),
			dh0FromL1: make([]float64, H),
			dh1Prev:   make([]float64, H),
			dh0Tot:    make([]float64, H),
			dx:        make([]float64, D),
			dh0Prev:   make([]float64, H),
		})
	}
	for i := 0; i < n; i++ {
		w := g.workers[i]
		if cap(w.xFlat) < T*D {
			w.xFlat = make([]float64, T*D)
		}
		if cap(w.h0Flat) < (T+1)*H {
			w.h0Flat = make([]float64, (T+1)*H)
			w.z0Flat = make([]float64, T*H)
			w.r0Flat = make([]float64, T*H)
			w.rh0Flat = make([]float64, T*H)
			w.c0Flat = make([]float64, T*H)
			w.h1Flat = make([]float64, (T+1)*H)
			w.z1Flat = make([]float64, T*H)
			w.r1Flat = make([]float64, T*H)
			w.rh1Flat = make([]float64, T*H)
			w.c1Flat = make([]float64, T*H)
			w.hOutFlat = make([]float64, T*H)
		}
		if cap(w.logitsFlat) < T*V {
			w.logitsFlat = make([]float64, T*V)
		}
	}
}

func (g *StackedTrueGRU) computeChunkInto(w *trueGRUWorker, chunk []int, batchScale float64) {
	w.loss, w.ops, w.err = 0, 0, nil
	clear(w.gEmbed)
	clear(w.touched)
	w.l0.clearAll()
	w.l1.clearAll()
	clear(w.gOutW)
	clear(w.gOutB)

	T := len(chunk) - 1
	H := g.HiddenDim
	D := g.EmbedDim
	V := g.VocabSize
	xFlat := w.xFlat[:T*D]
	h0Flat := w.h0Flat[:(T+1)*H]
	clear(h0Flat[:H])
	z0Flat := w.z0Flat[:T*H]
	r0Flat := w.r0Flat[:T*H]
	rh0Flat := w.rh0Flat[:T*H]
	c0Flat := w.c0Flat[:T*H]
	h1Flat := w.h1Flat[:(T+1)*H]
	clear(h1Flat[:H])
	z1Flat := w.z1Flat[:T*H]
	r1Flat := w.r1Flat[:T*H]
	rh1Flat := w.rh1Flat[:T*H]
	c1Flat := w.c1Flat[:T*H]
	hOutFlat := w.hOutFlat[:T*H]
	logitsFlat := w.logitsFlat[:T*V]
	probs := w.probs

	var ops int64
	totalLoss := 0.0
	invT := batchScale / float64(T)

	for t := 0; t < T; t++ {
		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		x := xFlat[t*D : (t+1)*D]
		ebase := tok * D
		for d := 0; d < D; d++ {
			x[d] = math.Tanh(g.Embed[ebase+d])
			ops += 10
		}
		h0Prev := h0Flat[t*H : (t+1)*H]
		h0Next := h0Flat[(t+1)*H : (t+2)*H]
		ops += g.L0.forwardStep(x, h0Prev, z0Flat[t*H:(t+1)*H], r0Flat[t*H:(t+1)*H], rh0Flat[t*H:(t+1)*H], c0Flat[t*H:(t+1)*H], h0Next)

		h1Prev := h1Flat[t*H : (t+1)*H]
		h1Next := h1Flat[(t+1)*H : (t+2)*H]
		ops += g.L1.forwardStep(h0Next, h1Prev, z1Flat[t*H:(t+1)*H], r1Flat[t*H:(t+1)*H], rh1Flat[t*H:(t+1)*H], c1Flat[t*H:(t+1)*H], h1Next)

		hOut := hOutFlat[t*H : (t+1)*H]
		for j := 0; j < H; j++ {
			hOut[j] = 0.5 * (h0Next[j] + h1Next[j])
		}
		ops += int64(H * 2)

		logits := logitsFlat[t*V : (t+1)*V]
		for o := 0; o < V; o++ {
			s := g.OutB[o]
			row := o * H
			for j := 0; j < H; j++ {
				s += g.OutW[row+j] * hOut[j]
			}
			logits[o] = s
		}
		ops += int64(V * H * 2)
		ops += softmaxProbs(logits, probs)
		p := probs[chunk[t+1]]
		if p < 1e-15 {
			p = 1e-15
		}
		totalLoss += -math.Log(p) * invT
	}

	clear(w.dh0Next)
	clear(w.dh1Next)
	for t := T - 1; t >= 0; t-- {
		logits := logitsFlat[t*V : (t+1)*V]
		hOut := hOutFlat[t*H : (t+1)*H]
		ops += softmaxProbs(logits, probs)
		clear(w.dhOut)
		target := chunk[t+1]
		for o := 0; o < V; o++ {
			dp := probs[o] * invT
			if o == target {
				dp -= invT
			}
			w.gOutB[o] += dp
			row := o * H
			for j := 0; j < H; j++ {
				w.gOutW[row+j] += dp * hOut[j]
				w.dhOut[j] += dp * g.OutW[row+j]
			}
		}
		ops += int64(V * H * 4)

		for j := 0; j < H; j++ {
			w.dh1Tot[j] = 0.5*w.dhOut[j] + w.dh1Next[j]
		}
		h0Next := h0Flat[(t+1)*H : (t+2)*H]
		ops += g.L1.backwardStep(
			h0Next, h1Flat[t*H:(t+1)*H], z1Flat[t*H:(t+1)*H], r1Flat[t*H:(t+1)*H], rh1Flat[t*H:(t+1)*H], c1Flat[t*H:(t+1)*H],
			w.dh1Tot, w.dh0FromL1, w.dh1Prev, w.l1,
		)
		copy(w.dh1Next, w.dh1Prev)

		for j := 0; j < H; j++ {
			w.dh0Tot[j] = 0.5*w.dhOut[j] + w.dh0FromL1[j] + w.dh0Next[j]
		}
		x := xFlat[t*D : (t+1)*D]
		ops += g.L0.backwardStep(
			x, h0Flat[t*H:(t+1)*H], z0Flat[t*H:(t+1)*H], r0Flat[t*H:(t+1)*H], rh0Flat[t*H:(t+1)*H], c0Flat[t*H:(t+1)*H],
			w.dh0Tot, w.dx, w.dh0Prev, w.l0,
		)
		copy(w.dh0Next, w.dh0Prev)

		tok := chunk[t]
		if tok < 0 || tok >= V {
			tok = 0
		}
		w.touched[tok] = true
		ebase := tok * D
		for d := 0; d < D; d++ {
			y := x[d]
			w.gEmbed[ebase+d] += w.dx[d] * (1.0 - y*y)
			ops += 4
		}
	}
	w.loss = totalLoss
	w.ops = ops
}

func (g *StackedTrueGRU) ComputeBatchChunkGradients(chunks [][]int) (float64, int64, error) {
	if len(chunks) == 0 {
		return 0, 0, fmt.Errorf("empty chunk batch")
	}
	clear(g.gEmbed)
	clear(g.touched)
	g.L0.zeroGrads()
	g.L1.zeroGrads()
	clear(g.gOutW)
	clear(g.gOutB)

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
		g.L0.addGrads(w.l0)
		g.L1.addGrads(w.l1)
		for i := range g.gOutW {
			g.gOutW[i] += w.gOutW[i]
		}
		for o := range g.gOutB {
			g.gOutB[o] += w.gOutB[o]
		}
	}
	return totalLoss, totalOps, nil
}

func (g *StackedTrueGRU) clipGradients(maxNorm float64) {
	sumSq := 0.0
	addSq := func(s []float64) {
		for _, v := range s {
			sumSq += v * v
		}
	}
	addSq(g.gEmbed)
	addSq(g.gOutW)
	addSq(g.gOutB)
	for _, c := range []*TrueGRUCell{g.L0, g.L1} {
		addSq(c.gWz)
		addSq(c.gUz)
		addSq(c.gBz)
		addSq(c.gWr)
		addSq(c.gUr)
		addSq(c.gBr)
		addSq(c.gWh)
		addSq(c.gUh)
		addSq(c.gBh)
	}
	norm := math.Sqrt(sumSq)
	if norm <= maxNorm || !substrate.IsFinite(norm) {
		return
	}
	scale := maxNorm / norm
	mul := func(s []float64) {
		for i := range s {
			s[i] *= scale
		}
	}
	mul(g.gEmbed)
	mul(g.gOutW)
	mul(g.gOutB)
	for _, c := range []*TrueGRUCell{g.L0, g.L1} {
		mul(c.gWz)
		mul(c.gUz)
		mul(c.gBz)
		mul(c.gWr)
		mul(c.gUr)
		mul(c.gBr)
		mul(c.gWh)
		mul(c.gUh)
		mul(c.gBh)
	}
}

func (g *StackedTrueGRU) applyAdam(lr float64) int64 {
	g.clipGradients(2.0)
	var ops int64
	ops += g.L0.applyAdam(lr)
	ops += g.L1.applyAdam(lr)
	ops += adamSlice(g.OutW, g.gOutW, g.mOutW, g.vOutW, g.tOutW, lr)
	ops += adamSlice(g.OutB, g.gOutB, g.mOutB, g.vOutB, g.tOutB, lr)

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

func (g *StackedTrueGRU) TrainBudget(
	trainIDs, valIDs []int,
	maxTotalOps int64,
	chunkLen int,
	valInterval int,
	baseLR float64,
) (int, error) {
	minLR := baseLR * 0.15
	bestVal, _, _, vops := g.Evaluate(valIDs)
	g.Compute.EvolveOps += vops
	bestSnap := g.Snapshot()

	maxStart := len(trainIDs) - chunkLen - 1
	const batchChunks = 8
	chunks := make([][]int, batchChunks)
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
			return steps, err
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

		if int(progress*100) >= nextLogPct {
			_, vbpc, _, _ := g.Evaluate(valIDs)
			fmt.Printf("    [%3d%%] step=%4d lr=%.4f val_bpc=%.4f params=%d\n", nextLogPct, steps, lr, vbpc, g.Parameters())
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
	return steps, nil
}

func (g *StackedTrueGRU) Parameters() int {
	return len(g.Embed) + g.L0.params() + g.L1.params() + len(g.OutW) + len(g.OutB)
}

func (g *StackedTrueGRU) DegreeHistogram() [4]int {
	return [4]int{0, 0, 0, 0}
}

type trueGRUSnapshot struct {
	Embed                      []float64
	OutW, OutB                 []float64
	L0Wz, L0Uz, L0Bz           []float64
	L0Wr, L0Ur, L0Br           []float64
	L0Wh, L0Uh, L0Bh           []float64
	L1Wz, L1Uz, L1Bz           []float64
	L1Wr, L1Ur, L1Br           []float64
	L1Wh, L1Uh, L1Bh           []float64
}

func (g *StackedTrueGRU) Snapshot() trueGRUSnapshot {
	cp := func(s []float64) []float64 { return append([]float64(nil), s...) }
	return trueGRUSnapshot{
		Embed: cp(g.Embed), OutW: cp(g.OutW), OutB: cp(g.OutB),
		L0Wz: cp(g.L0.Wz), L0Uz: cp(g.L0.Uz), L0Bz: cp(g.L0.Bz),
		L0Wr: cp(g.L0.Wr), L0Ur: cp(g.L0.Ur), L0Br: cp(g.L0.Br),
		L0Wh: cp(g.L0.Wh), L0Uh: cp(g.L0.Uh), L0Bh: cp(g.L0.Bh),
		L1Wz: cp(g.L1.Wz), L1Uz: cp(g.L1.Uz), L1Bz: cp(g.L1.Bz),
		L1Wr: cp(g.L1.Wr), L1Ur: cp(g.L1.Ur), L1Br: cp(g.L1.Br),
		L1Wh: cp(g.L1.Wh), L1Uh: cp(g.L1.Uh), L1Bh: cp(g.L1.Bh),
	}
}

func (g *StackedTrueGRU) Restore(s trueGRUSnapshot) {
	copy(g.Embed, s.Embed)
	copy(g.OutW, s.OutW)
	copy(g.OutB, s.OutB)
	copy(g.L0.Wz, s.L0Wz)
	copy(g.L0.Uz, s.L0Uz)
	copy(g.L0.Bz, s.L0Bz)
	copy(g.L0.Wr, s.L0Wr)
	copy(g.L0.Ur, s.L0Ur)
	copy(g.L0.Br, s.L0Br)
	copy(g.L0.Wh, s.L0Wh)
	copy(g.L0.Uh, s.L0Uh)
	copy(g.L0.Bh, s.L0Bh)
	copy(g.L1.Wz, s.L1Wz)
	copy(g.L1.Uz, s.L1Uz)
	copy(g.L1.Bz, s.L1Bz)
	copy(g.L1.Wr, s.L1Wr)
	copy(g.L1.Ur, s.L1Ur)
	copy(g.L1.Br, s.L1Br)
	copy(g.L1.Wh, s.L1Wh)
	copy(g.L1.Uh, s.L1Uh)
	copy(g.L1.Bh, s.L1Bh)
}

func (g *StackedTrueGRU) Generate(vocab *Vocab, prompt string, maxTokens int, temp float64, topK int, seed int64) (string, []TokenTrace) {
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
