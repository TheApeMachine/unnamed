package seq

import (
	"fmt"
	"math"
	"sort"
	"sync"

	"unnamed/internal/substrate"
)

// SparseMat stores a [Rows x Cols] weight matrix with an explicit binary mask
// and pre-indexed row adjacency lists so forward, backward, and Adam touch only
// active connections (genuine O(nnz) FLOPs and CPU speedup).
type SparseMat struct {
	Rows    int       `json:"rows"`
	Cols    int       `json:"cols"`
	Data    []float64 `json:"data"`
	Mask    []bool    `json:"mask"`
	Active  []int     `json:"-"`
	RowsIdx [][]int   `json:"-"` // column indices for each row
}

func newSparseMat(rows, cols int, density float64, scale float64, r *substrate.RNG) *SparseMat {
	n := rows * cols
	if density < 0 {
		density = 0
	}
	if density > 1 {
		density = 1
	}
	data := make([]float64, n)
	mask := make([]bool, n)

	// Exact target nnz with deterministic shuffle so every matrix hits the requested density.
	target := int(math.Round(float64(n) * density))
	if target < 1 && n > 0 {
		target = 1
	}
	perm := make([]int, n)
	for i := 0; i < n; i++ {
		perm[i] = i
	}
	for i := n - 1; i > 0; i-- {
		j := r.Intn(i + 1)
		perm[i], perm[j] = perm[j], perm[i]
	}
	// Fan-in scaled init accounting for sparsity (sqrt(1/density)) so variance stays matched to dense.
	effScale := scale
	if density > 0 && density < 1 {
		effScale = scale / math.Sqrt(density)
	}
	for k := 0; k < target; k++ {
		idx := perm[k]
		mask[idx] = true
		data[idx] = (r.Float64()*2 - 1) * effScale
	}
	m := &SparseMat{
		Rows: rows,
		Cols: cols,
		Data: data,
		Mask: mask,
	}
	m.RebuildIndex()
	return m
}

func (m *SparseMat) RebuildIndex() {
	m.Active = m.Active[:0]
	if len(m.RowsIdx) != m.Rows {
		m.RowsIdx = make([][]int, m.Rows)
	} else {
		for j := 0; j < m.Rows; j++ {
			m.RowsIdx[j] = m.RowsIdx[j][:0]
		}
	}
	for j := 0; j < m.Rows; j++ {
		base := j * m.Cols
		for k := 0; k < m.Cols; k++ {
			idx := base + k
			if m.Mask[idx] {
				m.Active = append(m.Active, idx)
				m.RowsIdx[j] = append(m.RowsIdx[j], k)
			}
		}
	}
}

func (m *SparseMat) ActiveCount() int {
	return len(m.Active)
}

func (m *SparseMat) TotalCount() int {
	return m.Rows * m.Cols
}

// SparseTrueGRUCell is a 2-gate Cho et al. (2014) GRU cell with explicit
// sparse masks on all six weight matrices (Wz, Uz, Wr, Ur, Wh, Uh).
type SparseTrueGRUCell struct {
	InDim int        `json:"in_dim"`
	H     int        `json:"h"`
	Wz    *SparseMat `json:"wz"`
	Uz    *SparseMat `json:"uz"`
	Bz    []float64  `json:"bz"`
	Wr    *SparseMat `json:"wr"`
	Ur    *SparseMat `json:"ur"`
	Br    []float64  `json:"br"`
	Wh    *SparseMat `json:"wh"`
	Uh    *SparseMat `json:"uh"`
	Bh    []float64  `json:"bh"`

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

func newSparseTrueGRUCell(inDim, h int, density float64, r *substrate.RNG) *SparseTrueGRUCell {
	inScale := 0.5 / math.Sqrt(float64(inDim+h))
	mkBufs := func(n int) ([]float64, []float64, []float64, []int) {
		return make([]float64, n), make([]float64, n), make([]float64, n), make([]int, n)
	}
	gwz, mwz, vwz, twz := mkBufs(h * inDim)
	guz, muz, vuz, tuz := mkBufs(h * h)
	gbz, mbz, vbz, tbz := mkBufs(h)

	gwr, mwr, vwr, twr := mkBufs(h * inDim)
	gur, mur, vur, tur := mkBufs(h * h)
	gbr, mbr, vbr, tbr := mkBufs(h)

	gwh, mwh, vwh, twh := mkBufs(h * inDim)
	guh, muh, vuh, tuh := mkBufs(h * h)
	gbh, mbh, vbh, tbh := mkBufs(h)

	return &SparseTrueGRUCell{
		InDim: inDim, H: h,
		Wz: newSparseMat(h, inDim, density, inScale, r), gWz: gwz, mWz: mwz, vWz: vwz, tWz: twz,
		Uz: newSparseMat(h, h, density, inScale, r), gUz: guz, mUz: muz, vUz: vuz, tUz: tuz,
		Bz: make([]float64, h), gBz: gbz, mBz: mbz, vBz: vbz, tBz: tbz,
		Wr: newSparseMat(h, inDim, density, inScale, r), gWr: gwr, mWr: mwr, vWr: vwr, tWr: twr,
		Ur: newSparseMat(h, h, density, inScale, r), gUr: gur, mUr: mur, vUr: vur, tUr: tur,
		Br: make([]float64, h), gBr: gbr, mBr: mbr, vBr: vbr, tBr: tbr,
		Wh: newSparseMat(h, inDim, density, inScale, r), gWh: gwh, mWh: mwh, vWh: vwh, tWh: twh,
		Uh: newSparseMat(h, h, density, inScale, r), gUh: guh, mUh: muh, vUh: vuh, tUh: tuh,
		Bh: make([]float64, h), gBh: gbh, mBh: mbh, vBh: vbh, tBh: tbh,
	}
}

func (c *SparseTrueGRUCell) rebuildIndices() {
	c.Wz.RebuildIndex()
	c.Uz.RebuildIndex()
	c.Wr.RebuildIndex()
	c.Ur.RebuildIndex()
	c.Wh.RebuildIndex()
	c.Uh.RebuildIndex()
}

func (c *SparseTrueGRUCell) activeParams() int {
	return c.Wz.ActiveCount() + c.Uz.ActiveCount() + c.H +
		c.Wr.ActiveCount() + c.Ur.ActiveCount() + c.H +
		c.Wh.ActiveCount() + c.Uh.ActiveCount() + c.H
}

func (c *SparseTrueGRUCell) zeroGrads() {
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

func (c *SparseTrueGRUCell) addGrads(cg trueGRUCellGrads) {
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

func (c *SparseTrueGRUCell) forwardStep(x, hPrev, z, r, rh, cand, hNext []float64) int64 {
	inDim := c.InDim
	H := c.H
	var nnz int64

	for j := 0; j < H; j++ {
		wrow := j * inDim
		urow := j * H
		zs := c.Bz[j]
		for _, k := range c.Wz.RowsIdx[j] {
			zs += c.Wz.Data[wrow+k] * x[k]
		}
		for _, k := range c.Uz.RowsIdx[j] {
			zs += c.Uz.Data[urow+k] * hPrev[k]
		}
		rs := c.Br[j]
		for _, k := range c.Wr.RowsIdx[j] {
			rs += c.Wr.Data[wrow+k] * x[k]
		}
		for _, k := range c.Ur.RowsIdx[j] {
			rs += c.Ur.Data[urow+k] * hPrev[k]
		}
		nnz += int64(len(c.Wz.RowsIdx[j]) + len(c.Uz.RowsIdx[j]) + len(c.Wr.RowsIdx[j]) + len(c.Ur.RowsIdx[j]))
		z[j] = sigmoid(zs)
		r[j] = sigmoid(rs)
		rh[j] = r[j] * hPrev[j]
	}
	for j := 0; j < H; j++ {
		wrow := j * inDim
		urow := j * H
		hs := c.Bh[j]
		for _, k := range c.Wh.RowsIdx[j] {
			hs += c.Wh.Data[wrow+k] * x[k]
		}
		for _, k := range c.Uh.RowsIdx[j] {
			hs += c.Uh.Data[urow+k] * rh[k]
		}
		nnz += int64(len(c.Wh.RowsIdx[j]) + len(c.Uh.RowsIdx[j]))
		cand[j] = math.Tanh(hs)
		hNext[j] = (1.0-z[j])*hPrev[j] + z[j]*cand[j]
	}
	return 2*nnz + int64(H*34)
}

func (c *SparseTrueGRUCell) backwardStep(
	x, hPrev, z, r, rh, cand, dh, dx, dhPrev, drh []float64,
	cg trueGRUCellGrads,
	denseGrads bool,
) int64 {
	inDim := c.InDim
	H := c.H
	clear(drh)
	clear(dx)
	clear(dhPrev)
	var nnz int64

	for j := 0; j < H; j++ {
		dhj := dh[j]
		zj := z[j]
		dhPre := dhj * zj * (1.0 - cand[j]*cand[j])
		dzPre := dhj * (cand[j] - hPrev[j]) * zj * (1.0 - zj)

		dhPrev[j] += dhj * (1.0 - zj)
		cg.gBh[j] += dhPre
		cg.gBz[j] += dzPre

		wrow := j * inDim
		urow := j * H

		if denseGrads {
			for k := 0; k < inDim; k++ {
				xk := x[k]
				cg.gWh[wrow+k] += dhPre * xk
				if c.Wh.Mask[wrow+k] {
					dx[k] += dhPre * c.Wh.Data[wrow+k]
				}
				cg.gWz[wrow+k] += dzPre * xk
				if c.Wz.Mask[wrow+k] {
					dx[k] += dzPre * c.Wz.Data[wrow+k]
				}
			}
			for k := 0; k < H; k++ {
				cg.gUh[urow+k] += dhPre * rh[k]
				if c.Uh.Mask[urow+k] {
					drh[k] += dhPre * c.Uh.Data[urow+k]
				}
				cg.gUz[urow+k] += dzPre * hPrev[k]
				if c.Uz.Mask[urow+k] {
					dhPrev[k] += dzPre * c.Uz.Data[urow+k]
				}
			}
			nnz += int64(2 * (inDim + H))
		} else {
			for _, k := range c.Wh.RowsIdx[j] {
				cg.gWh[wrow+k] += dhPre * x[k]
				dx[k] += dhPre * c.Wh.Data[wrow+k]
			}
			for _, k := range c.Wz.RowsIdx[j] {
				cg.gWz[wrow+k] += dzPre * x[k]
				dx[k] += dzPre * c.Wz.Data[wrow+k]
			}
			for _, k := range c.Uh.RowsIdx[j] {
				cg.gUh[urow+k] += dhPre * rh[k]
				drh[k] += dhPre * c.Uh.Data[urow+k]
			}
			for _, k := range c.Uz.RowsIdx[j] {
				cg.gUz[urow+k] += dzPre * hPrev[k]
				dhPrev[k] += dzPre * c.Uz.Data[urow+k]
			}
			nnz += int64(len(c.Wh.RowsIdx[j]) + len(c.Wz.RowsIdx[j]) + len(c.Uh.RowsIdx[j]) + len(c.Uz.RowsIdx[j]))
		}
	}

	for j := 0; j < H; j++ {
		dr := drh[j] * hPrev[j]
		dhPrev[j] += drh[j] * r[j]
		drPre := dr * r[j] * (1.0 - r[j])
		cg.gBr[j] += drPre

		wrow := j * inDim
		urow := j * H
		if denseGrads {
			for k := 0; k < inDim; k++ {
				cg.gWr[wrow+k] += drPre * x[k]
				if c.Wr.Mask[wrow+k] {
					dx[k] += drPre * c.Wr.Data[wrow+k]
				}
			}
			for k := 0; k < H; k++ {
				cg.gUr[urow+k] += drPre * hPrev[k]
				if c.Ur.Mask[urow+k] {
					dhPrev[k] += drPre * c.Ur.Data[urow+k]
				}
			}
			nnz += int64(inDim + H)
		} else {
			for _, k := range c.Wr.RowsIdx[j] {
				cg.gWr[wrow+k] += drPre * x[k]
				dx[k] += drPre * c.Wr.Data[wrow+k]
			}
			for _, k := range c.Ur.RowsIdx[j] {
				cg.gUr[urow+k] += drPre * hPrev[k]
				dhPrev[k] += drPre * c.Ur.Data[urow+k]
			}
			nnz += int64(len(c.Wr.RowsIdx[j]) + len(c.Ur.RowsIdx[j]))
		}
	}
	return 4*nnz + int64(H*20)
}

func adamSparse(m *SparseMat, g, mom, vel []float64, t []int, lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	for _, idx := range m.Active {
		t[idx]++
		gi := g[idx]
		mom[idx] = beta1*mom[idx] + (1-beta1)*gi
		vel[idx] = beta2*vel[idx] + (1-beta2)*gi*gi
		mh := mom[idx] / (1 - math.Pow(beta1, float64(t[idx])))
		vh := vel[idx] / (1 - math.Pow(beta2, float64(t[idx])))
		m.Data[idx] -= lr * mh / (math.Sqrt(vh) + eps)
	}
	return int64(len(m.Active) * 10)
}

func (c *SparseTrueGRUCell) applyAdam(lr float64) int64 {
	var ops int64
	ops += adamSparse(c.Wz, c.gWz, c.mWz, c.vWz, c.tWz, lr)
	ops += adamSparse(c.Uz, c.gUz, c.mUz, c.vUz, c.tUz, lr)
	ops += adamSlice(c.Bz, c.gBz, c.mBz, c.vBz, c.tBz, lr)
	ops += adamSparse(c.Wr, c.gWr, c.mWr, c.vWr, c.tWr, lr)
	ops += adamSparse(c.Ur, c.gUr, c.mUr, c.vUr, c.tUr, lr)
	ops += adamSlice(c.Br, c.gBr, c.mBr, c.vBr, c.tBr, lr)
	ops += adamSparse(c.Wh, c.gWh, c.mWh, c.vWh, c.tWh, lr)
	ops += adamSparse(c.Uh, c.gUh, c.mUh, c.vUh, c.tUh, lr)
	ops += adamSlice(c.Bh, c.gBh, c.mBh, c.vBh, c.tBh, lr)
	return ops
}

func rewireRigLMat(m *SparseMat, g, mom, vel []float64, t []int, frac float64) (swapped int, ops int64) {
	if frac <= 0 {
		return 0, 0
	}
	type scored struct {
		idx   int
		score float64
	}
	active := make([]scored, 0, len(m.Active))
	inactive := make([]scored, 0, m.TotalCount()-len(m.Active))
	for i := 0; i < m.TotalCount(); i++ {
		if m.Mask[i] {
			active = append(active, scored{idx: i, score: math.Abs(m.Data[i])})
		} else {
			inactive = append(inactive, scored{idx: i, score: math.Abs(g[i])})
		}
	}
	k := int(math.Round(float64(len(active)) * frac))
	if k > len(active)-1 {
		k = len(active) - 1
	}
	if k > len(inactive) {
		k = len(inactive)
	}
	if k <= 0 {
		return 0, 0
	}
	sort.Slice(active, func(i, j int) bool {
		if active[i].score != active[j].score {
			return active[i].score < active[j].score // smallest |w| dropped first
		}
		return active[i].idx < active[j].idx
	})
	sort.Slice(inactive, func(i, j int) bool {
		if inactive[i].score != inactive[j].score {
			return inactive[i].score > inactive[j].score // largest |g| grown first
		}
		return inactive[i].idx < inactive[j].idx
	})
	for i := 0; i < k; i++ {
		dropIdx := active[i].idx
		growIdx := inactive[i].idx
		m.Mask[dropIdx] = false
		m.Data[dropIdx] = 0
		mom[dropIdx] = 0
		vel[dropIdx] = 0
		t[dropIdx] = 0

		m.Mask[growIdx] = true
		m.Data[growIdx] = 0 // zero-init: function-preserving growth!
		mom[growIdx] = 0
		vel[growIdx] = 0
		t[growIdx] = 0
	}
	m.RebuildIndex()
	// Account for scoring + sorting ops honestly.
	ops = int64(float64(m.TotalCount()) * math.Log2(float64(m.TotalCount()+2)))
	return k, ops
}

func (c *SparseTrueGRUCell) rewireRigL(frac float64) (swapped int, ops int64) {
	s, o := rewireRigLMat(c.Wz, c.gWz, c.mWz, c.vWz, c.tWz, frac)
	swapped, ops = swapped+s, ops+o
	s, o = rewireRigLMat(c.Uz, c.gUz, c.mUz, c.vUz, c.tUz, frac)
	swapped, ops = swapped+s, ops+o
	s, o = rewireRigLMat(c.Wr, c.gWr, c.mWr, c.vWr, c.tWr, frac)
	swapped, ops = swapped+s, ops+o
	s, o = rewireRigLMat(c.Ur, c.gUr, c.mUr, c.vUr, c.tUr, frac)
	swapped, ops = swapped+s, ops+o
	s, o = rewireRigLMat(c.Wh, c.gWh, c.mWh, c.vWh, c.tWh, frac)
	swapped, ops = swapped+s, ops+o
	s, o = rewireRigLMat(c.Uh, c.gUh, c.mUh, c.vUh, c.tUh, frac)
	swapped, ops = swapped+s, ops+o
	return swapped, ops
}

// SparseStackedTrueGRU is a 2-layer Cho et al. (2014) GRU with masked sparse
// recurrent/input matrices supporting both static sparsity and dynamic RigL
// rewiring (drop smallest |w|, grow largest |g| initialized to zero).
type SparseStackedTrueGRU struct {
	VocabSize int                    `json:"vocab_size"`
	EmbedDim  int                    `json:"embed_dim"`
	HiddenDim int                    `json:"hidden_dim"`
	Density   float64                `json:"density"`
	Embed     []float64              `json:"embed"`
	L0        *SparseTrueGRUCell     `json:"l0"`
	L1        *SparseTrueGRUCell     `json:"l1"`
	OutW      []float64              `json:"out_w"`
	OutB      []float64              `json:"out_b"`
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
	workers []*sparseTrueGRUWorker
	rng     *substrate.RNG
}

func NewSparseStackedTrueGRU(vocabSize, embedDim, hiddenDim int, density float64, seed int64) (*SparseStackedTrueGRU, error) {
	if vocabSize < 2 || embedDim < 1 || hiddenDim < 1 || density <= 0 || density > 1 {
		return nil, fmt.Errorf("invalid SparseStackedTrueGRU config")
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
	return &SparseStackedTrueGRU{
		VocabSize: vocabSize,
		EmbedDim:  embedDim,
		HiddenDim: hiddenDim,
		Density:   density,
		Embed:     embed,
		L0:        newSparseTrueGRUCell(embedDim, hiddenDim, density, r),
		L1:        newSparseTrueGRUCell(hiddenDim, hiddenDim, density, r),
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

func (g *SparseStackedTrueGRU) RebuildIndices() {
	g.L0.rebuildIndices()
	g.L1.rebuildIndices()
}

func (g *SparseStackedTrueGRU) Parameters() int {
	return len(g.Embed) + g.L0.activeParams() + g.L1.activeParams() + len(g.OutW) + len(g.OutB)
}

func (g *SparseStackedTrueGRU) DegreeHistogram() [4]int {
	active := g.L0.Wz.ActiveCount() + g.L0.Uz.ActiveCount() + g.L0.Wr.ActiveCount() + g.L0.Ur.ActiveCount() + g.L0.Wh.ActiveCount() + g.L0.Uh.ActiveCount() +
		g.L1.Wz.ActiveCount() + g.L1.Uz.ActiveCount() + g.L1.Wr.ActiveCount() + g.L1.Ur.ActiveCount() + g.L1.Wh.ActiveCount() + g.L1.Uh.ActiveCount()
	total := g.L0.Wz.TotalCount() + g.L0.Uz.TotalCount() + g.L0.Wr.TotalCount() + g.L0.Ur.TotalCount() + g.L0.Wh.TotalCount() + g.L0.Uh.TotalCount() +
		g.L1.Wz.TotalCount() + g.L1.Uz.TotalCount() + g.L1.Wr.TotalCount() + g.L1.Ur.TotalCount() + g.L1.Wh.TotalCount() + g.L1.Uh.TotalCount()
	return [4]int{total - active, active, 0, 0}
}

func (g *SparseStackedTrueGRU) stepForward(tok int, h0, h1 []float64) ([]float64, int64) {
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

func (g *SparseStackedTrueGRU) Evaluate(ids []int) (ce, bpc, acc float64, ops int64) {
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

type sparseTrueGRUWorker struct {
	loss       float64
	ops        int64
	gEmbed     []float64
	touched    []bool
	l0         trueGRUCellGrads
	l1         trueGRUCellGrads
	gOutW      []float64
	gOutB      []float64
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
	drh        []float64
}

func makeSparseCellGrads(c *SparseTrueGRUCell) trueGRUCellGrads {
	return trueGRUCellGrads{
		gWz: make([]float64, c.Wz.TotalCount()), gUz: make([]float64, c.Uz.TotalCount()), gBz: make([]float64, c.H),
		gWr: make([]float64, c.Wr.TotalCount()), gUr: make([]float64, c.Ur.TotalCount()), gBr: make([]float64, c.H),
		gWh: make([]float64, c.Wh.TotalCount()), gUh: make([]float64, c.Uh.TotalCount()), gBh: make([]float64, c.H),
	}
}

func (g *SparseStackedTrueGRU) ensureWorkers(n, T int) {
	H := g.HiddenDim
	D := g.EmbedDim
	V := g.VocabSize
	for len(g.workers) < n {
		g.workers = append(g.workers, &sparseTrueGRUWorker{
			gEmbed:    make([]float64, len(g.Embed)),
			touched:   make([]bool, V),
			l0:        makeSparseCellGrads(g.L0),
			l1:        makeSparseCellGrads(g.L1),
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
			drh:       make([]float64, H),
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

func (g *SparseStackedTrueGRU) computeChunkInto(w *sparseTrueGRUWorker, chunk []int, batchScale float64, denseGrads bool) {
	w.loss, w.ops = 0, 0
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
			w.dh1Tot, w.dh0FromL1, w.dh1Prev, w.drh, w.l1, denseGrads,
		)
		copy(w.dh1Next, w.dh1Prev)

		for j := 0; j < H; j++ {
			w.dh0Tot[j] = 0.5*w.dhOut[j] + w.dh0FromL1[j] + w.dh0Next[j]
		}
		x := xFlat[t*D : (t+1)*D]
		ops += g.L0.backwardStep(
			x, h0Flat[t*H:(t+1)*H], z0Flat[t*H:(t+1)*H], r0Flat[t*H:(t+1)*H], rh0Flat[t*H:(t+1)*H], c0Flat[t*H:(t+1)*H],
			w.dh0Tot, w.dx, w.dh0Prev, w.drh, w.l0, denseGrads,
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

func (g *SparseStackedTrueGRU) ComputeBatchChunkGradients(chunks [][]int, denseGrads bool) (float64, int64, error) {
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
		g.computeChunkInto(g.workers[0], chunks[0], 1.0, denseGrads)
	} else {
		var wg sync.WaitGroup
		wg.Add(B)
		for b := 0; b < B; b++ {
			go func(idx int) {
				defer wg.Done()
				g.computeChunkInto(g.workers[idx], chunks[idx], invB, denseGrads)
			}(b)
		}
		wg.Wait()
	}

	totalLoss := 0.0
	var totalOps int64
	for b := 0; b < B; b++ {
		w := g.workers[b]
		totalOps += w.ops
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

func (g *SparseStackedTrueGRU) clipGradients(maxNorm float64) {
	sumSq := 0.0
	addSq := func(s []float64) {
		for _, v := range s {
			sumSq += v * v
		}
	}
	addSparseSq := func(m *SparseMat, gs []float64) {
		for _, idx := range m.Active {
			sumSq += gs[idx] * gs[idx]
		}
	}
	addSq(g.gEmbed)
	addSq(g.gOutW)
	addSq(g.gOutB)
	for _, c := range []*SparseTrueGRUCell{g.L0, g.L1} {
		addSparseSq(c.Wz, c.gWz)
		addSparseSq(c.Uz, c.gUz)
		addSq(c.gBz)
		addSparseSq(c.Wr, c.gWr)
		addSparseSq(c.Ur, c.gUr)
		addSq(c.gBr)
		addSparseSq(c.Wh, c.gWh)
		addSparseSq(c.Uh, c.gUh)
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
	mulSparse := func(m *SparseMat, gs []float64) {
		for _, idx := range m.Active {
			gs[idx] *= scale
		}
	}
	mul(g.gEmbed)
	mul(g.gOutW)
	mul(g.gOutB)
	for _, c := range []*SparseTrueGRUCell{g.L0, g.L1} {
		mulSparse(c.Wz, c.gWz)
		mulSparse(c.Uz, c.gUz)
		mul(c.gBz)
		mulSparse(c.Wr, c.gWr)
		mulSparse(c.Ur, c.gUr)
		mul(c.gBr)
		mulSparse(c.Wh, c.gWh)
		mulSparse(c.Uh, c.gUh)
		mul(c.gBh)
	}
}

func (g *SparseStackedTrueGRU) applyAdam(lr float64) int64 {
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

type sparseTrueGRUSnapshot struct {
	Embed                          []float64
	OutW, OutB                     []float64
	L0Wz, L0Uz, L0Wr, L0Ur, L0Wh, L0Uh []float64
	L0WzM, L0UzM, L0WrM, L0UrM, L0WhM, L0UhM []bool
	L0Bz, L0Br, L0Bh               []float64
	L1Wz, L1Uz, L1Wr, L1Ur, L1Wh, L1Uh []float64
	L1WzM, L1UzM, L1WrM, L1UrM, L1WhM, L1UhM []bool
	L1Bz, L1Br, L1Bh               []float64
}

func (g *SparseStackedTrueGRU) Snapshot() sparseTrueGRUSnapshot {
	cpf := func(s []float64) []float64 { return append([]float64(nil), s...) }
	cpb := func(s []bool) []bool { return append([]bool(nil), s...) }
	return sparseTrueGRUSnapshot{
		Embed: cpf(g.Embed), OutW: cpf(g.OutW), OutB: cpf(g.OutB),
		L0Wz: cpf(g.L0.Wz.Data), L0WzM: cpb(g.L0.Wz.Mask),
		L0Uz: cpf(g.L0.Uz.Data), L0UzM: cpb(g.L0.Uz.Mask),
		L0Wr: cpf(g.L0.Wr.Data), L0WrM: cpb(g.L0.Wr.Mask),
		L0Ur: cpf(g.L0.Ur.Data), L0UrM: cpb(g.L0.Ur.Mask),
		L0Wh: cpf(g.L0.Wh.Data), L0WhM: cpb(g.L0.Wh.Mask),
		L0Uh: cpf(g.L0.Uh.Data), L0UhM: cpb(g.L0.Uh.Mask),
		L0Bz: cpf(g.L0.Bz), L0Br: cpf(g.L0.Br), L0Bh: cpf(g.L0.Bh),
		L1Wz: cpf(g.L1.Wz.Data), L1WzM: cpb(g.L1.Wz.Mask),
		L1Uz: cpf(g.L1.Uz.Data), L1UzM: cpb(g.L1.Uz.Mask),
		L1Wr: cpf(g.L1.Wr.Data), L1WrM: cpb(g.L1.Wr.Mask),
		L1Ur: cpf(g.L1.Ur.Data), L1UrM: cpb(g.L1.Ur.Mask),
		L1Wh: cpf(g.L1.Wh.Data), L1WhM: cpb(g.L1.Wh.Mask),
		L1Uh: cpf(g.L1.Uh.Data), L1UhM: cpb(g.L1.Uh.Mask),
		L1Bz: cpf(g.L1.Bz), L1Br: cpf(g.L1.Br), L1Bh: cpf(g.L1.Bh),
	}
}

func (g *SparseStackedTrueGRU) Restore(s sparseTrueGRUSnapshot) {
	copy(g.Embed, s.Embed)
	copy(g.OutW, s.OutW)
	copy(g.OutB, s.OutB)
	copy(g.L0.Wz.Data, s.L0Wz)
	copy(g.L0.Wz.Mask, s.L0WzM)
	copy(g.L0.Uz.Data, s.L0Uz)
	copy(g.L0.Uz.Mask, s.L0UzM)
	copy(g.L0.Wr.Data, s.L0Wr)
	copy(g.L0.Wr.Mask, s.L0WrM)
	copy(g.L0.Ur.Data, s.L0Ur)
	copy(g.L0.Ur.Mask, s.L0UrM)
	copy(g.L0.Wh.Data, s.L0Wh)
	copy(g.L0.Wh.Mask, s.L0WhM)
	copy(g.L0.Uh.Data, s.L0Uh)
	copy(g.L0.Uh.Mask, s.L0UhM)
	copy(g.L0.Bz, s.L0Bz)
	copy(g.L0.Br, s.L0Br)
	copy(g.L0.Bh, s.L0Bh)
	copy(g.L1.Wz.Data, s.L1Wz)
	copy(g.L1.Wz.Mask, s.L1WzM)
	copy(g.L1.Uz.Data, s.L1Uz)
	copy(g.L1.Uz.Mask, s.L1UzM)
	copy(g.L1.Wr.Data, s.L1Wr)
	copy(g.L1.Wr.Mask, s.L1WrM)
	copy(g.L1.Ur.Data, s.L1Ur)
	copy(g.L1.Ur.Mask, s.L1UrM)
	copy(g.L1.Wh.Data, s.L1Wh)
	copy(g.L1.Wh.Mask, s.L1WhM)
	copy(g.L1.Uh.Data, s.L1Uh)
	copy(g.L1.Uh.Mask, s.L1UhM)
	copy(g.L1.Bz, s.L1Bz)
	copy(g.L1.Br, s.L1Br)
	copy(g.L1.Bh, s.L1Bh)
	g.RebuildIndices()
}

// RewireRigL performs one RigL drop-and-grow cycle using the currently
// accumulated dense gradients in g.L0/g.L1 (call after ComputeBatchChunkGradients(..., true)).
func (g *SparseStackedTrueGRU) RewireRigL(frac float64) (swapped int, ops int64) {
	s0, o0 := g.L0.rewireRigL(frac)
	s1, o1 := g.L1.rewireRigL(frac)
	return s0 + s1, o0 + o1
}

// TrainBudget runs sparse training. When rewireInterval > 0, it performs
// RigL-style dynamic rewiring every rewireInterval steps up to 80% of the
// compute budget with cosine-annealed swap fraction starting at rewireFrac.
// Every dense gradient probe and sorting op is charged honestly to EvolveOps.
func (g *SparseStackedTrueGRU) TrainBudget(
	trainIDs, valIDs []int,
	maxTotalOps int64,
	chunkLen int,
	valInterval int,
	baseLR float64,
	rewireInterval int,
	rewireFrac float64,
) (steps int, rewireEvents int, err error) {
	minLR := baseLR * 0.15
	bestVal, _, _, vops := g.Evaluate(valIDs)
	g.Compute.EvolveOps += vops
	bestSnap := g.Snapshot()

	maxStart := len(trainIDs) - chunkLen - 1
	const batchChunks = 8
	chunks := make([][]int, batchChunks)
	nextLogPct := 20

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

		doRewire := rewireInterval > 0 && steps > 0 && steps%rewireInterval == 0 && progress < 0.80
		_, bops, berr := g.ComputeBatchChunkGradients(chunks, doRewire)
		if berr != nil {
			return steps, rewireEvents, berr
		}
		if doRewire {
			// Charge extra dense-gradient overhead honestly to EvolveOps.
			g.Compute.EvolveOps += bops
			alpha := rewireFrac * 0.5 * (1.0 + math.Cos(math.Pi*(progress/0.80)))
			sw, rops := g.RewireRigL(alpha)
			g.Compute.EvolveOps += rops
			rewireEvents += sw
			// Apply Adam step to surviving weights (newly grown weights are 0 with m=v=t=0 and mask already updated).
			// Skip Adam on newly grown zero weights this step by clearing their grads so they don't jump before next step.
			clearInactive := func(m *SparseMat, gs []float64) {
				for _, idx := range m.Active {
					if m.Data[idx] == 0 {
						gs[idx] = 0
					}
				}
			}
			for _, c := range []*SparseTrueGRUCell{g.L0, g.L1} {
				clearInactive(c.Wz, c.gWz)
				clearInactive(c.Uz, c.gUz)
				clearInactive(c.Wr, c.gWr)
				clearInactive(c.Ur, c.gUr)
				clearInactive(c.Wh, c.gWh)
				clearInactive(c.Uh, c.gUh)
			}
		} else {
			g.Compute.TrainOps += bops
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
			fmt.Printf("    [%3d%%] step=%4d lr=%.4f val_bpc=%.4f params=%d swaps=%d\n", nextLogPct, steps, lr, vbpc, g.Parameters(), rewireEvents)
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
	return steps, rewireEvents, nil
}

func (g *SparseStackedTrueGRU) Generate(vocab *Vocab, prompt string, maxTokens int, temp float64, topK int, seed int64) (string, []TokenTrace) {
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
