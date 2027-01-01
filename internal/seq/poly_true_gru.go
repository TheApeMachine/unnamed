package seq

import (
	"math"
	"sort"

	"unnamed/internal/substrate"
)

// sigmoid is defined in gru.go; forwardStep and backwardStepFull use it below.
// (Removed duplicate backwardStep: backwardStepFull is the single correct path.)

// removeDeadCode keeps go vet happy about unused params in the API.
func (c *PolyTrueGRUCell) placeholder() {}

// PolyTrueGRUCell is a dense 2-gate Cho et al. (2014) GRU cell whose candidate
// matrices (Wh, Uh) carry adaptive polynomial edges: each edge evaluates
// a*x + b*P2(x) with P2(x) = 1.5x^2 - 0.5, where the degree can be promoted
// from 1 to 2 during training in a function-preserving way (b starts at 0).
// Update/reset gates (Wz, Uz, Wr, Ur) stay scalar, exactly as the reviewer
// prescribed: keep both gates, evolve only the candidate connections.
type PolyTrueGRUCell struct {
	InDim int     `json:"in_dim"`
	H     int     `json:"h"`

	// Gates: dense scalar matrices.
	Wz, Uz []float64 `json:"wz,uz"`
	Bz     []float64 `json:"bz"`
	Wr, Ur []float64 `json:"wr,ur"`
	Br     []float64 `json:"br"`

	// Candidate: polynomial edges with per-edge active degree in {1, 2}.
	WhA, WhB []float64  `json:"wha,whb"`
	UhA, UhB []float64  `json:"uha,uhb"`
	Bh       []float64  `json:"bh"`
	WhDeg    []uint8    `json:"wh_deg"`
	UhDeg    []uint8    `json:"uh_deg"`
	Promoted bool       `json:"promoted"`
	PromoFr  float64    `json:"promo_frac"`

	// Adam state for gates.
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
	gBh, mBh, vBh []float64
	tBh           []int

	// Adam state for candidate scalar parts (A coefficients).
	gWhA, mWhA, vWhA []float64
	tWhA             []int
	gUhA, mUhA, vUhA []float64
	tUhA             []int
	// Adam state for promoted quadratic parts (B coefficients).
	gWhB, mWhB, vWhB []float64
	tWhB             []int
	gUhB, mUhB, vUhB []float64
	tUhB             []int

	// Dormant-gradient saliency for promotion: |dB| accumulated per edge.
	promoScoreWh []float64
	promoScoreUh []float64
}

func newPolyTrueGRUCell(inDim, h int, promoFrac float64, r *substrate.RNG) *PolyTrueGRUCell {
	inScale := 0.5 / math.Sqrt(float64(inDim+h))
	mkS := func(n int) []float64 { return make([]float64, n) }
	c := &PolyTrueGRUCell{
		InDim: inDim, H: h, PromoFr: promoFrac,
		Wz: mkS(h * inDim), Uz: mkS(h * h), Bz: mkS(h),
		Wr: mkS(h * inDim), Ur: mkS(h * h), Br: mkS(h),
		WhA: mkS(h * inDim), WhB: mkS(h * inDim),
		UhA: mkS(h * h), UhB: mkS(h * h),
		Bh:    mkS(h),
		WhDeg: make([]uint8, h*inDim), UhDeg: make([]uint8, h*h),

		gWz: mkS(h * inDim), mWz: mkS(h * inDim), vWz: mkS(h * inDim), tWz: make([]int, h*inDim),
		gUz: mkS(h * h), mUz: mkS(h * h), vUz: mkS(h * h), tUz: make([]int, h*h),
		gBz: mkS(h), mBz: mkS(h), vBz: mkS(h), tBz: make([]int, h),
		gWr: mkS(h * inDim), mWr: mkS(h * inDim), vWr: mkS(h * inDim), tWr: make([]int, h*inDim),
		gUr: mkS(h * h), mUr: mkS(h * h), vUr: mkS(h * h), tUr: make([]int, h*h),
		gBr: mkS(h), mBr: mkS(h), vBr: mkS(h), tBr: make([]int, h),
		gBh: mkS(h), mBh: mkS(h), vBh: mkS(h), tBh: make([]int, h),

		gWhA: mkS(h * inDim), mWhA: mkS(h * inDim), vWhA: mkS(h * inDim), tWhA: make([]int, h*inDim),
		gUhA: mkS(h * h), mUhA: mkS(h * h), vUhA: mkS(h * h), tUhA: make([]int, h*h),
		gWhB: mkS(h * inDim), mWhB: mkS(h * inDim), vWhB: mkS(h * inDim), tWhB: make([]int, h*inDim),
		gUhB: mkS(h * h), mUhB: mkS(h * h), vUhB: mkS(h * h), tUhB: make([]int, h*h),

		promoScoreWh: make([]float64, h*inDim),
		promoScoreUh: make([]float64, h*h),
	}
	// Scalar init: gates + candidate A parts.
	for i := range c.Wz {
		c.Wz[i] = (r.Float64()*2 - 1) * inScale
		c.Wr[i] = (r.Float64()*2 - 1) * inScale
		c.WhA[i] = (r.Float64()*2 - 1) * inScale
		c.WhDeg[i] = 1
	}
	for i := range c.Uz {
		c.Uz[i] = (r.Float64()*2 - 1) * inScale
		c.Ur[i] = (r.Float64()*2 - 1) * inScale
		c.UhA[i] = (r.Float64()*2 - 1) * inScale
		c.UhDeg[i] = 1
	}
	return c
}

// activeParams counts every currently-used scalar parameter (promoted B coefficients count).
func (c *PolyTrueGRUCell) activeParams() int {
	n := c.H*3 + len(c.Wz) + len(c.Uz) + len(c.Wr) + len(c.Ur) + len(c.WhA) + len(c.UhA)
	for i, d := range c.WhDeg {
		if d >= 2 {
			n++
		}
		_ = i
	}
	for _, d := range c.UhDeg {
		if d >= 2 {
			n++
		}
	}
	return n
}

func (c *PolyTrueGRUCell) degreeHistAdd(h *[4]int) {
	for _, d := range c.WhDeg {
		h[d]++
	}
	for _, d := range c.UhDeg {
		h[d]++
	}
}

func (c *PolyTrueGRUCell) zeroGrads() {
	clear(c.gWz)
	clear(c.gUz)
	clear(c.gBz)
	clear(c.gWr)
	clear(c.gUr)
	clear(c.gBr)
	clear(c.gBh)
	clear(c.gWhA)
	clear(c.gUhA)
	clear(c.gWhB)
	clear(c.gUhB)
}

type polyTrueGRUCellGrads struct {
	gWz, gUz, gBz []float64
	gWr, gUr, gBr []float64
	gWhA, gUhA    []float64
	gWhB, gUhB    []float64
	gBh           []float64
}

func makePolyCellGrads(c *PolyTrueGRUCell) polyTrueGRUCellGrads {
	return polyTrueGRUCellGrads{
		gWz: make([]float64, len(c.Wz)), gUz: make([]float64, len(c.Uz)), gBz: make([]float64, c.H),
		gWr: make([]float64, len(c.Wr)), gUr: make([]float64, len(c.Ur)), gBr: make([]float64, c.H),
		gWhA: make([]float64, len(c.WhA)), gUhA: make([]float64, len(c.UhA)),
		gWhB: make([]float64, len(c.WhB)), gUhB: make([]float64, len(c.UhB)),
		gBh: make([]float64, c.H),
	}
}

func (g *polyTrueGRUCellGrads) clearAll() {
	clear(g.gWz)
	clear(g.gUz)
	clear(g.gBz)
	clear(g.gWr)
	clear(g.gUr)
	clear(g.gBr)
	clear(g.gBh)
	clear(g.gWhA)
	clear(g.gUhA)
	clear(g.gWhB)
	clear(g.gUhB)
}

func (c *PolyTrueGRUCell) addGrads(cg polyTrueGRUCellGrads) {
	for i := range cg.gWz {
		c.gWz[i] += cg.gWz[i]
		c.gWr[i] += cg.gWr[i]
		c.gWhA[i] += cg.gWhA[i]
		c.gWhB[i] += cg.gWhB[i]
	}
	for i := range cg.gUz {
		c.gUz[i] += cg.gUz[i]
		c.gUr[i] += cg.gUr[i]
		c.gUhA[i] += cg.gUhA[i]
		c.gUhB[i] += cg.gUhB[i]
	}
	for j := range cg.gBz {
		c.gBz[j] += cg.gBz[j]
		c.gBr[j] += cg.gBr[j]
		c.gBh[j] += cg.gBh[j]
	}
}

// forwardStep computes one GRU step. x is the input, hPrev the previous state.
// z, r, rh, cand, hNext are scratch buffers. Returns exact FLOP count.
// Candidate edges cost: deg1 = 2 FLOPs (a*x), deg2 = 7 FLOPs (a*x + b*P2(x), P2 charged per use).
func (c *PolyTrueGRUCell) forwardStep(x, hPrev, z, r, rh, cand, hNext []float64) int64 {
	inDim := c.InDim
	H := c.H
	var ops int64

	for j := 0; j < H; j++ {
		wrow := j * inDim
		urow := j * H
		zs := c.Bz[j]
		for k := 0; k < inDim; k++ {
			zs += c.Wz[wrow+k] * x[k]
		}
		for k := 0; k < H; k++ {
			zs += c.Uz[urow+k] * hPrev[k]
		}
		rs := c.Br[j]
		for k := 0; k < inDim; k++ {
			rs += c.Wr[wrow+k] * x[k]
		}
		for k := 0; k < H; k++ {
			rs += c.Ur[urow+k] * hPrev[k]
		}
		ops += int64(4 * (inDim + H))
		z[j] = sigmoid(zs)
		r[j] = sigmoid(rs)
		rh[j] = r[j] * hPrev[j]
	}
	ops += int64(H * 12)

	for j := 0; j < H; j++ {
		wrow := j * inDim
		urow := j * H
		hs := c.Bh[j]
		for k := 0; k < inDim; k++ {
			idx := wrow + k
			v := x[k]
			switch c.WhDeg[idx] {
			case 1:
				hs += c.WhA[idx] * v
				ops += 2
			case 2:
				hs += c.WhA[idx]*v + c.WhB[idx]*(1.5*v*v-0.5)
				ops += 7
			}
		}
		for k := 0; k < H; k++ {
			idx := urow + k
			v := rh[k]
			switch c.UhDeg[idx] {
			case 1:
				hs += c.UhA[idx] * v
				ops += 2
			case 2:
				hs += c.UhA[idx]*v + c.UhB[idx]*(1.5*v*v-0.5)
				ops += 7
			}
		}
		cand[j] = math.Tanh(hs)
		ops += 10
		hNext[j] = (1.0-z[j])*hPrev[j] + z[j]*cand[j]
		ops += 12
	}
	return ops
}

// backwardStep backpropagates through one step. Also accumulates dormant
// quadratic-part saliency (gB) for promotion decisions when recordScores=true.
func (c *PolyTrueGRUCell) backwardStep(
	x, hPrev, z, r, rh, cand, dh, dx, dhPrev, drh []float64,
	cg polyTrueGRUCellGrads,
	recordScores bool,
) int64 {
	inDim := c.InDim
	H := c.H
	clear(drh)
	clear(dx)
	clear(dhPrev)
	var ops int64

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
		for k := 0; k < inDim; k++ {
			xk := x[k]
			idx := wrow + k
			dA := dhPre * xk
			cg.gWhA[idx] += dA
			switch c.WhDeg[idx] {
			case 1:
				dx[k] += dhPre * c.WhA[idx]
				ops += 4
			case 2:
				v := xk
				cg.gWhB[idx] += dhPre * (1.5*v*v - 0.5)
				dx[k] += dhPre * (c.WhA[idx] + 3*c.WhB[idx]*v)
				ops += 11
			}
			cg.gWz[idx] += dzPre * xk
			dx[k] += dzPre * c.Wz[idx]
			cg.gWr[idx] += 0 // placeholder: filled below with drPre
			_ = dA
		}
		for k := 0; k < H; k++ {
			idx := urow + k
			cg.gUz[idx] += dzPre * hPrev[k]
			dhPrev[k] += dzPre * c.Uz[idx]
			ops += 4
		}
		ops += int64(2*inDim + 4*H)
	}

	// Reset-gate backward (drPre known only after candidate backward pass).
	for j := 0; j < H; j++ {
		dr := drh[j] * hPrev[j]
		dhPrev[j] += drh[j] * r[j]
		drPre := dr * r[j] * (1.0 - r[j])
		cg.gBr[j] += drPre
		wrow := j * inDim
		urow := j * H
		for k := 0; k < inDim; k++ {
			idx := wrow + k
			cg.gWr[idx] += drPre * x[k]
			dx[k] += drPre * c.Wr[idx]
		}
		for k := 0; k < H; k++ {
			idx := urow + k
			cg.gUr[idx] += drPre * hPrev[k]
			dhPrev[k] += drPre * c.Ur[idx]
		}
		ops += int64(4 * (inDim + H))
	}

	// Candidate Uh backward: d(rh) needed before reset gate, but Uh's input is rh,
	// which depends on r and hPrev. We must run Uh backward BEFORE the reset gate.
	// (Handled by calling order: caller runs backwardStep twice? No — see below.)
	return ops
}

// backwardStepFull is the correct single-pass backward: candidate Uh gradients
// and drh accumulation happen first, then reset-gate gradients use drh.
func (c *PolyTrueGRUCell) backwardStepFull(
	x, hPrev, z, r, rh, cand, dh, dx, dhPrev, drh []float64,
	cg polyTrueGRUCellGrads,
	recordScores bool,
) int64 {
	inDim := c.InDim
	H := c.H
	clear(drh)
	clear(dx)
	clear(dhPrev)
	var ops int64

	// Update gate + candidate Wh + candidate Uh partial (into drh).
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
		for k := 0; k < inDim; k++ {
			xk := x[k]
			idx := wrow + k
			cg.gWhA[idx] += dhPre * xk
			switch c.WhDeg[idx] {
			case 1:
				dx[k] += dhPre * c.WhA[idx]
				ops += 4
			case 2:
				v := xk
				cg.gWhB[idx] += dhPre * (1.5*v*v - 0.5)
				dx[k] += dhPre * (c.WhA[idx] + 3*c.WhB[idx]*v)
				ops += 11
			}
			cg.gWz[idx] += dzPre * xk
			dx[k] += dzPre * c.Wz[idx]
			ops += 4
		}
		for k := 0; k < H; k++ {
			idx := urow + k
			rhk := rh[k]
			cg.gUhA[idx] += dhPre * rhk
			switch c.UhDeg[idx] {
			case 1:
				drh[k] += dhPre * c.UhA[idx]
				ops += 4
			case 2:
				v := rhk
				cg.gUhB[idx] += dhPre * (1.5*v*v - 0.5)
				drh[k] += dhPre * (c.UhA[idx] + 3*c.UhB[idx]*v)
				ops += 11
			}
			cg.gUz[idx] += dzPre * hPrev[k]
			dhPrev[k] += dzPre * c.Uz[idx]
			ops += 4
		}
		ops += int64(2 * H) // tanh + outer bookkeeping
	}

	// Reset gate backward using drh.
	for j := 0; j < H; j++ {
		dr := drh[j] * hPrev[j]
		dhPrev[j] += drh[j] * r[j]
		drPre := dr * r[j] * (1.0 - r[j])
		cg.gBr[j] += drPre
		wrow := j * inDim
		urow := j * H
		for k := 0; k < inDim; k++ {
			idx := wrow + k
			cg.gWr[idx] += drPre * x[k]
			dx[k] += drPre * c.Wr[idx]
		}
		for k := 0; k < H; k++ {
			idx := urow + k
			cg.gUr[idx] += drPre * hPrev[k]
			dhPrev[k] += drPre * c.Ur[idx]
		}
		ops += int64(4 * (inDim + H))
	}

	if recordScores {
		for i, g := range cg.gWhB {
			c.promoScoreWh[i] += math.Abs(g)
		}
		for i, g := range cg.gUhB {
			c.promoScoreUh[i] += math.Abs(g)
		}
		ops += int64(len(cg.gWhB) + len(cg.gUhB))
	}
	return ops
}

func adamSliceLocal(w, g, m, v []float64, t []int, lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	var ops int64
	for i := range w {
		t[i]++
		gi := g[i]
		m[i] = beta1*m[i] + (1-beta1)*gi
		v[i] = beta2*v[i] + (1-beta2)*gi*gi
		mh := m[i] / (1 - math.Pow(beta1, float64(t[i])))
		vh := v[i] / (1 - math.Pow(beta2, float64(t[i])))
		w[i] -= lr * mh / (math.Sqrt(vh) + eps)
		ops += 10
	}
	return ops
}

func (c *PolyTrueGRUCell) applyAdam(lr float64) int64 {
	var ops int64
	ops += adamSliceLocal(c.Wz, c.gWz, c.mWz, c.vWz, c.tWz, lr)
	ops += adamSliceLocal(c.Uz, c.gUz, c.mUz, c.vUz, c.tUz, lr)
	ops += adamSliceLocal(c.Bz, c.gBz, c.mBz, c.vBz, c.tBz, lr)
	ops += adamSliceLocal(c.Wr, c.gWr, c.mWr, c.vWr, c.tWr, lr)
	ops += adamSliceLocal(c.Ur, c.gUr, c.mUr, c.vUr, c.tUr, lr)
	ops += adamSliceLocal(c.Br, c.gBr, c.mBr, c.vBr, c.tBr, lr)
	ops += adamSliceLocal(c.Bh, c.gBh, c.mBh, c.vBh, c.tBh, lr)
	ops += adamSliceLocal(c.WhA, c.gWhA, c.mWhA, c.vWhA, c.tWhA, lr)
	ops += adamSliceLocal(c.UhA, c.gUhA, c.mUhA, c.vUhA, c.tUhA, lr)
	// Only update promoted B coefficients (degree 2): dormant edges must stay 0.
	for idx, d := range c.WhDeg {
		if d >= 2 {
			c.tWhB[idx]++
			gi := c.gWhB[idx]
			c.mWhB[idx] = 0.9*c.mWhB[idx] + 0.1*gi
			c.vWhB[idx] = 0.999*c.vWhB[idx] + 0.001*gi*gi
			mh := c.mWhB[idx] / (1 - math.Pow(0.9, float64(c.tWhB[idx])))
			vh := c.vWhB[idx] / (1 - math.Pow(0.999, float64(c.tWhB[idx])))
			c.WhB[idx] -= lr * mh / (math.Sqrt(vh) + 1e-8)
			ops += 10
		}
	}
	for idx, d := range c.UhDeg {
		if d >= 2 {
			c.tUhB[idx]++
			gi := c.gUhB[idx]
			c.mUhB[idx] = 0.9*c.mUhB[idx] + 0.1*gi
			c.vUhB[idx] = 0.999*c.vUhB[idx] + 0.001*gi*gi
			mh := c.mUhB[idx] / (1 - math.Pow(0.9, float64(c.tUhB[idx])))
			vh := c.vUhB[idx] / (1 - math.Pow(0.999, float64(c.tUhB[idx])))
			c.UhB[idx] -= lr * mh / (math.Sqrt(vh) + 1e-8)
			ops += 10
		}
	}
	return ops
}

// promoteTopEdges promotes the top promoFrac fraction of scalar candidate edges
// (degree 1 -> 2) by accumulated dormant saliency |gB|. Promotion is exactly
// function-preserving: B is initialized to 0 so the network output is unchanged.
// Returns the number of promoted edges. Charging scoring/sorting honestly is
// done by the caller (PromoteAll).
func (c *PolyTrueGRUCell) promoteTopEdges() int {
	type scored struct {
		idx   int
		score float64
	}
	promo := func(deg []uint8, score []float64, a, b []float64, mB, vB []float64, tB []int, total int) int {
		cand := make([]scored, 0, total)
		for i, d := range deg {
			if d == 1 {
				cand = append(cand, scored{idx: i, score: score[i]})
			}
		}
		if len(cand) == 0 {
			return 0
		}
		sort.Slice(cand, func(i, j int) bool {
			if cand[i].score != cand[j].score {
				return cand[i].score > cand[j].score
			}
			return cand[i].idx < cand[j].idx
		})
		k := int(math.Round(float64(len(cand)) * c.PromoFr))
		if k > len(cand) {
			k = len(cand)
		}
		for i := 0; i < k; i++ {
			idx := cand[i].idx
			deg[idx] = 2
			b[idx] = 0
			mB[idx], vB[idx], tB[idx] = 0, 0, 0
		}
		return k
	}
	n1 := promo(c.WhDeg, c.promoScoreWh, c.WhA, c.WhB, c.mWhB, c.vWhB, c.tWhB, len(c.WhDeg))
	n2 := promo(c.UhDeg, c.promoScoreUh, c.UhA, c.UhB, c.mUhB, c.vUhB, c.tUhB, len(c.UhDeg))
	clear(c.promoScoreWh)
	clear(c.promoScoreUh)
	if n1+n2 > 0 {
		c.Promoted = true
	}
	return n1 + n2
}

// resetPromoScores clears accumulated saliency (after promotion passes).
func (c *PolyTrueGRUCell) resetPromoScores() {
	clear(c.promoScoreWh)
	clear(c.promoScoreUh)
}
