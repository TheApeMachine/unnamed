package substrate

import "math"

type EdgeKind string

const (
	EdgeScalar    EdgeKind = "scalar"
	EdgeQuadratic EdgeKind = "quadratic"
	EdgeAdaptive  EdgeKind = "adaptive"
)

func DefaultMaxDegree(kind EdgeKind) uint8 {
	switch kind {
	case EdgeScalar:
		return 1
	case EdgeAdaptive:
		return 3
	default:
		return 2
	}
}

func DefaultInitDegree(kind EdgeKind) uint8 {
	switch kind {
	case EdgeScalar:
		return 1
	default:
		return 2
	}
}

// PolyLayer is a sparse orthogonal Legendre polynomial layer (InDim -> OutDim)
// where each edge carries an independent active degree in {0, 1, 2, 3}.
type PolyLayer struct {
	InDim     int       `json:"in_dim"`
	OutDim    int       `json:"out_dim"`
	MaxDegree uint8     `json:"max_degree"`
	ApplyTanh bool      `json:"apply_tanh"`
	Degree    []uint8   `json:"degree"`
	A         []float64 `json:"a"`
	B         []float64 `json:"b,omitempty"`
	C         []float64 `json:"c,omitempty"`
	Bias      []float64 `json:"bias"`

	// Cached active input indices per output neuron for real sparsity speedups.
	activeCols [][]int

	// Reusable per-sample forward/backward scratch buffers (zero alloc in hot loop).
	inBuf   []float64
	outBuf  []float64
	dPreBuf []float64
	deltaIn []float64
	hPreBuf []float64
	hIn     []float64

	// Mini-batch gradient accumulators.
	gA    []float64
	gB    []float64
	gC    []float64
	gBias []float64

	// Per-parameter Adam moments & step counters.
	mA, vA       []float64
	mB, vB       []float64
	mC, vC       []float64
	tA, tB, tC   []int
	mBias, vBias []float64
	tBias        []int
}

func NewPolyLayer(inDim, outDim int, kind EdgeKind, applyTanh bool, r *RNG) *PolyLayer {
	n := outDim * inDim
	initDeg := DefaultInitDegree(kind)
	maxDeg := DefaultMaxDegree(kind)

	l := &PolyLayer{
		InDim:      inDim,
		OutDim:     outDim,
		MaxDegree:  maxDeg,
		ApplyTanh:  applyTanh,
		Degree:     make([]uint8, n),
		A:          make([]float64, n),
		B:          make([]float64, n),
		C:          make([]float64, n),
		Bias:       make([]float64, outDim),
		activeCols: make([][]int, outDim),
		inBuf:      make([]float64, inDim),
		outBuf:     make([]float64, outDim),
		dPreBuf:    make([]float64, outDim),
		deltaIn:    make([]float64, inDim),
		hPreBuf:    make([]float64, outDim),
		hIn:        make([]float64, inDim),
		gA:         make([]float64, n),
		gB:         make([]float64, n),
		gC:         make([]float64, n),
		gBias:      make([]float64, outDim),
		mA:         make([]float64, n),
		vA:         make([]float64, n),
		mB:         make([]float64, n),
		vB:         make([]float64, n),
		mC:         make([]float64, n),
		vC:         make([]float64, n),
		tA:         make([]int, n),
		tB:         make([]int, n),
		tC:         make([]int, n),
		mBias:      make([]float64, outDim),
		vBias:      make([]float64, outDim),
		tBias:      make([]int, outDim),
	}

	scale := 1.0 / math.Sqrt(float64(inDim))
	for i := 0; i < n; i++ {
		l.Degree[i] = initDeg
		l.A[i] = (r.Float64()*2 - 1) * 0.6 * scale
		if initDeg >= 2 {
			l.B[i] = (r.Float64()*2 - 1) * 0.12 * scale
		}
	}
	l.RebuildIndex()
	return l
}

func (l *PolyLayer) RebuildIndex() {
	for o := 0; o < l.OutDim; o++ {
		l.activeCols[o] = l.activeCols[o][:0]
		base := o * l.InDim
		for i := 0; i < l.InDim; i++ {
			if l.Degree[base+i] > 0 {
				l.activeCols[o] = append(l.activeCols[o], i)
			}
		}
	}
}

func (l *PolyLayer) ZeroGrads() {
	clear(l.gA)
	clear(l.gB)
	clear(l.gC)
	clear(l.gBias)
}

func (l *PolyLayer) ResetEdgeAdam(idx int) {
	l.mA[idx], l.vA[idx], l.tA[idx] = 0, 0, 0
	l.mB[idx], l.vB[idx], l.tB[idx] = 0, 0, 0
	l.mC[idx], l.vC[idx], l.tC[idx] = 0, 0, 0
}

func (l *PolyLayer) ResetEdgeDegreeAdam(idx int, deg uint8) {
	switch deg {
	case 1:
		l.mA[idx], l.vA[idx], l.tA[idx] = 0, 0, 0
	case 2:
		l.mB[idx], l.vB[idx], l.tB[idx] = 0, 0, 0
	case 3:
		l.mC[idx], l.vC[idx], l.tC[idx] = 0, 0, 0
	}
}

func (l *PolyLayer) ResetBiasAdam(o int) {
	l.mBias[o], l.vBias[o], l.tBias[o] = 0, 0, 0
}

// AddGrads adds externally accumulated gradients into this layer's buffers
// (used for deterministic parallel mini-batch BPTT).
func (l *PolyLayer) AddGrads(gA, gB, gC, gBias []float64) {
	for i := range gA {
		l.gA[i] += gA[i]
		l.gB[i] += gB[i]
		l.gC[i] += gC[i]
	}
	for o := range gBias {
		l.gBias[o] += gBias[o]
	}
}

// Grads returns read-only slices to the layer's gradient accumulators (for testing).
func (l *PolyLayer) Grads() (gA, gB, gC, gBias []float64) {
	return l.gA, l.gB, l.gC, l.gBias
}

// SetIO restores cached input/output activations for BPTT backward passes.
func (l *PolyLayer) SetIO(in, out []float64) {
	copy(l.inBuf, in)
	copy(l.outBuf, out)
}

// ActiveCols returns the cached active input column indices per output neuron.
func (l *PolyLayer) ActiveCols() [][]int { return l.activeCols }

// DPreBuf returns the most recent backward pre-activation gradient buffer.
func (l *PolyLayer) DPreBuf() []float64 { return l.dPreBuf }

func (l *PolyLayer) Forward(in []float64) ([]float64, int64) {
	copy(l.inBuf, in)
	var ops int64
	for o := 0; o < l.OutDim; o++ {
		sum := l.Bias[o]
		base := o * l.InDim
		for _, i := range l.activeCols[o] {
			idx := base + i
			v := l.inBuf[i]
			switch l.Degree[idx] {
			case 1:
				sum += l.A[idx] * v
				ops += 2
			case 2:
				sum += l.A[idx]*v + l.B[idx]*(1.5*v*v-0.5)
				ops += 7
			case 3:
				v2 := v * v
				sum += l.A[idx]*v + l.B[idx]*(1.5*v2-0.5) + l.C[idx]*(2.5*v2*v-1.5*v)
				ops += 12
			}
		}
		if l.ApplyTanh {
			l.outBuf[o] = math.Tanh(sum)
			ops += 10
		} else {
			l.outBuf[o] = sum
		}
	}
	return l.outBuf, ops
}

func (l *PolyLayer) Backward(dOut []float64, scale float64, needDeltaIn bool) ([]float64, int64) {
	var ops int64
	for o := 0; o < l.OutDim; o++ {
		dp := dOut[o] * scale
		if l.ApplyTanh {
			y := l.outBuf[o]
			dp *= (1.0 - y*y)
			ops += 3
		}
		l.dPreBuf[o] = dp
		l.gBias[o] += dp
		ops += 1
	}

	if needDeltaIn {
		clear(l.deltaIn)
	}

	for o := 0; o < l.OutDim; o++ {
		dp := l.dPreBuf[o]
		if dp == 0 {
			continue
		}
		base := o * l.InDim
		for _, i := range l.activeCols[o] {
			idx := base + i
			v := l.inBuf[i]
			switch l.Degree[idx] {
			case 1:
				l.gA[idx] += dp * v
				ops += 2
				if needDeltaIn {
					l.deltaIn[i] += dp * l.A[idx]
					ops += 2
				}
			case 2:
				l.gA[idx] += dp * v
				l.gB[idx] += dp * (1.5*v*v - 0.5)
				ops += 7
				if needDeltaIn {
					l.deltaIn[i] += dp * (l.A[idx] + 3*l.B[idx]*v)
					ops += 4
				}
			case 3:
				v2 := v * v
				l.gA[idx] += dp * v
				l.gB[idx] += dp * (1.5*v2 - 0.5)
				l.gC[idx] += dp * (2.5*v2*v - 1.5*v)
				ops += 12
				if needDeltaIn {
					l.deltaIn[i] += dp * (l.A[idx] + 3*l.B[idx]*v + l.C[idx]*(7.5*v2-1.5))
					ops += 8
				}
			}
		}
	}
	return l.deltaIn, ops
}

func (l *PolyLayer) ApplyAdam(lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	var ops int64
	for o := 0; o < l.OutDim; o++ {
		// Update bias.
		l.tBias[o]++
		gb := l.gBias[o]
		l.mBias[o] = beta1*l.mBias[o] + (1-beta1)*gb
		l.vBias[o] = beta2*l.vBias[o] + (1-beta2)*gb*gb
		mh := l.mBias[o] / (1 - math.Pow(beta1, float64(l.tBias[o])))
		vh := l.vBias[o] / (1 - math.Pow(beta2, float64(l.tBias[o])))
		l.Bias[o] -= lr * mh / (math.Sqrt(vh) + eps)
		ops += 10

		base := o * l.InDim
		for _, i := range l.activeCols[o] {
			idx := base + i
			deg := l.Degree[idx]

			l.tA[idx]++
			ga := l.gA[idx]
			l.mA[idx] = beta1*l.mA[idx] + (1-beta1)*ga
			l.vA[idx] = beta2*l.vA[idx] + (1-beta2)*ga*ga
			mha := l.mA[idx] / (1 - math.Pow(beta1, float64(l.tA[idx])))
			vha := l.vA[idx] / (1 - math.Pow(beta2, float64(l.tA[idx])))
			l.A[idx] -= lr * mha / (math.Sqrt(vha) + eps)
			ops += 10

			if deg >= 2 {
				l.tB[idx]++
				gb2 := l.gB[idx]
				l.mB[idx] = beta1*l.mB[idx] + (1-beta1)*gb2
				l.vB[idx] = beta2*l.vB[idx] + (1-beta2)*gb2*gb2
				mhb := l.mB[idx] / (1 - math.Pow(beta1, float64(l.tB[idx])))
				vhb := l.vB[idx] / (1 - math.Pow(beta2, float64(l.tB[idx])))
				l.B[idx] -= lr * mhb / (math.Sqrt(vhb) + eps)
				ops += 10
			}
			if deg >= 3 {
				l.tC[idx]++
				gc := l.gC[idx]
				l.mC[idx] = beta1*l.mC[idx] + (1-beta1)*gc
				l.vC[idx] = beta2*l.vC[idx] + (1-beta2)*gc*gc
				mhc := l.mC[idx] / (1 - math.Pow(beta1, float64(l.tC[idx])))
				vhc := l.vC[idx] / (1 - math.Pow(beta2, float64(l.tC[idx])))
				l.C[idx] -= lr * mhc / (math.Sqrt(vhc) + eps)
				ops += 10
			}
		}
	}
	return ops
}

func (l *PolyLayer) ActiveEdges() int {
	total := 0
	for _, cols := range l.activeCols {
		total += len(cols)
	}
	return total
}

func (l *PolyLayer) Parameters() int {
	p := l.OutDim // biases
	for o := 0; o < l.OutDim; o++ {
		base := o * l.InDim
		for _, i := range l.activeCols[o] {
			p += int(l.Degree[base+i])
		}
	}
	return p
}

func (l *PolyLayer) IsFinite() bool {
	for _, b := range l.Bias {
		if !IsFinite(b) {
			return false
		}
	}
	for o := 0; o < l.OutDim; o++ {
		base := o * l.InDim
		for _, i := range l.activeCols[o] {
			idx := base + i
			if !IsFinite(l.A[idx]) || !IsFinite(l.B[idx]) || !IsFinite(l.C[idx]) {
				return false
			}
		}
	}
	return true
}

type LayerSnapshot struct {
	Degree []uint8
	A      []float64
	B      []float64
	C      []float64
	Bias   []float64
}

func (l *PolyLayer) Snapshot() LayerSnapshot {
	s := LayerSnapshot{
		Degree: make([]uint8, len(l.Degree)),
		A:      make([]float64, len(l.A)),
		B:      make([]float64, len(l.B)),
		C:      make([]float64, len(l.C)),
		Bias:   make([]float64, len(l.Bias)),
	}
	copy(s.Degree, l.Degree)
	copy(s.A, l.A)
	copy(s.B, l.B)
	copy(s.C, l.C)
	copy(s.Bias, l.Bias)
	return s
}

func (l *PolyLayer) Restore(s LayerSnapshot) {
	copy(l.Degree, s.Degree)
	copy(l.A, s.A)
	copy(l.B, s.B)
	copy(l.C, s.C)
	copy(l.Bias, s.Bias)
	l.RebuildIndex()
}
