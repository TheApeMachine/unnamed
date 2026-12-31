package substrate

import "math"

// Deterministic SplitMix64 RNG with Box-Muller Gaussian sampling (zero external deps).
type RNG struct {
	state    uint64
	hasSpare bool
	spare    float64
}

func NewRNG(seed int64) *RNG {
	return &RNG{state: uint64(seed) + 0x9e3779b97f4a7c15}
}

func (r *RNG) Uint64() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func (r *RNG) Float64() float64 {
	return float64(r.Uint64()>>11) / (1 << 53)
}

func (r *RNG) Intn(n int) int {
	if n <= 1 {
		return 0
	}
	return int(r.Uint64() % uint64(n))
}

func (r *RNG) NormFloat64() float64 {
	if r.hasSpare {
		r.hasSpare = false
		return r.spare
	}
	u1 := r.Float64()
	if u1 < 1e-12 {
		u1 = 1e-12
	}
	u2 := r.Float64()
	mag := math.Sqrt(-2.0 * math.Log(u1))
	r.spare = mag * math.Sin(2.0*math.Pi*u2)
	r.hasSpare = true
	return mag * math.Cos(2.0*math.Pi*u2)
}

func IsFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
