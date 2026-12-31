package evolve

import "math"

// Small deterministic generator to keep the experiment dependency-free.
type rng struct {
	state    uint64
	hasSpare bool
	spare    float64
}

func newRNG(seed int64) *rng { return &rng{state: uint64(seed) + 0x9e3779b97f4a7c15} }

func (r *rng) Uint64() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func (r *rng) Float64() float64 { return float64(r.Uint64()>>11) / (1 << 53) }

// NormFloat64 returns a standard normal sample N(0, 1) using Box-Muller.
func (r *rng) NormFloat64() float64 {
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
	z0 := mag * math.Cos(2.0*math.Pi*u2)
	z1 := mag * math.Sin(2.0*math.Pi*u2)
	r.spare = z1
	r.hasSpare = true
	return z0
}
