package evolve

// Small deterministic generator to keep the experiment dependency-free.
type rng struct{ state uint64 }

func newRNG(seed int64) *rng { return &rng{state: uint64(seed) + 0x9e3779b97f4a7c15} }
func (r *rng) Uint64() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
func (r *rng) Float64() float64 { return float64(r.Uint64()>>11) / (1 << 53) }
