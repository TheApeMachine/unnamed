package evolve

import "math"

func Dataset(count int, seed int64) (train, validation, test []Sample) {
	rng := newRNG(seed)
	all := make([]Sample, count)
	for i := range all {
		x := rng.Float64()*2 - 1
		// Nonlinear target with interaction-like curvature.
		y := math.Sin(2.4*x) + 0.35*x*x - 0.15*x
		all[i] = Sample{X: []float64{x}, Y: y}
	}
	for i, s := range all {
		switch i % 10 {
		case 0, 1:
			test = append(test, s)
		case 2, 3:
			validation = append(validation, s)
		default:
			train = append(train, s)
		}
	}
	return
}
