package substrate

import "math"

// MultidimClassifyDataset generates a 4-class nonlinear classification dataset
// with 8D inputs: x0..x3 carry nonlinear interactions and curvature, while
// x4..x7 are pure distractor noise features. Split deterministically 60/20/20.
func MultidimClassifyDataset(count int, seed int64) (train, val, test []Sample, inDim, numClasses int) {
	r := NewRNG(seed)
	inDim = 8
	numClasses = 4
	all := make([]Sample, count)

	for i := range all {
		x := make([]float64, inDim)
		for d := 0; d < inDim; d++ {
			x[d] = r.Float64()*2 - 1
		}
		// Four nonlinear class scores depending only on x0..x3 + mild Gaussian score noise.
		s0 := math.Sin(2.2*x[0]) + 0.8*x[1]*x[2] - 0.5*x[3]*x[3] + 0.15*r.NormFloat64()
		s1 := -math.Sin(2.2*x[0]) + 0.7*x[0]*x[3] + 0.6*x[2]*x[2] + 0.15*r.NormFloat64()
		s2 := 0.9*x[1]*x[1] - 0.8*x[2]*x[3] + 0.5*math.Cos(2.0*x[1]) + 0.15*r.NormFloat64()
		s3 := -0.7*x[0]*x[1] + 0.8*x[3] - 0.6*x[2] + 0.4*x[0]*x[0] + 0.15*r.NormFloat64()

		scores := [4]float64{s0, s1, s2, s3}
		label := 0
		for k := 1; k < 4; k++ {
			if scores[k] > scores[label] {
				label = k
			}
		}
		all[i] = Sample{X: x, Label: label}
	}

	for i, s := range all {
		switch i % 10 {
		case 0, 1:
			test = append(test, s)
		case 2, 3:
			val = append(val, s)
		default:
			train = append(train, s)
		}
	}
	return train, val, test, inDim, numClasses
}
