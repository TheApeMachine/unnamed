package evolve

import (
	"fmt"
	"math"
)

type TaskName string

const (
	TaskSmooth1D       TaskName = "1d_smooth"
	TaskNoisy1D        TaskName = "1d_noisy"
	TaskMultidimSparse TaskName = "multidim_sparse"
)

// Dataset returns the default 1D smooth regression task splits.
func Dataset(count int, seed int64) (train, validation, test []Sample) {
	train, validation, test, _, _ = DatasetForTask(TaskSmooth1D, count, seed)
	return
}

// DatasetForTask generates deterministic train/validation/test splits (60/20/20)
// for the named benchmark task and returns the input dimension.
func DatasetForTask(task TaskName, count int, seed int64) (train, validation, test []Sample, inputDim int, err error) {
	r := newRNG(seed)
	all := make([]Sample, count)

	switch task {
	case TaskSmooth1D, "":
		inputDim = 1
		for i := range all {
			x := r.Float64()*2 - 1
			y := math.Sin(2.4*x) + 0.35*x*x - 0.15*x
			all[i] = Sample{X: []float64{x}, Y: y}
		}
	case TaskNoisy1D:
		inputDim = 1
		for i := range all {
			x := r.Float64()*2 - 1
			noise := 0.12 * r.NormFloat64()
			y := math.Sin(2.4*x) + 0.35*x*x - 0.15*x + noise
			all[i] = Sample{X: []float64{x}, Y: y}
		}
	case TaskMultidimSparse:
		// 6D inputs where x0, x1, x2 interact nonlinearly and x3, x4, x5 are pure distractors.
		inputDim = 6
		for i := range all {
			x := make([]float64, inputDim)
			for d := 0; d < inputDim; d++ {
				x[d] = r.Float64()*2 - 1
			}
			noise := 0.05 * r.NormFloat64()
			y := math.Sin(2.0*x[0]) + 0.5*x[1]*x[2] + 0.3*x[0]*x[0] - 0.4*x[2] + noise
			all[i] = Sample{X: x, Y: y}
		}
	default:
		return nil, nil, nil, 0, fmt.Errorf("unknown task %q (valid: %s, %s, %s)", task, TaskSmooth1D, TaskNoisy1D, TaskMultidimSparse)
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
	return train, validation, test, inputDim, nil
}
