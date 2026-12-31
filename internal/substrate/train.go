package substrate

import (
	"fmt"
	"math"
)

type TrainConfig struct {
	LearningRate float64
	BatchSize    int
	Recovery     bool
}

// ComputeBatchGradients runs forward+backward over batch, accumulating mean
// gradients into each layer and returning mean loss and exact op count.
func (m *MLP) ComputeBatchGradients(batch []Sample) (float64, int64, error) {
	if len(batch) == 0 {
		return 0, 0, fmt.Errorf("empty batch")
	}
	for _, l := range m.Layers {
		l.ZeroGrads()
	}

	invN := 1.0 / float64(len(batch))
	totalLoss := 0.0
	var totalOps int64

	for _, s := range batch {
		logits, fops, err := m.Forward(s.X)
		totalOps += fops
		if err != nil {
			return 0, totalOps, err
		}
		loss, lops := m.sampleLossAndGrad(logits, s)
		totalLoss += loss * invN
		totalOps += lops

		dCur := m.dLogits
		scale := invN
		for li := len(m.Layers) - 1; li >= 0; li-- {
			var bops int64
			dCur, bops = m.Layers[li].Backward(dCur, scale, li > 0)
			totalOps += bops
			scale = 1.0 // invN already applied at output layer
		}
	}
	return totalLoss, totalOps, nil
}

func (m *MLP) stepBatch(batch []Sample, lr float64) (int64, error) {
	_, ops, err := m.ComputeBatchGradients(batch)
	if err != nil {
		return ops, err
	}
	for _, l := range m.Layers {
		ops += l.ApplyAdam(lr)
	}
	if !m.IsFinite() {
		return ops, fmt.Errorf("non-finite parameters detected during training")
	}
	return ops, nil
}

// TrainSteps runs mini-batch Adam for the requested number of optimizer steps
// using deterministic Fisher-Yates epoch shuffling.
func (m *MLP) TrainSteps(data []Sample, steps int, cfg TrainConfig) error {
	if len(data) == 0 {
		return fmt.Errorf("empty training dataset")
	}
	bs := cfg.BatchSize
	if bs <= 0 || bs > len(data) {
		bs = len(data)
	}
	perm := make([]int, len(data))
	for i := range perm {
		perm[i] = i
	}
	batch := make([]Sample, bs)
	cursor := len(data)

	for s := 0; s < steps; s++ {
		if cursor+bs > len(data) {
			for i := len(perm) - 1; i > 0; i-- {
				j := m.rng.Intn(i + 1)
				perm[i], perm[j] = perm[j], perm[i]
			}
			cursor = 0
		}
		for k := 0; k < bs; k++ {
			batch[k] = data[perm[cursor+k]]
		}
		cursor += bs

		ops, err := m.stepBatch(batch, cfg.LearningRate)
		if cfg.Recovery {
			m.Compute.RecoveryOps += ops
		} else {
			m.Compute.TrainOps += ops
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// TrainBudgetEarlyStop runs mini-batch Adam with cosine LR decay and periodic
// validation checkpointing up to maxTotalOps, restoring the best validation
// checkpoint. Validation ops are honestly charged to EvolveOps.
func (m *MLP) TrainBudgetEarlyStop(train, val []Sample, maxTotalOps int64, valInterval int, cfg TrainConfig) (int, error) {
	if len(train) == 0 {
		return 0, fmt.Errorf("empty training dataset")
	}
	if valInterval <= 0 {
		valInterval = 40
	}
	bs := cfg.BatchSize
	if bs <= 0 || bs > len(train) {
		bs = len(train)
	}
	baseLR := cfg.LearningRate
	minLR := baseLR * 0.25

	bestVal, _, vops := m.Evaluate(val)
	m.Compute.EvolveOps += vops
	bestSnap := m.Snapshot()

	perm := make([]int, len(train))
	for i := range perm {
		perm[i] = i
	}
	batch := make([]Sample, bs)
	cursor := len(train)

	steps := 0
	for m.Compute.TotalOps() < maxTotalOps {
		if cursor+bs > len(train) {
			for i := len(perm) - 1; i > 0; i-- {
				j := m.rng.Intn(i + 1)
				perm[i], perm[j] = perm[j], perm[i]
			}
			cursor = 0
		}
		for k := 0; k < bs; k++ {
			batch[k] = train[perm[cursor+k]]
		}
		cursor += bs

		progress := float64(m.Compute.TotalOps()) / float64(maxTotalOps)
		if progress > 1 {
			progress = 1
		}
		lr := minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))

		ops, err := m.stepBatch(batch, lr)
		if cfg.Recovery {
			m.Compute.RecoveryOps += ops
		} else {
			m.Compute.TrainOps += ops
		}
		if err != nil {
			return steps, err
		}
		steps++

		if len(val) > 0 && steps%valInterval == 0 && m.Compute.TotalOps() < maxTotalOps {
			v, _, eops := m.Evaluate(val)
			m.Compute.EvolveOps += eops
			if IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = m.Snapshot()
			}
		}
	}

	if len(val) > 0 {
		v, _, eops := m.Evaluate(val)
		m.Compute.EvolveOps += eops
		if IsFinite(v) && v < bestVal {
			bestSnap = m.Snapshot()
		}
		m.Restore(bestSnap)
	}
	return steps, nil
}
