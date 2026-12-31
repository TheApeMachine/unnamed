package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"unnamed/internal/substrate"
)

type Stage2Config struct {
	Task             string  `json:"task"`
	Widths           []int   `json:"widths"`
	Samples          int     `json:"samples"`
	BatchSize        int     `json:"batch_size"`
	StepsPerGen      int     `json:"steps_per_gen"`
	Generations      int     `json:"generations"`
	Warmup           int     `json:"warmup"`
	LearningRate     float64 `json:"learning_rate"`
	RelTolerance     float64 `json:"rel_tolerance"`
	PlateauThreshold float64 `json:"plateau_threshold"`
	MaxPruneFraction float64 `json:"max_prune_fraction"`
	Seed             int64   `json:"seed"`
	NumSeeds         int     `json:"num_seeds"`
}

type CellResult struct {
	Label              string                 `json:"label"`
	EdgeKind           substrate.EdgeKind     `json:"edge_kind"`
	Evolving           bool                   `json:"evolving"`
	TrainLoss          float64                `json:"train_loss"`
	ValLoss            float64                `json:"val_loss"`
	TestLoss           float64                `json:"test_loss"`
	TestAccuracy       float64                `json:"test_accuracy"`
	ActiveEdges        int                    `json:"active_edges"`
	ActiveParameters   int                    `json:"active_parameters"`
	DegreeHistogram    [4]int                 `json:"degree_histogram"`
	FeatureActiveEdges []int                  `json:"feature_active_edges"`
	Steps              int                    `json:"steps"`
	Compute            substrate.ComputeStats `json:"compute"`
	TotalOps           int64                  `json:"total_ops"`
}

type SeedResult struct {
	Seed              int64      `json:"seed"`
	EvolvingAdaptive  CellResult `json:"evolving_adaptive"`
	EvolvingQuadratic CellResult `json:"evolving_quadratic"`
	FixedQuadratic    CellResult `json:"fixed_quadratic"`
	FixedScalar       CellResult `json:"fixed_scalar"`
	EvolvingScalar    CellResult `json:"evolving_scalar"`
	FixedScalarMatch  CellResult `json:"fixed_scalar_matched"`
}

type Summary struct {
	Config                   Stage2Config            `json:"config"`
	AdaptiveVsFixedQuadratic int                     `json:"adaptive_wins_vs_fixed_quadratic"`
	AdaptiveVsFixedScalar    int                     `json:"adaptive_wins_vs_fixed_scalar"`
	QuadVsFixedQuadratic     int                     `json:"quadratic_wins_vs_fixed_quadratic"`
	QuadVsFixedScalar        int                     `json:"quadratic_wins_vs_fixed_scalar"`
	ScalarVsFixedMatched     int                     `json:"scalar_wins_vs_fixed_scalar_matched"`
	MeanTestLoss             map[string]float64      `json:"mean_test_loss"`
	MeanTestAcc              map[string]float64      `json:"mean_test_accuracy"`
	MeanParams               map[string]float64      `json:"mean_active_parameters"`
	MeanTotalOps             map[string]float64      `json:"mean_total_ops"`
	MeanEvolveOps            map[string]float64      `json:"mean_evolve_ops"`
	MeanDegreeHistogram      map[string][4]float64   `json:"mean_degree_histogram"`
	MeanFeatureEdges         map[string][]float64    `json:"mean_feature_active_edges"`
	Seeds                    []SeedResult            `json:"seeds"`
}

func cosineLR(baseLR float64, gen, totalGens int) float64 {
	if totalGens <= 1 {
		return baseLR
	}
	minLR := baseLR * 0.25
	progress := float64(gen) / float64(totalGens-1)
	return minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))
}

func runEvolving(label string, kind substrate.EdgeKind, cfg Stage2Config, train, val, test []substrate.Sample, seed int64) CellResult {
	m, err := substrate.NewMLP(cfg.Widths, kind, substrate.LossCrossEntropy, seed)
	if err != nil {
		panic(err)
	}
	totalSteps := 0
	bestVal := math.Inf(1)
	prevTrain := math.Inf(1)
	prevVal := math.Inf(1)
	bestSnap := m.Snapshot()

	for gen := 0; gen < cfg.Generations; gen++ {
		lr := cosineLR(cfg.LearningRate, gen, cfg.Generations)
		tcfg := substrate.TrainConfig{LearningRate: lr, BatchSize: cfg.BatchSize}
		rcfg := substrate.TrainConfig{LearningRate: lr * 0.5, BatchSize: cfg.BatchSize, Recovery: true}

		if err := m.TrainSteps(train, cfg.StepsPerGen, tcfg); err != nil {
			panic(err)
		}
		totalSteps += cfg.StepsPerGen

		var events []substrate.Event
		if gen >= cfg.Warmup {
			trLoss, _, _ := m.Evaluate(train)
			ecfg := substrate.EvolveConfig{
				RelTolerance:     cfg.RelTolerance,
				PlateauThreshold: cfg.PlateauThreshold,
				MaxPruneFraction: cfg.MaxPruneFraction,
				TrainLoss:        trLoss,
				PrevTrainLoss:    prevTrain,
				PrevValLoss:      prevVal,
				AllowPrune:       true,
				AllowRegrow:      gen < cfg.Generations-1,
			}
			events = m.Evolve(val, bestVal, ecfg)
		}
		if len(events) > 0 {
			recSteps := cfg.StepsPerGen / 5
			if recSteps < 1 {
				recSteps = 1
			}
			if err := m.TrainSteps(train, recSteps, rcfg); err != nil {
				panic(err)
			}
			totalSteps += recSteps
		}

		tr, _, _ := m.Evaluate(train)
		va, _, _ := m.Evaluate(val)
		prevTrain = tr
		prevVal = va
		if substrate.IsFinite(va) && va < bestVal {
			bestVal = va
			bestSnap = m.Snapshot()
		}
	}

	m.Restore(bestSnap)
	trLoss, _, _ := m.Evaluate(train)
	vaLoss, _, _ := m.Evaluate(val)
	teLoss, teAcc, _ := m.Evaluate(test)

	return CellResult{
		Label:              label,
		EdgeKind:           kind,
		Evolving:           true,
		TrainLoss:          trLoss,
		ValLoss:            vaLoss,
		TestLoss:           teLoss,
		TestAccuracy:       teAcc,
		ActiveEdges:        m.ActiveEdges(),
		ActiveParameters:   m.Parameters(),
		DegreeHistogram:    m.DegreeHistogram(),
		FeatureActiveEdges: m.ActiveEdgesPerInput(),
		Steps:              totalSteps,
		Compute:            m.Compute,
		TotalOps:           m.Compute.TotalOps(),
	}
}

func runFixed(label string, kind substrate.EdgeKind, cfg Stage2Config, train, val, test []substrate.Sample, seed int64, budgetOps int64) CellResult {
	m, err := substrate.NewMLP(cfg.Widths, kind, substrate.LossCrossEntropy, seed)
	if err != nil {
		panic(err)
	}
	tcfg := substrate.TrainConfig{LearningRate: cfg.LearningRate, BatchSize: cfg.BatchSize}
	steps, err := m.TrainBudgetEarlyStop(train, val, budgetOps, 40, tcfg)
	if err != nil {
		panic(err)
	}
	trLoss, _, _ := m.Evaluate(train)
	vaLoss, _, _ := m.Evaluate(val)
	teLoss, teAcc, _ := m.Evaluate(test)

	return CellResult{
		Label:              label,
		EdgeKind:           kind,
		Evolving:           false,
		TrainLoss:          trLoss,
		ValLoss:            vaLoss,
		TestLoss:           teLoss,
		TestAccuracy:       teAcc,
		ActiveEdges:        m.ActiveEdges(),
		ActiveParameters:   m.Parameters(),
		DegreeHistogram:    m.DegreeHistogram(),
		FeatureActiveEdges: m.ActiveEdgesPerInput(),
		Steps:              steps,
		Compute:            m.Compute,
		TotalOps:           m.Compute.TotalOps(),
	}
}

func main() {
	seeds := flag.Int("seeds", 10, "number of independent seeds")
	seed := flag.Int64("seed", 2000, "starting seed")
	samples := flag.Int("samples", 2000, "total dataset size")
	batchSize := flag.Int("batch", 32, "mini-batch size")
	steps := flag.Int("steps", 150, "mini-batch steps per generation")
	gens := flag.Int("generations", 6, "number of generations")
	warmup := flag.Int("warmup", 1, "warmup generations before evolution")
	lr := flag.Float64("lr", 0.01, "initial learning rate")
	relTol := flag.Float64("rel-tol", 0.01, "cumulative relative validation tolerance")
	plateau := flag.Float64("plateau", 0.01, "min relative validation improvement to avoid expansion")
	maxPruneFrac := flag.Float64("max-prune-frac", 0.20, "max fraction of active edges pruned per gen")
	flag.Parse()

	cfg := Stage2Config{
		Task:             "multidim_classify",
		Widths:           []int{8, 14, 10, 4},
		Samples:          *samples,
		BatchSize:        *batchSize,
		StepsPerGen:      *steps,
		Generations:      *gens,
		Warmup:           *warmup,
		LearningRate:     *lr,
		RelTolerance:     *relTol,
		PlateauThreshold: *plateau,
		MaxPruneFraction: *maxPruneFrac,
		Seed:             *seed,
		NumSeeds:         *seeds,
	}

	if err := os.MkdirAll("runs", 0o755); err != nil {
		panic(err)
	}

	summary := Summary{
		Config:              cfg,
		MeanTestLoss:        make(map[string]float64),
		MeanTestAcc:         make(map[string]float64),
		MeanParams:          make(map[string]float64),
		MeanTotalOps:        make(map[string]float64),
		MeanEvolveOps:       make(map[string]float64),
		MeanDegreeHistogram: make(map[string][4]float64),
		MeanFeatureEdges:    make(map[string][]float64),
		Seeds:               make([]SeedResult, 0, *seeds),
	}

	fmt.Printf("Running Stage 2 deep classification benchmark: widths=%v seeds=%d batch=%d\n",
		cfg.Widths, *seeds, cfg.BatchSize)
	fmt.Printf("%-5s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s\n",
		"seed", "evolve_adap", "evolve_quad", "fixed_quad", "fixed_scal", "evolve_scal", "fix_scal_es")

	for i := 0; i < *seeds; i++ {
		s := *seed + int64(i)
		train, val, test, inDim, _ := substrate.MultidimClassifyDataset(cfg.Samples, s+100)

		ea := runEvolving("evolving_adaptive", substrate.EdgeAdaptive, cfg, train, val, test, s)
		eq := runEvolving("evolving_quadratic", substrate.EdgeQuadratic, cfg, train, val, test, s)
		budget := ea.TotalOps
		if eq.TotalOps > budget {
			budget = eq.TotalOps
		}
		fq := runFixed("fixed_quadratic", substrate.EdgeQuadratic, cfg, train, val, test, s, budget)
		fs := runFixed("fixed_scalar", substrate.EdgeScalar, cfg, train, val, test, s, budget)
		es := runEvolving("evolving_scalar", substrate.EdgeScalar, cfg, train, val, test, s)
		fsm := runFixed("fixed_scalar_matched", substrate.EdgeScalar, cfg, train, val, test, s, es.TotalOps)

		if ea.TestLoss < fq.TestLoss && ea.TotalOps <= fq.TotalOps {
			summary.AdaptiveVsFixedQuadratic++
		}
		if ea.TestLoss < fs.TestLoss && ea.TotalOps <= fs.TotalOps {
			summary.AdaptiveVsFixedScalar++
		}
		if eq.TestLoss < fq.TestLoss && eq.TotalOps <= fq.TotalOps {
			summary.QuadVsFixedQuadratic++
		}
		if eq.TestLoss < fs.TestLoss && eq.TotalOps <= fs.TotalOps {
			summary.QuadVsFixedScalar++
		}
		if es.TestLoss < fsm.TestLoss && es.TotalOps <= fsm.TotalOps {
			summary.ScalarVsFixedMatched++
		}

		for _, c := range []CellResult{ea, eq, fq, fs, es, fsm} {
			n := float64(*seeds)
			summary.MeanTestLoss[c.Label] += c.TestLoss / n
			summary.MeanTestAcc[c.Label] += c.TestAccuracy / n
			summary.MeanParams[c.Label] += float64(c.ActiveParameters) / n
			summary.MeanTotalOps[c.Label] += float64(c.TotalOps) / n
			summary.MeanEvolveOps[c.Label] += float64(c.Compute.EvolveOps) / n
			h := summary.MeanDegreeHistogram[c.Label]
			for d := 0; d < 4; d++ {
				h[d] += float64(c.DegreeHistogram[d]) / n
			}
			summary.MeanDegreeHistogram[c.Label] = h
			if _, ok := summary.MeanFeatureEdges[c.Label]; !ok {
				summary.MeanFeatureEdges[c.Label] = make([]float64, inDim)
			}
			for f, cnt := range c.FeatureActiveEdges {
				summary.MeanFeatureEdges[c.Label][f] += float64(cnt) / n
			}
		}

		summary.Seeds = append(summary.Seeds, SeedResult{
			Seed:              s,
			EvolvingAdaptive:  ea,
			EvolvingQuadratic: eq,
			FixedQuadratic:    fq,
			FixedScalar:       fs,
			EvolvingScalar:    es,
			FixedScalarMatch:  fsm,
		})

		fmt.Printf("%-5d | %.5f     | %.5f     | %.5f     | %.5f     | %.5f     | %.5f\n",
			s, ea.TestLoss, eq.TestLoss, fq.TestLoss, fs.TestLoss, es.TestLoss, fsm.TestLoss)
	}

	fmt.Println("\nSummary (mean test CE / acc / active params / total ops / degrees [d0 d1 d2 d3] / input feature edges):")
	order := []string{"evolving_adaptive", "evolving_quadratic", "fixed_quadratic", "fixed_scalar", "evolving_scalar", "fixed_scalar_matched"}
	for _, label := range order {
		h := summary.MeanDegreeHistogram[label]
		fmt.Printf("  %-21s ce=%.5f acc=%.1f%% params=%5.1f ops=%9.0f (ev=%7.0f) deg=[%.0f %.0f %.0f %.0f] feat=%s\n",
			label, summary.MeanTestLoss[label], summary.MeanTestAcc[label]*100,
			summary.MeanParams[label], summary.MeanTotalOps[label], summary.MeanEvolveOps[label],
			h[0], h[1], h[2], h[3], fmtFloats(summary.MeanFeatureEdges[label]))
	}
	fmt.Printf("Wins (evolving_adaptive vs fixed_quadratic / fixed_scalar):  %d/%d | %d/%d\n",
		summary.AdaptiveVsFixedQuadratic, *seeds, summary.AdaptiveVsFixedScalar, *seeds)
	fmt.Printf("Wins (evolving_quadratic vs fixed_quadratic / fixed_scalar): %d/%d | %d/%d\n",
		summary.QuadVsFixedQuadratic, *seeds, summary.QuadVsFixedScalar, *seeds)
	fmt.Printf("Wins (evolving_scalar vs fixed_scalar_matched):              %d/%d\n",
		summary.ScalarVsFixedMatched, *seeds)

	outPath := filepath.Join("runs", fmt.Sprintf("stage2_%s_seed%d_n%d.json", cfg.Task, cfg.Seed, cfg.NumSeeds))
	f, err := os.Create(outPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(summary); err != nil {
		panic(err)
	}
	fmt.Printf("Artifact written to %s\n", outPath)
}

func fmtFloats(vals []float64) string {
	s := "["
	for i, v := range vals {
		if i > 0 {
			s += " "
		}
		s += fmt.Sprintf("%.1f", v)
	}
	return s + "]"
}
