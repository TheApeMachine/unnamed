package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"unnamed/internal/evolve"
)

type RunConfig struct {
	Task             evolve.TaskName      `json:"task"`
	EdgeKind         evolve.EdgeKind      `json:"edge_kind"`
	Evolve           bool                 `json:"evolve"`
	Optimizer        evolve.OptimizerKind `json:"optimizer"`
	LearningRate     float64              `json:"learning_rate"`
	Steps            int                  `json:"steps"`
	Generations      int                  `json:"generations"`
	Warmup           int                  `json:"warmup"`
	HiddenCount      int                  `json:"hidden_count"`
	InitActiveHidden int                  `json:"init_active_hidden"`
	DatasetSize      int                  `json:"dataset_size"`
	RelTolerance     float64              `json:"rel_tolerance"`
	PlateauThreshold float64              `json:"plateau_threshold"`
	MaxPruneFraction float64              `json:"max_prune_fraction"`
	Seed             int64                `json:"seed"`
}

type Record struct {
	Generation             int                 `json:"generation"`
	LearningRate           float64             `json:"learning_rate"`
	TrainLossBefore        float64             `json:"train_loss_before"`
	ValLossBefore          float64             `json:"val_loss_before"`
	ValLossAfterEvolve     float64             `json:"val_loss_after_evolve"`
	TrainLossAfterRecovery float64             `json:"train_loss_after_recovery"`
	ValLossAfterRecovery   float64             `json:"val_loss_after_recovery"`
	ActiveEdges            int                 `json:"active_edges"`
	ActiveHidden           int                 `json:"active_hidden"`
	Parameters             int                 `json:"active_parameters"`
	FeatureActiveEdges     []int               `json:"feature_active_edges"`
	DegreeHistogram        [4]int              `json:"degree_histogram"`
	Compute                evolve.ComputeStats `json:"compute"`
	Events                 []evolve.Event      `json:"events"`
}

type CellResult struct {
	Label              string              `json:"label"`
	EdgeKind           evolve.EdgeKind     `json:"edge_kind"`
	Evolving           bool                `json:"evolving"`
	HiddenCount        int                 `json:"hidden_count"`
	TrainLoss          float64             `json:"train_loss"`
	ValidationLoss     float64             `json:"validation_loss"`
	TestLoss           float64             `json:"test_loss"`
	ActiveEdges        int                 `json:"active_edges"`
	ActiveHidden       int                 `json:"active_hidden"`
	ActiveParameters   int                 `json:"active_parameters"`
	FeatureActiveEdges []int               `json:"feature_active_edges"`
	DegreeHistogram    [4]int              `json:"degree_histogram"`
	Steps              int                 `json:"steps"`
	Compute            evolve.ComputeStats `json:"compute"`
	TotalOps           int64               `json:"total_ops"`
}

type SeedBenchmark struct {
	Seed               int64      `json:"seed"`
	EvolvingAdaptive   CellResult `json:"evolving_adaptive"`
	EvolvingQuadratic  CellResult `json:"evolving_quadratic"`
	FixedQuadratic     CellResult `json:"fixed_quadratic"`
	FixedQuadraticInit CellResult `json:"fixed_quadratic_init"`
	FixedScalar        CellResult `json:"fixed_scalar"`
	EvolvingScalar     CellResult `json:"evolving_scalar"`
	FixedScalarMatched CellResult `json:"fixed_scalar_matched"`
	FixedScalarInit    CellResult `json:"fixed_scalar_init"`
}

type BenchmarkSummary struct {
	Config                   RunConfig            `json:"config"`
	NumSeeds                 int                  `json:"num_seeds"`
	WinsVsFixedQuadratic     int                  `json:"wins_vs_fixed_quadratic"`
	WinsVsFixedQuadraticInit int                  `json:"wins_vs_fixed_quadratic_init"`
	WinsVsFixedScalar        int                  `json:"wins_vs_fixed_scalar"`
	AdaptiveVsFixedQuadratic int                  `json:"adaptive_wins_vs_fixed_quadratic"`
	AdaptiveVsFixedQuadInit  int                  `json:"adaptive_wins_vs_fixed_quadratic_init"`
	AdaptiveVsFixedScalar    int                  `json:"adaptive_wins_vs_fixed_scalar"`
	EvolvingScalarVsMatched  int                  `json:"evolving_scalar_wins_vs_fixed_scalar_matched"`
	EvolvingScalarVsInit     int                  `json:"evolving_scalar_wins_vs_fixed_scalar_init"`
	MeanTestLoss             map[string]float64   `json:"mean_test_loss"`
	MeanTotalOps             map[string]float64   `json:"mean_total_ops"`
	MeanEvolveOps            map[string]float64   `json:"mean_evolve_ops"`
	MeanActiveParameters     map[string]float64   `json:"mean_active_parameters"`
	MeanFeatureEdges         map[string][]float64 `json:"mean_feature_active_edges"`
	MeanDegreeHistogram      map[string][4]float64 `json:"mean_degree_histogram"`
	NamingCriterionMet       bool                 `json:"naming_criterion_met"`
	Seeds                    []SeedBenchmark      `json:"seeds"`
}

func cosineLR(baseLR float64, gen, totalGens int) float64 {
	if totalGens <= 1 {
		return baseLR
	}
	minLR := baseLR * 0.25
	progress := float64(gen) / float64(totalGens-1)
	return minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))
}

func main() {
	task := flag.String("task", string(evolve.TaskSmooth1D), "benchmark task: 1d_smooth, 1d_noisy, multidim_sparse")
	kind := flag.String("kind", string(evolve.EdgeQuadratic), "edge kind: quadratic, scalar")
	doEvolve := flag.Bool("evolve", true, "enable structural evolution (pruning + regrowth)")
	opt := flag.String("optimizer", string(evolve.OptimizerAdam), "optimizer: adam, sgd")
	lr := flag.Float64("lr", 0.01, "initial learning rate (cosine decayed across generations)")
	steps := flag.Int("steps", 400, "training steps per generation")
	generations := flag.Int("generations", 8, "number of train/evolve generations")
	warmup := flag.Int("warmup", 1, "generations to train before enabling structural evolution")
	hidden := flag.Int("hidden", 12, "total hidden unit capacity")
	initHidden := flag.Int("init-hidden", 0, "initially active hidden units (0 = all)")
	samples := flag.Int("samples", 1000, "total dataset size")
	relTol := flag.Float64("rel-tol", 0.01, "cumulative relative validation tolerance for pruning")
	plateau := flag.Float64("plateau", 0.01, "min relative validation improvement to avoid regrowth")
	maxPruneFrac := flag.Float64("max-prune-frac", 0.25, "max fraction of active edges pruned per generation")
	seed := flag.Int64("seed", 7, "deterministic random seed")
	benchmark := flag.Bool("benchmark", false, "run hardened 2x2 matched-compute control matrix across multiple seeds")
	numSeeds := flag.Int("seeds", 10, "number of independent seeds for -benchmark")
	flag.Parse()

	initActive := *initHidden
	if initActive <= 0 || initActive > *hidden {
		initActive = *hidden
	}

	cfg := RunConfig{
		Task:             evolve.TaskName(*task),
		EdgeKind:         evolve.EdgeKind(*kind),
		Evolve:           *doEvolve,
		Optimizer:        evolve.OptimizerKind(*opt),
		LearningRate:     *lr,
		Steps:            *steps,
		Generations:      *generations,
		Warmup:           *warmup,
		HiddenCount:      *hidden,
		InitActiveHidden: initActive,
		DatasetSize:      *samples,
		RelTolerance:     *relTol,
		PlateauThreshold: *plateau,
		MaxPruneFraction: *maxPruneFrac,
		Seed:             *seed,
	}

	if err := os.MkdirAll("runs", 0o755); err != nil {
		panic(err)
	}

	if *benchmark {
		runBenchmark(cfg, *numSeeds)
		return
	}
	runSingle(cfg)
}

func runSingle(cfg RunConfig) {
	train, validation, test, inputDim, err := evolve.DatasetForTask(cfg.Task, cfg.DatasetSize, cfg.Seed+100)
	if err != nil {
		panic(err)
	}

	net := evolve.NewNetwork(inputDim, cfg.HiddenCount, cfg.EdgeKind, cfg.InitActiveHidden, cfg.Seed)
	history, err := os.Create(filepath.Join("runs", "history.jsonl"))
	if err != nil {
		panic(err)
	}
	defer history.Close()
	enc := json.NewEncoder(history)

	bestVal := math.Inf(1)
	prevTrain := math.Inf(1)
	prevVal := math.Inf(1)
	bestSnap := net.Snapshot()

	for generation := 0; generation < cfg.Generations; generation++ {
		genLR := cosineLR(cfg.LearningRate, generation, cfg.Generations)
		trainCfg := evolve.TrainConfig{LearningRate: genLR, Optimizer: cfg.Optimizer}
		recCfg := evolve.TrainConfig{LearningRate: genLR * 0.5, Optimizer: cfg.Optimizer, Recovery: true}

		if err := net.Train(train, cfg.Steps, trainCfg); err != nil {
			panic(err)
		}
		trBefore := net.Loss(train, -1)
		vaBefore := net.Loss(validation, -1)

		events := make([]evolve.Event, 0)
		if cfg.Evolve && generation >= cfg.Warmup {
			evolveCfg := evolve.EvolveConfig{
				RelTolerance:     cfg.RelTolerance,
				PlateauThreshold: cfg.PlateauThreshold,
				MaxPruneFraction: cfg.MaxPruneFraction,
				TrainLoss:        trBefore,
				PrevTrainLoss:    prevTrain,
				PrevValLoss:      prevVal,
				AllowPrune:       true,
				AllowRegrow:      generation < cfg.Generations-1,
			}
			events = net.Evolve(validation, bestVal, evolveCfg)
		}
		vaAfterEvolve := net.Loss(validation, -1)

		if len(events) > 0 {
			recSteps := cfg.Steps / 5
			if recSteps < 1 {
				recSteps = 1
			}
			if err := net.Train(train, recSteps, recCfg); err != nil {
				panic(err)
			}
		}
		trAfter := net.Loss(train, -1)
		vaAfter := net.Loss(validation, -1)
		prevTrain = trAfter
		prevVal = vaAfter
		if evolve.IsFinite(vaAfter) && vaAfter < bestVal {
			bestVal = vaAfter
			bestSnap = net.Snapshot()
		}

		rec := Record{
			Generation:             generation,
			LearningRate:           genLR,
			TrainLossBefore:        trBefore,
			ValLossBefore:          vaBefore,
			ValLossAfterEvolve:     vaAfterEvolve,
			TrainLossAfterRecovery: trAfter,
			ValLossAfterRecovery:   vaAfter,
			ActiveEdges:            net.ActiveEdges(),
			ActiveHidden:           net.ActiveHiddenUnits(),
			Parameters:             net.Parameters(),
			FeatureActiveEdges:     net.ActiveEdgesPerInput(),
			DegreeHistogram:        net.DegreeHistogram(),
			Compute:                net.Compute,
			Events:                 events,
		}
		if err := enc.Encode(rec); err != nil {
			panic(err)
		}
		fmt.Printf("gen=%d lr=%.4f train=%.6f val=%.6f->%.6f edges=%d hidden=%d params=%d feat=%v ops=%d events=%d\n",
			generation, genLR, trAfter, vaBefore, vaAfter, net.ActiveEdges(), net.ActiveHiddenUnits(), net.Parameters(), net.ActiveEdgesPerInput(), net.Compute.TotalOps(), len(events))
	}

	net.Restore(bestSnap)

	result := map[string]any{
		"config":               cfg,
		"active_edges":         net.ActiveEdges(),
		"active_hidden":        net.ActiveHiddenUnits(),
		"active_parameters":    net.Parameters(),
		"feature_active_edges": net.ActiveEdgesPerInput(),
		"compute":              net.Compute,
		"total_ops":            net.Compute.TotalOps(),
		"train_loss":           net.Loss(train, -1),
		"validation_loss":      net.Loss(validation, -1),
		"test_loss":            net.Loss(test, -1),
		"biases":               net.Biases,
		"edges":                net.Edges,
	}
	out, err := os.Create(filepath.Join("runs", "final.json"))
	if err != nil {
		panic(err)
	}
	defer out.Close()
	if err := json.NewEncoder(out).Encode(result); err != nil {
		panic(err)
	}
}

func runEvolvingCell(label string, kind evolve.EdgeKind, cfg RunConfig, train, val, test []evolve.Sample, inputDim int, seed int64) CellResult {
	net := evolve.NewNetwork(inputDim, cfg.HiddenCount, kind, cfg.InitActiveHidden, seed)
	totalSteps := 0
	bestVal := math.Inf(1)
	prevTrain := math.Inf(1)
	prevVal := math.Inf(1)
	bestSnap := net.Snapshot()

	for gen := 0; gen < cfg.Generations; gen++ {
		genLR := cosineLR(cfg.LearningRate, gen, cfg.Generations)
		trainCfg := evolve.TrainConfig{LearningRate: genLR, Optimizer: cfg.Optimizer}
		recCfg := evolve.TrainConfig{LearningRate: genLR * 0.5, Optimizer: cfg.Optimizer, Recovery: true}

		if err := net.Train(train, cfg.Steps, trainCfg); err != nil {
			panic(err)
		}
		totalSteps += cfg.Steps

		var events []evolve.Event
		if gen >= cfg.Warmup {
			evolveCfg := evolve.EvolveConfig{
				RelTolerance:     cfg.RelTolerance,
				PlateauThreshold: cfg.PlateauThreshold,
				MaxPruneFraction: cfg.MaxPruneFraction,
				TrainLoss:        net.Loss(train, -1),
				PrevTrainLoss:    prevTrain,
				PrevValLoss:      prevVal,
				AllowPrune:       true,
				AllowRegrow:      gen < cfg.Generations-1,
			}
			events = net.Evolve(val, bestVal, evolveCfg)
		}
		if len(events) > 0 {
			recSteps := cfg.Steps / 5
			if recSteps < 1 {
				recSteps = 1
			}
			if err := net.Train(train, recSteps, recCfg); err != nil {
				panic(err)
			}
			totalSteps += recSteps
		}
		tr := net.Loss(train, -1)
		va := net.Loss(val, -1)
		prevTrain = tr
		prevVal = va
		if evolve.IsFinite(va) && va < bestVal {
			bestVal = va
			bestSnap = net.Snapshot()
		}
	}

	net.Restore(bestSnap)

	return CellResult{
		Label:              label,
		EdgeKind:           kind,
		Evolving:           true,
		HiddenCount:        cfg.HiddenCount,
		TrainLoss:          net.Loss(train, -1),
		ValidationLoss:     net.Loss(val, -1),
		TestLoss:           net.Loss(test, -1),
		ActiveEdges:        net.ActiveEdges(),
		ActiveHidden:       net.ActiveHiddenUnits(),
		ActiveParameters:   net.Parameters(),
		FeatureActiveEdges: net.ActiveEdgesPerInput(),
		DegreeHistogram:    net.DegreeHistogram(),
		Steps:              totalSteps,
		Compute:            net.Compute,
		TotalOps:           net.Compute.TotalOps(),
	}
}

func runFixedCell(label string, kind evolve.EdgeKind, hiddenCount int, cfg RunConfig, train, val, test []evolve.Sample, inputDim int, seed int64, budgetOps int64) CellResult {
	net := evolve.NewNetwork(inputDim, hiddenCount, kind, hiddenCount, seed)
	trainCfg := evolve.TrainConfig{LearningRate: cfg.LearningRate, Optimizer: cfg.Optimizer}
	steps, err := net.TrainBudgetEarlyStop(train, val, budgetOps, 50, trainCfg)
	if err != nil {
		panic(err)
	}
	return CellResult{
		Label:              label,
		EdgeKind:           kind,
		Evolving:           false,
		HiddenCount:        hiddenCount,
		TrainLoss:          net.Loss(train, -1),
		ValidationLoss:     net.Loss(val, -1),
		TestLoss:           net.Loss(test, -1),
		ActiveEdges:        net.ActiveEdges(),
		ActiveHidden:       net.ActiveHiddenUnits(),
		ActiveParameters:   net.Parameters(),
		FeatureActiveEdges: net.ActiveEdgesPerInput(),
		DegreeHistogram:    net.DegreeHistogram(),
		Steps:              steps,
		Compute:            net.Compute,
		TotalOps:           net.Compute.TotalOps(),
	}
}

func runBenchmark(cfg RunConfig, numSeeds int) {
	summary := BenchmarkSummary{
		Config:               cfg,
		NumSeeds:             numSeeds,
		MeanTestLoss:         make(map[string]float64),
		MeanTotalOps:         make(map[string]float64),
		MeanEvolveOps:        make(map[string]float64),
		MeanActiveParameters: make(map[string]float64),
		MeanFeatureEdges:     make(map[string][]float64),
		MeanDegreeHistogram:  make(map[string][4]float64),
		Seeds:                make([]SeedBenchmark, 0, numSeeds),
	}

	fmt.Printf("Running Stage 1 hardened benchmark: task=%s seeds=%d hidden=%d init_hidden=%d\n",
		cfg.Task, numSeeds, cfg.HiddenCount, cfg.InitActiveHidden)
	fmt.Printf("%-5s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s\n",
		"seed", "evolve_adap", "evolve_quad", "fix_quad_10", "fix_quad_in", "fix_scal_eq", "evolve_scal")

	for i := 0; i < numSeeds; i++ {
		s := cfg.Seed + int64(i)
		train, val, test, inputDim, err := evolve.DatasetForTask(cfg.Task, cfg.DatasetSize, s+100)
		if err != nil {
			panic(err)
		}

		ea := runEvolvingCell("evolving_adaptive", evolve.EdgeAdaptive, cfg, train, val, test, inputDim, s)
		eq := runEvolvingCell("evolving_quadratic", evolve.EdgeQuadratic, cfg, train, val, test, inputDim, s)
		fq := runFixedCell("fixed_quadratic", evolve.EdgeQuadratic, cfg.HiddenCount, cfg, train, val, test, inputDim, s, eq.TotalOps)
		fqInit := runFixedCell("fixed_quadratic_init", evolve.EdgeQuadratic, cfg.InitActiveHidden, cfg, train, val, test, inputDim, s, eq.TotalOps)
		fs := runFixedCell("fixed_scalar", evolve.EdgeScalar, cfg.HiddenCount, cfg, train, val, test, inputDim, s, eq.TotalOps)
		es := runEvolvingCell("evolving_scalar", evolve.EdgeScalar, cfg, train, val, test, inputDim, s)
		fsMatched := runFixedCell("fixed_scalar_matched", evolve.EdgeScalar, cfg.HiddenCount, cfg, train, val, test, inputDim, s, es.TotalOps)
		fsInit := runFixedCell("fixed_scalar_init", evolve.EdgeScalar, cfg.InitActiveHidden, cfg, train, val, test, inputDim, s, es.TotalOps)

		if eq.TestLoss < fq.TestLoss && eq.TotalOps <= fq.TotalOps {
			summary.WinsVsFixedQuadratic++
		}
		if eq.TestLoss < fqInit.TestLoss && eq.TotalOps <= fqInit.TotalOps {
			summary.WinsVsFixedQuadraticInit++
		}
		if eq.TestLoss < fs.TestLoss && eq.TotalOps <= fs.TotalOps {
			summary.WinsVsFixedScalar++
		}
		if ea.TestLoss < fq.TestLoss && ea.TotalOps <= fq.TotalOps {
			summary.AdaptiveVsFixedQuadratic++
		}
		if ea.TestLoss < fqInit.TestLoss && ea.TotalOps <= fqInit.TotalOps {
			summary.AdaptiveVsFixedQuadInit++
		}
		if ea.TestLoss < fs.TestLoss && ea.TotalOps <= fs.TotalOps {
			summary.AdaptiveVsFixedScalar++
		}
		if es.TestLoss < fsMatched.TestLoss && es.TotalOps <= fsMatched.TotalOps {
			summary.EvolvingScalarVsMatched++
		}
		if es.TestLoss < fsInit.TestLoss && es.TotalOps <= fsInit.TotalOps {
			summary.EvolvingScalarVsInit++
		}

		for _, c := range []CellResult{ea, eq, fq, fqInit, fs, es, fsMatched, fsInit} {
			summary.MeanTestLoss[c.Label] += c.TestLoss / float64(numSeeds)
			summary.MeanTotalOps[c.Label] += float64(c.TotalOps) / float64(numSeeds)
			summary.MeanEvolveOps[c.Label] += float64(c.Compute.EvolveOps) / float64(numSeeds)
			summary.MeanActiveParameters[c.Label] += float64(c.ActiveParameters) / float64(numSeeds)
			if _, ok := summary.MeanFeatureEdges[c.Label]; !ok {
				summary.MeanFeatureEdges[c.Label] = make([]float64, inputDim)
			}
			for d, cnt := range c.FeatureActiveEdges {
				summary.MeanFeatureEdges[c.Label][d] += float64(cnt) / float64(numSeeds)
			}
			h := summary.MeanDegreeHistogram[c.Label]
			for deg := 0; deg < 4; deg++ {
				h[deg] += float64(c.DegreeHistogram[deg]) / float64(numSeeds)
			}
			summary.MeanDegreeHistogram[c.Label] = h
		}

		summary.Seeds = append(summary.Seeds, SeedBenchmark{
			Seed:               s,
			EvolvingAdaptive:   ea,
			EvolvingQuadratic:  eq,
			FixedQuadratic:     fq,
			FixedQuadraticInit: fqInit,
			FixedScalar:        fs,
			EvolvingScalar:     es,
			FixedScalarMatched: fsMatched,
			FixedScalarInit:    fsInit,
		})

		fmt.Printf("%-5d | %.6f    | %.6f    | %.6f    | %.6f    | %.6f    | %.6f\n",
			s, ea.TestLoss, eq.TestLoss, fq.TestLoss, fqInit.TestLoss, fs.TestLoss, es.TestLoss)
	}

	// Gate 0 substrate criterion: >=10 seeds and >=80% wins against all three hardened controls.
	summary.NamingCriterionMet = numSeeds >= 10 &&
		summary.WinsVsFixedQuadratic*10 >= numSeeds*8 &&
		summary.WinsVsFixedQuadraticInit*10 >= numSeeds*8 &&
		summary.WinsVsFixedScalar*10 >= numSeeds*8

	fmt.Println("\nSummary (mean test loss / mean active params / mean total ops / mean evolve ops / degrees [d0 d1 d2 d3] / feat):")
	order := []string{
		"evolving_adaptive",
		"evolving_quadratic",
		"fixed_quadratic",
		"fixed_quadratic_init",
		"fixed_scalar",
		"evolving_scalar",
		"fixed_scalar_matched",
		"fixed_scalar_init",
	}
	for _, label := range order {
		h := summary.MeanDegreeHistogram[label]
		fmt.Printf("  %-22s test=%.6f  params=%5.1f  ops=%9.0f (ev=%7.0f)  deg=[%.1f %.1f %.1f %.1f]  feat=%s\n",
			label, summary.MeanTestLoss[label], summary.MeanActiveParameters[label],
			summary.MeanTotalOps[label], summary.MeanEvolveOps[label],
			h[0], h[1], h[2], h[3], formatFloatSlice(summary.MeanFeatureEdges[label]))
	}
	fmt.Printf("Wins (evolving_adaptive vs fixed_quadratic[H=%d] / init[H=%d] / scalar[H=%d]): %d/%d | %d/%d | %d/%d\n",
		cfg.HiddenCount, cfg.InitActiveHidden, cfg.HiddenCount,
		summary.AdaptiveVsFixedQuadratic, numSeeds, summary.AdaptiveVsFixedQuadInit, numSeeds, summary.AdaptiveVsFixedScalar, numSeeds)
	fmt.Printf("Wins (evolving_quadratic vs fixed_quadratic[H=%d] / init[H=%d] / scalar[H=%d]): %d/%d | %d/%d | %d/%d\n",
		cfg.HiddenCount, cfg.InitActiveHidden, cfg.HiddenCount,
		summary.WinsVsFixedQuadratic, numSeeds, summary.WinsVsFixedQuadraticInit, numSeeds, summary.WinsVsFixedScalar, numSeeds)
	fmt.Printf("Wins (evolving_scalar vs fixed_scalar_matched[H=%d] / init[H=%d]):             %d/%d | %d/%d\n",
		cfg.HiddenCount, cfg.InitActiveHidden, summary.EvolvingScalarVsMatched, numSeeds, summary.EvolvingScalarVsInit, numSeeds)
	fmt.Printf("Gate 0 substrate criterion met (>=80%% on >=10 seeds vs all hardened controls): %v\n", summary.NamingCriterionMet)

	outPath := filepath.Join("runs", fmt.Sprintf("benchmark_%s_seed%d_n%d.json", cfg.Task, cfg.Seed, numSeeds))
	out, err := os.Create(outPath)
	if err != nil {
		panic(err)
	}
	defer out.Close()
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	if err := enc.Encode(summary); err != nil {
		panic(err)
	}
	fmt.Printf("Artifact written to %s\n", outPath)
}

func formatFloatSlice(vals []float64) string {
	out := "["
	for i, v := range vals {
		if i > 0 {
			out += " "
		}
		out += fmt.Sprintf("%.1f", v)
	}
	return out + "]"
}
