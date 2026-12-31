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
	Seed             int64                `json:"seed"`
}

type Record struct {
	Generation             int                 `json:"generation"`
	TrainLossBefore        float64             `json:"train_loss_before"`
	ValLossBefore          float64             `json:"val_loss_before"`
	ValLossAfterEvolve     float64             `json:"val_loss_after_evolve"`
	TrainLossAfterRecovery float64             `json:"train_loss_after_recovery"`
	ValLossAfterRecovery   float64             `json:"val_loss_after_recovery"`
	ActiveEdges            int                 `json:"active_edges"`
	ActiveHidden           int                 `json:"active_hidden"`
	Parameters             int                 `json:"active_parameters"`
	Compute                evolve.ComputeStats `json:"compute"`
	Events                 []evolve.Event      `json:"events"`
}

type CellResult struct {
	Label            string              `json:"label"`
	EdgeKind         evolve.EdgeKind     `json:"edge_kind"`
	Evolving         bool                `json:"evolving"`
	TrainLoss        float64             `json:"train_loss"`
	ValidationLoss   float64             `json:"validation_loss"`
	TestLoss         float64             `json:"test_loss"`
	ActiveEdges      int                 `json:"active_edges"`
	ActiveHidden     int                 `json:"active_hidden"`
	ActiveParameters int                 `json:"active_parameters"`
	Steps            int                 `json:"steps"`
	Compute          evolve.ComputeStats `json:"compute"`
	TotalOps         int64               `json:"total_ops"`
}

type SeedBenchmark struct {
	Seed              int64      `json:"seed"`
	EvolvingQuadratic CellResult `json:"evolving_quadratic"`
	FixedQuadratic    CellResult `json:"fixed_quadratic"`
	EvolvingScalar    CellResult `json:"evolving_scalar"`
	FixedScalar       CellResult `json:"fixed_scalar"`
}

type BenchmarkSummary struct {
	Config                  RunConfig       `json:"config"`
	NumSeeds                int             `json:"num_seeds"`
	WinsVsFixedQuadratic    int             `json:"wins_vs_fixed_quadratic"`
	WinsVsFixedScalar       int             `json:"wins_vs_fixed_scalar"`
	EvolvingScalarVsFixed   int             `json:"evolving_scalar_wins_vs_fixed_scalar"`
	MeanTestLoss            map[string]float64 `json:"mean_test_loss"`
	MeanTotalOps            map[string]float64 `json:"mean_total_ops"`
	MeanActiveParameters    map[string]float64 `json:"mean_active_parameters"`
	NamingCriterionMet      bool            `json:"naming_criterion_met"`
	Seeds                   []SeedBenchmark `json:"seeds"`
}

func main() {
	task := flag.String("task", string(evolve.TaskSmooth1D), "benchmark task: 1d_smooth, 1d_noisy, multidim_sparse")
	kind := flag.String("kind", string(evolve.EdgeQuadratic), "edge kind: quadratic, scalar")
	doEvolve := flag.Bool("evolve", true, "enable structural evolution (pruning + regrowth)")
	opt := flag.String("optimizer", string(evolve.OptimizerAdam), "optimizer: adam, sgd")
	lr := flag.Float64("lr", 0.01, "learning rate")
	steps := flag.Int("steps", 400, "training steps per generation")
	generations := flag.Int("generations", 8, "number of train/evolve generations")
	warmup := flag.Int("warmup", 1, "generations to train before enabling structural evolution")
	hidden := flag.Int("hidden", 12, "total hidden unit capacity")
	initHidden := flag.Int("init-hidden", 0, "initially active hidden units (0 = all)")
	samples := flag.Int("samples", 1000, "total dataset size")
	relTol := flag.Float64("rel-tol", 0.01, "cumulative relative validation tolerance for pruning")
	plateau := flag.Float64("plateau", 0.01, "min relative validation improvement to avoid regrowth")
	seed := flag.Int64("seed", 7, "deterministic random seed")
	benchmark := flag.Bool("benchmark", false, "run 2x2 matched-compute control matrix across multiple seeds")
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

	trainCfg := evolve.TrainConfig{LearningRate: cfg.LearningRate, Optimizer: cfg.Optimizer}
	recCfg := evolve.TrainConfig{LearningRate: cfg.LearningRate * 0.5, Optimizer: cfg.Optimizer, Recovery: true}
	evolveCfg := evolve.EvolveConfig{
		RelTolerance:     cfg.RelTolerance,
		PlateauThreshold: cfg.PlateauThreshold,
		AllowPrune:       cfg.Evolve,
		AllowRegrow:      cfg.Evolve,
	}

	prevVal := math.Inf(1)
	for generation := 0; generation < cfg.Generations; generation++ {
		if err := net.Train(train, cfg.Steps, trainCfg); err != nil {
			panic(err)
		}
		trBefore := net.Loss(train, -1)
		vaBefore := net.Loss(validation, -1)

		var events []evolve.Event
		if cfg.Evolve && generation >= cfg.Warmup {
			events = net.Evolve(validation, prevVal, evolveCfg)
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
		prevVal = vaAfter

		rec := Record{
			Generation:             generation,
			TrainLossBefore:        trBefore,
			ValLossBefore:          vaBefore,
			ValLossAfterEvolve:     vaAfterEvolve,
			TrainLossAfterRecovery: trAfter,
			ValLossAfterRecovery:   vaAfter,
			ActiveEdges:            net.ActiveEdges(),
			ActiveHidden:           net.ActiveHiddenUnits(),
			Parameters:             net.Parameters(),
			Compute:                net.Compute,
			Events:                 events,
		}
		if err := enc.Encode(rec); err != nil {
			panic(err)
		}
		fmt.Printf("gen=%d train=%.6f val=%.6f->%.6f active_edges=%d hidden=%d params=%d ops=%d events=%d\n",
			generation, trAfter, vaBefore, vaAfter, net.ActiveEdges(), net.ActiveHiddenUnits(), net.Parameters(), net.Compute.TotalOps(), len(events))
	}

	result := map[string]any{
		"config":            cfg,
		"active_edges":      net.ActiveEdges(),
		"active_hidden":     net.ActiveHiddenUnits(),
		"active_parameters": net.Parameters(),
		"compute":           net.Compute,
		"total_ops":         net.Compute.TotalOps(),
		"train_loss":        net.Loss(train, -1),
		"validation_loss":   net.Loss(validation, -1),
		"test_loss":         net.Loss(test, -1),
		"biases":            net.Biases,
		"edges":             net.Edges,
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
	trainCfg := evolve.TrainConfig{LearningRate: cfg.LearningRate, Optimizer: cfg.Optimizer}
	recCfg := evolve.TrainConfig{LearningRate: cfg.LearningRate * 0.5, Optimizer: cfg.Optimizer, Recovery: true}
	evolveCfg := evolve.EvolveConfig{
		RelTolerance:     cfg.RelTolerance,
		PlateauThreshold: cfg.PlateauThreshold,
		AllowPrune:       true,
		AllowRegrow:      true,
	}
	totalSteps := 0
	prevVal := math.Inf(1)
	for gen := 0; gen < cfg.Generations; gen++ {
		if err := net.Train(train, cfg.Steps, trainCfg); err != nil {
			panic(err)
		}
		totalSteps += cfg.Steps
		var events []evolve.Event
		if gen >= cfg.Warmup {
			events = net.Evolve(val, prevVal, evolveCfg)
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
		prevVal = net.Loss(val, -1)
	}
	return CellResult{
		Label:            label,
		EdgeKind:         kind,
		Evolving:         true,
		TrainLoss:        net.Loss(train, -1),
		ValidationLoss:   net.Loss(val, -1),
		TestLoss:         net.Loss(test, -1),
		ActiveEdges:      net.ActiveEdges(),
		ActiveHidden:     net.ActiveHiddenUnits(),
		ActiveParameters: net.Parameters(),
		Steps:            totalSteps,
		Compute:          net.Compute,
		TotalOps:         net.Compute.TotalOps(),
	}
}

func runFixedCell(label string, kind evolve.EdgeKind, cfg RunConfig, train, val, test []evolve.Sample, inputDim int, seed int64, budgetOps int64) CellResult {
	// Fixed controls start with full capacity (HiddenCount) so they represent a
	// standard fixed-topology baseline at matched compute.
	net := evolve.NewNetwork(inputDim, cfg.HiddenCount, kind, cfg.HiddenCount, seed)
	trainCfg := evolve.TrainConfig{LearningRate: cfg.LearningRate, Optimizer: cfg.Optimizer}
	steps, err := net.TrainBudget(train, budgetOps, trainCfg)
	if err != nil {
		panic(err)
	}
	return CellResult{
		Label:            label,
		EdgeKind:         kind,
		Evolving:         false,
		TrainLoss:        net.Loss(train, -1),
		ValidationLoss:   net.Loss(val, -1),
		TestLoss:         net.Loss(test, -1),
		ActiveEdges:      net.ActiveEdges(),
		ActiveHidden:     net.ActiveHiddenUnits(),
		ActiveParameters: net.Parameters(),
		Steps:            steps,
		Compute:          net.Compute,
		TotalOps:         net.Compute.TotalOps(),
	}
}

func runBenchmark(cfg RunConfig, numSeeds int) {
	summary := BenchmarkSummary{
		Config:               cfg,
		NumSeeds:             numSeeds,
		MeanTestLoss:         make(map[string]float64),
		MeanTotalOps:         make(map[string]float64),
		MeanActiveParameters: make(map[string]float64),
		Seeds:                make([]SeedBenchmark, 0, numSeeds),
	}

	fmt.Printf("Running 2x2 matched-compute benchmark: task=%s seeds=%d hidden=%d init_hidden=%d\n",
		cfg.Task, numSeeds, cfg.HiddenCount, cfg.InitActiveHidden)
	fmt.Printf("%-6s | %-12s | %-12s | %-12s | %-12s | %-10s\n",
		"seed", "evolve_quad", "fixed_quad", "evolve_scal", "fixed_scal", "budget_ops")

	for i := 0; i < numSeeds; i++ {
		s := cfg.Seed + int64(i)
		train, val, test, inputDim, err := evolve.DatasetForTask(cfg.Task, cfg.DatasetSize, s+100)
		if err != nil {
			panic(err)
		}

		eq := runEvolvingCell("evolving_quadratic", evolve.EdgeQuadratic, cfg, train, val, test, inputDim, s)
		fq := runFixedCell("fixed_quadratic", evolve.EdgeQuadratic, cfg, train, val, test, inputDim, s, eq.TotalOps)
		es := runEvolvingCell("evolving_scalar", evolve.EdgeScalar, cfg, train, val, test, inputDim, s)
		fs := runFixedCell("fixed_scalar", evolve.EdgeScalar, cfg, train, val, test, inputDim, s, eq.TotalOps)

		if eq.TestLoss < fq.TestLoss && eq.TotalOps <= fq.TotalOps {
			summary.WinsVsFixedQuadratic++
		}
		if eq.TestLoss < fs.TestLoss && eq.TotalOps <= fs.TotalOps {
			summary.WinsVsFixedScalar++
		}
		if es.TestLoss < fs.TestLoss {
			summary.EvolvingScalarVsFixed++
		}

		for _, c := range []CellResult{eq, fq, es, fs} {
			summary.MeanTestLoss[c.Label] += c.TestLoss / float64(numSeeds)
			summary.MeanTotalOps[c.Label] += float64(c.TotalOps) / float64(numSeeds)
			summary.MeanActiveParameters[c.Label] += float64(c.ActiveParameters) / float64(numSeeds)
		}

		summary.Seeds = append(summary.Seeds, SeedBenchmark{
			Seed:              s,
			EvolvingQuadratic: eq,
			FixedQuadratic:    fq,
			EvolvingScalar:    es,
			FixedScalar:       fs,
		})

		fmt.Printf("%-6d | %.6f     | %.6f     | %.6f     | %.6f     | %d\n",
			s, eq.TestLoss, fq.TestLoss, es.TestLoss, fs.TestLoss, eq.TotalOps)
	}

	summary.NamingCriterionMet = numSeeds >= 10 &&
		summary.WinsVsFixedQuadratic >= 8 &&
		summary.WinsVsFixedScalar >= 8

	fmt.Println("\nSummary (mean test loss / mean active params / mean total ops):")
	for _, label := range []string{"evolving_quadratic", "fixed_quadratic", "evolving_scalar", "fixed_scalar"} {
		fmt.Printf("  %-20s test=%.6f  params=%.1f  ops=%.0f\n",
			label, summary.MeanTestLoss[label], summary.MeanActiveParameters[label], summary.MeanTotalOps[label])
	}
	fmt.Printf("Wins (evolving_quadratic vs fixed_quadratic at matched compute): %d/%d\n", summary.WinsVsFixedQuadratic, numSeeds)
	fmt.Printf("Wins (evolving_quadratic vs fixed_scalar at matched compute):    %d/%d\n", summary.WinsVsFixedScalar, numSeeds)
	fmt.Printf("Naming criterion met (>=8/10 vs both controls):                  %v\n", summary.NamingCriterionMet)

	outPath := filepath.Join("runs", fmt.Sprintf("benchmark_%s.json", cfg.Task))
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
