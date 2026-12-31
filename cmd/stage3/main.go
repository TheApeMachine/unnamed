package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"unnamed/internal/seq"
	"unnamed/internal/substrate"
)

type Stage3Config struct {
	Corpus           string    `json:"corpus"`
	VocabSize        int       `json:"vocab_size"`
	ContextLen       int       `json:"context_len"`
	EmbedDim         int       `json:"embed_dim"`
	HiddenWidths     []int     `json:"hidden_widths"`
	BatchSize        int       `json:"batch_size"`
	BudgetOps        int64     `json:"budget_ops"`
	EvolveFracs      []float64 `json:"evolve_fracs"`
	LearningRate     float64   `json:"learning_rate"`
	RelTolerance     float64   `json:"rel_tolerance"`
	PlateauThreshold float64   `json:"plateau_threshold"`
	MaxPruneFraction float64   `json:"max_prune_fraction"`
	Seed             int64     `json:"seed"`
	NumSeeds         int       `json:"num_seeds"`
}

type CellResult struct {
	Label           string                 `json:"label"`
	EdgeKind        substrate.EdgeKind     `json:"edge_kind"`
	Evolving        bool                   `json:"evolving"`
	TrainBPC        float64                `json:"train_bpc"`
	ValBPC          float64                `json:"val_bpc"`
	TestBPC         float64                `json:"test_bpc"`
	TestAccuracy    float64                `json:"test_accuracy"`
	Parameters      int                    `json:"active_parameters"`
	DegreeHistogram [4]int                 `json:"degree_histogram"`
	ContextEdges    []int                  `json:"context_pos_active_edges"`
	Steps           int                    `json:"steps"`
	Events          int                    `json:"events"`
	Compute         substrate.ComputeStats `json:"compute"`
	TotalOps        int64                  `json:"total_ops"`
	SampleText      string                 `json:"sample_text,omitempty"`
}

type SeedResult struct {
	Seed              int64      `json:"seed"`
	EvolvingAdaptive  CellResult `json:"evolving_adaptive"`
	EvolvingQuadratic CellResult `json:"evolving_quadratic"`
	FixedQuadratic    CellResult `json:"fixed_quadratic"`
	EvolvingScalar    CellResult `json:"evolving_scalar"`
	FixedScalar       CellResult `json:"fixed_scalar"`
}

type Summary struct {
	Config                   Stage3Config          `json:"config"`
	AdaptiveVsFixedQuadratic int                   `json:"adaptive_wins_vs_fixed_quadratic"`
	AdaptiveVsFixedScalar    int                   `json:"adaptive_wins_vs_fixed_scalar"`
	QuadVsFixedQuadratic     int                   `json:"quadratic_wins_vs_fixed_quadratic"`
	QuadVsFixedScalar        int                   `json:"quadratic_wins_vs_fixed_scalar"`
	ScalarVsFixedScalar      int                   `json:"evolving_scalar_wins_vs_fixed_scalar"`
	MeanTestBPC              map[string]float64    `json:"mean_test_bpc"`
	MeanTestAcc              map[string]float64    `json:"mean_test_accuracy"`
	MeanParams               map[string]float64    `json:"mean_active_parameters"`
	MeanSteps                map[string]float64    `json:"mean_steps"`
	MeanTotalOps             map[string]float64    `json:"mean_total_ops"`
	MeanEvolveOps            map[string]float64    `json:"mean_evolve_ops"`
	MeanDegreeHistogram      map[string][4]float64 `json:"mean_degree_histogram"`
	MeanContextEdges         map[string][]float64  `json:"mean_context_pos_active_edges"`
	Seeds                    []SeedResult          `json:"seeds"`
}

func runEvolvingLM(label string, kind substrate.EdgeKind, cfg Stage3Config, vocab *seq.Vocab, train, valEvolve, valFull, test []seq.SeqSample, seed int64) CellResult {
	m, err := seq.NewCharLM(vocab.Size(), cfg.ContextLen, cfg.EmbedDim, cfg.HiddenWidths, kind, seed)
	if err != nil {
		panic(err)
	}
	tcfg := substrate.TrainConfig{LearningRate: cfg.LearningRate, BatchSize: cfg.BatchSize}
	ecfg := substrate.EvolveConfig{
		RelTolerance:     cfg.RelTolerance,
		PlateauThreshold: cfg.PlateauThreshold,
		MaxPruneFraction: cfg.MaxPruneFraction,
		AllowPrune:       true,
		AllowRegrow:      true,
		Reallocate:       true,
	}

	steps, evs, err := m.TrainBudgetEvolve(train, valEvolve, cfg.BudgetOps, 120, cfg.EvolveFracs, tcfg, ecfg)
	if err != nil {
		panic(err)
	}

	_, trBPC, _, _ := m.Evaluate(train[:min(512, len(train))])
	_, vaBPC, _, _ := m.Evaluate(valFull)
	_, teBPC, teAcc, _ := m.Evaluate(test)

	var sample string
	if kind == substrate.EdgeAdaptive {
		sample, _ = m.Generate(vocab, "a learning ", 60, 0.7, 5, seed+555)
	}

	return CellResult{
		Label:           label,
		EdgeKind:        kind,
		Evolving:        true,
		TrainBPC:        trBPC,
		ValBPC:          vaBPC,
		TestBPC:         teBPC,
		TestAccuracy:    teAcc,
		Parameters:      m.Parameters(),
		DegreeHistogram: m.Net.DegreeHistogram(),
		ContextEdges:    m.ActiveEdgesPerContextPos(),
		Steps:           steps,
		Events:          len(evs),
		Compute:         m.Compute,
		TotalOps:        m.Compute.TotalOps(),
		SampleText:      sample,
	}
}

func runFixedLM(label string, kind substrate.EdgeKind, cfg Stage3Config, vocab *seq.Vocab, train, valEvolve, valFull, test []seq.SeqSample, seed int64) CellResult {
	m, err := seq.NewCharLM(vocab.Size(), cfg.ContextLen, cfg.EmbedDim, cfg.HiddenWidths, kind, seed)
	if err != nil {
		panic(err)
	}
	tcfg := substrate.TrainConfig{LearningRate: cfg.LearningRate, BatchSize: cfg.BatchSize}
	steps, err := m.TrainBudgetEarlyStop(train, valEvolve, cfg.BudgetOps, 120, tcfg)
	if err != nil {
		panic(err)
	}
	_, trBPC, _, _ := m.Evaluate(train[:min(512, len(train))])
	_, vaBPC, _, _ := m.Evaluate(valFull)
	_, teBPC, teAcc, _ := m.Evaluate(test)

	return CellResult{
		Label:           label,
		EdgeKind:        kind,
		Evolving:        false,
		TrainBPC:        trBPC,
		ValBPC:          vaBPC,
		TestBPC:         teBPC,
		TestAccuracy:    teAcc,
		Parameters:      m.Parameters(),
		DegreeHistogram: m.Net.DegreeHistogram(),
		ContextEdges:    m.ActiveEdgesPerContextPos(),
		Steps:           steps,
		Compute:         m.Compute,
		TotalOps:        m.Compute.TotalOps(),
	}
}

func main() {
	corpusPath := flag.String("corpus", "", "optional path to text corpus (defaults to built-in English prose)")
	seeds := flag.Int("seeds", 5, "number of independent seeds")
	seed := flag.Int64("seed", 3000, "starting seed")
	ctxLen := flag.Int("ctx", 6, "causal character context length")
	embDim := flag.Int("emb", 4, "character embedding dimension")
	hidden := flag.Int("hidden", 24, "hidden layer width")
	batchSize := flag.Int("batch", 32, "mini-batch size")
	budget := flag.Int64("budget", 1200000000, "exact FLOP budget shared by every model")
	lr := flag.Float64("lr", 0.015, "initial learning rate")
	relTol := flag.Float64("rel-tol", 0.002, "cumulative relative validation tolerance")
	plateau := flag.Float64("plateau", 0.01, "plateau threshold")
	maxPruneFrac := flag.Float64("max-prune-frac", 0.10, "max prune fraction per evolution pass")
	flag.Parse()

	text := seq.DefaultCorpus()
	corpusName := "builtin"
	if *corpusPath != "" {
		raw, err := os.ReadFile(*corpusPath)
		if err != nil {
			panic(err)
		}
		text = string(raw)
		corpusName = filepath.Base(*corpusPath)
	}

	vocab := seq.NewVocab(text)
	allIDs := vocab.Encode(text)
	n := len(allIDs)
	trEnd := int(float64(n) * 0.75)
	vaEnd := int(float64(n) * 0.875)

	train := seq.BuildWindows(allIDs[:trEnd], *ctxLen)
	valFull := seq.BuildWindows(allIDs[trEnd:vaEnd], *ctxLen)
	test := seq.BuildWindows(allIDs[vaEnd:], *ctxLen)
	valEvolve := valFull
	if len(valEvolve) > 512 {
		valEvolve = valEvolve[:512]
	}

	cfg := Stage3Config{
		Corpus:           corpusName,
		VocabSize:        vocab.Size(),
		ContextLen:       *ctxLen,
		EmbedDim:         *embDim,
		HiddenWidths:     []int{*hidden},
		BatchSize:        *batchSize,
		BudgetOps:        *budget,
		EvolveFracs:      []float64{0.35, 0.65},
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
		MeanTestBPC:         make(map[string]float64),
		MeanTestAcc:         make(map[string]float64),
		MeanParams:          make(map[string]float64),
		MeanSteps:           make(map[string]float64),
		MeanTotalOps:        make(map[string]float64),
		MeanEvolveOps:       make(map[string]float64),
		MeanDegreeHistogram: make(map[string][4]float64),
		MeanContextEdges:    make(map[string][]float64),
		Seeds:               make([]SeedResult, 0, *seeds),
	}

	fmt.Printf("Running Stage 3 symmetric-FLOP CharLM benchmark: corpus=%s chars=%d vocab=%d ctx=%d emb=%d hidden=%v budget=%dM ops seeds=%d\n",
		corpusName, len(allIDs), vocab.Size(), *ctxLen, *embDim, cfg.HiddenWidths, *budget/1_000_000, *seeds)
	fmt.Printf("%-5s | %-11s | %-11s | %-11s | %-11s | %-11s\n",
		"seed", "evolve_adap", "evolve_quad", "fixed_quad", "evolve_scal", "fixed_scal")

	for i := 0; i < *seeds; i++ {
		s := *seed + int64(i)
		ea := runEvolvingLM("evolving_adaptive", substrate.EdgeAdaptive, cfg, vocab, train, valEvolve, valFull, test, s)
		eq := runEvolvingLM("evolving_quadratic", substrate.EdgeQuadratic, cfg, vocab, train, valEvolve, valFull, test, s)
		fq := runFixedLM("fixed_quadratic", substrate.EdgeQuadratic, cfg, vocab, train, valEvolve, valFull, test, s)
		es := runEvolvingLM("evolving_scalar", substrate.EdgeScalar, cfg, vocab, train, valEvolve, valFull, test, s)
		fs := runFixedLM("fixed_scalar", substrate.EdgeScalar, cfg, vocab, train, valEvolve, valFull, test, s)

		if ea.TestBPC < fq.TestBPC {
			summary.AdaptiveVsFixedQuadratic++
		}
		if ea.TestBPC < fs.TestBPC {
			summary.AdaptiveVsFixedScalar++
		}
		if eq.TestBPC < fq.TestBPC {
			summary.QuadVsFixedQuadratic++
		}
		if eq.TestBPC < fs.TestBPC {
			summary.QuadVsFixedScalar++
		}
		if es.TestBPC < fs.TestBPC {
			summary.ScalarVsFixedScalar++
		}

		for _, c := range []CellResult{ea, eq, fq, es, fs} {
			nf := float64(*seeds)
			summary.MeanTestBPC[c.Label] += c.TestBPC / nf
			summary.MeanTestAcc[c.Label] += c.TestAccuracy / nf
			summary.MeanParams[c.Label] += float64(c.Parameters) / nf
			summary.MeanSteps[c.Label] += float64(c.Steps) / nf
			summary.MeanTotalOps[c.Label] += float64(c.TotalOps) / nf
			summary.MeanEvolveOps[c.Label] += float64(c.Compute.EvolveOps) / nf
			h := summary.MeanDegreeHistogram[c.Label]
			for d := 0; d < 4; d++ {
				h[d] += float64(c.DegreeHistogram[d]) / nf
			}
			summary.MeanDegreeHistogram[c.Label] = h
			if _, ok := summary.MeanContextEdges[c.Label]; !ok {
				summary.MeanContextEdges[c.Label] = make([]float64, *ctxLen)
			}
			for p, cnt := range c.ContextEdges {
				summary.MeanContextEdges[c.Label][p] += float64(cnt) / nf
			}
		}

		summary.Seeds = append(summary.Seeds, SeedResult{
			Seed:              s,
			EvolvingAdaptive:  ea,
			EvolvingQuadratic: eq,
			FixedQuadratic:    fq,
			EvolvingScalar:    es,
			FixedScalar:       fs,
		})

		fmt.Printf("%-5d | %.4f bpc  | %.4f bpc  | %.4f bpc  | %.4f bpc  | %.4f bpc\n",
			s, ea.TestBPC, eq.TestBPC, fq.TestBPC, es.TestBPC, fs.TestBPC)
	}

	fmt.Println("\nSummary (mean test BPC / acc / active params / steps / ops / degrees [d0 d1 d2 d3] / ctx pos [oldest..newest]):")
	for _, label := range []string{"evolving_adaptive", "evolving_quadratic", "fixed_quadratic", "evolving_scalar", "fixed_scalar"} {
		h := summary.MeanDegreeHistogram[label]
		fmt.Printf("  %-20s bpc=%.4f acc=%.1f%% params=%6.1f steps=%6.0f ops=%10.0f (ev=%7.0f) deg=[%.0f %.0f %.0f %.0f] ctx=%s\n",
			label, summary.MeanTestBPC[label], summary.MeanTestAcc[label]*100,
			summary.MeanParams[label], summary.MeanSteps[label], summary.MeanTotalOps[label], summary.MeanEvolveOps[label],
			h[0], h[1], h[2], h[3], fmtFloats(summary.MeanContextEdges[label]))
	}
	fmt.Printf("Wins (evolving_adaptive vs fixed_quadratic / fixed_scalar):  %d/%d | %d/%d\n",
		summary.AdaptiveVsFixedQuadratic, *seeds, summary.AdaptiveVsFixedScalar, *seeds)
	fmt.Printf("Wins (evolving_quadratic vs fixed_quadratic / fixed_scalar): %d/%d | %d/%d\n",
		summary.QuadVsFixedQuadratic, *seeds, summary.QuadVsFixedScalar, *seeds)
	fmt.Printf("Wins (evolving_scalar vs fixed_scalar):                      %d/%d\n",
		summary.ScalarVsFixedScalar, *seeds)
	if len(summary.Seeds) > 0 {
		fmt.Printf("\nAutoregressive sample (evolving_adaptive, prompt=\"a learning \"):\n  \"a learning %s\"\n",
			summary.Seeds[0].EvolvingAdaptive.SampleText)
	}

	outPath := filepath.Join("runs", fmt.Sprintf("stage3_%s_seed%d_n%d.json", corpusName, *seed, *seeds))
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
