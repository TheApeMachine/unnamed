package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"unnamed/internal/seq"
	"unnamed/internal/substrate"
)

type Stage3BConfig struct {
	Corpus           string    `json:"corpus"`
	VocabSize        int       `json:"vocab_size"`
	EmbedDim         int       `json:"embed_dim"`
	HiddenDim        int       `json:"hidden_dim"`
	InitHidden       int       `json:"init_hidden"`
	ChunkLen         int       `json:"chunk_len"`
	BudgetOps        int64     `json:"budget_ops"`
	EvolveFracs      []float64 `json:"evolve_fracs"`
	LearningRate     float64   `json:"learning_rate"`
	RelTolerance     float64   `json:"rel_tolerance"`
	MaxPruneFraction float64   `json:"max_prune_fraction"`
	Prompt           string    `json:"prompt"`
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
	TestPerplexity  float64                `json:"test_perplexity"`
	TestAccuracy    float64                `json:"test_accuracy"`
	WordHitRate     float64                `json:"word_hit_rate,omitempty"`
	MeanGenEntropy  float64                `json:"mean_gen_entropy,omitempty"`
	Parameters      int                    `json:"active_parameters"`
	DegreeHistogram [4]int                 `json:"degree_histogram"`
	Steps           int                    `json:"steps"`
	Events          int                    `json:"events"`
	Compute         substrate.ComputeStats `json:"compute"`
	TotalOps        int64                  `json:"total_ops"`
	CheckpointFile  string                 `json:"checkpoint_file,omitempty"`
	CheckpointSHA   string                 `json:"checkpoint_sha256,omitempty"`
	SampleText      string                 `json:"sample_text,omitempty"`
}

type SeedResult struct {
	Seed               int64      `json:"seed"`
	EvolvingAdaptive   CellResult `json:"evolving_adaptive"`
	FixedQuadratic     CellResult `json:"fixed_quadratic"`
	FixedQuadraticInit CellResult `json:"fixed_quadratic_init"`
	FixedScalar        CellResult `json:"fixed_scalar"`
}

type Summary struct {
	Config                   Stage3BConfig         `json:"config"`
	AdaptiveVsFixedQuadratic int                   `json:"adaptive_wins_vs_fixed_quadratic"`
	AdaptiveVsFixedQuadInit  int                   `json:"adaptive_wins_vs_fixed_quadratic_init"`
	AdaptiveVsFixedScalar    int                   `json:"adaptive_wins_vs_fixed_scalar"`
	QuadVsFixedScalar        int                   `json:"quadratic_wins_vs_fixed_scalar"`
	MeanTestBPC              map[string]float64    `json:"mean_test_bpc"`
	MeanTestPerplexity       map[string]float64    `json:"mean_test_perplexity"`
	MeanTestAcc              map[string]float64    `json:"mean_test_accuracy"`
	MeanWordHitRate          map[string]float64    `json:"mean_word_hit_rate"`
	MeanParams               map[string]float64    `json:"mean_active_parameters"`
	MeanSteps                map[string]float64    `json:"mean_steps"`
	MeanTotalOps             map[string]float64    `json:"mean_total_ops"`
	MeanEvolveOps            map[string]float64    `json:"mean_evolve_ops"`
	MeanDegreeHistogram      map[string][4]float64 `json:"mean_degree_histogram"`
	Seeds                    []SeedResult          `json:"seeds"`
}

func extractWordSet(text string) map[string]bool {
	words := make(map[string]bool)
	var cur strings.Builder
	for _, r := range text {
		if unicode.IsLetter(r) {
			cur.WriteRune(unicode.ToLower(r))
		} else {
			if cur.Len() >= 2 {
				words[cur.String()] = true
			}
			cur.Reset()
		}
	}
	if cur.Len() >= 2 {
		words[cur.String()] = true
	}
	return words
}

func wordHitRate(sample string, vocabWords map[string]bool) float64 {
	total, hits := 0, 0
	var cur strings.Builder
	flush := func() {
		if cur.Len() >= 2 {
			total++
			if vocabWords[cur.String()] {
				hits++
			}
		}
		cur.Reset()
	}
	for _, r := range sample {
		if unicode.IsLetter(r) {
			cur.WriteRune(unicode.ToLower(r))
		} else {
			flush()
		}
	}
	flush()
	if total == 0 {
		return 0
	}
	return float64(hits) / float64(total)
}

func saveCheckpoint(path string, g *seq.PolyGRU) (string, error) {
	raw, err := json.Marshal(g)
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

func runCell(
	label string,
	kind substrate.EdgeKind,
	hiddenDim int,
	initHidden int,
	evolving bool,
	saveBest bool,
	cfg Stage3BConfig,
	vocab *seq.Vocab,
	trainWords map[string]bool,
	trainIDs, valEvolve, valFull, testIDs []int,
	seed int64,
) CellResult {
	g, err := seq.NewPolyGRUWithInit(vocab.Size(), cfg.EmbedDim, hiddenDim, initHidden, kind, seed)
	if err != nil {
		panic(err)
	}
	var fracs []float64
	ecfg := substrate.EvolveConfig{
		RelTolerance:     cfg.RelTolerance,
		MaxPruneFraction: cfg.MaxPruneFraction,
		AllowPrune:       evolving,
		AllowRegrow:      evolving,
		Reallocate:       evolving,
	}
	if evolving {
		fracs = cfg.EvolveFracs
	}

	steps, evs, err := g.TrainBudget(trainIDs, valEvolve, cfg.BudgetOps, cfg.ChunkLen, 100, cfg.LearningRate, fracs, ecfg)
	if err != nil {
		panic(err)
	}

	trSlice := trainIDs
	if len(trSlice) > 2000 {
		trSlice = trSlice[:2000]
	}
	_, trBPC, _, _ := g.Evaluate(trSlice)
	_, vaBPC, _, _ := g.Evaluate(valFull)
	_, teBPC, teAcc, _ := g.Evaluate(testIDs)

	sample, traces := g.Generate(vocab, cfg.Prompt, 120, 0.7, 8, seed+555)
	meanEnt := 0.0
	for _, tr := range traces {
		meanEnt += tr.Entropy
	}
	if len(traces) > 0 {
		meanEnt /= float64(len(traces))
	}
	whr := wordHitRate(sample, trainWords)

	var ckptFile, ckptSHA string
	if saveBest {
		ckptFile = filepath.Join("runs", fmt.Sprintf("checkpoint_%s_%s_seed%d.json", cfg.Corpus, label, seed))
		sha, err := saveCheckpoint(ckptFile, g)
		if err != nil {
			panic(err)
		}
		ckptSHA = sha
	}

	return CellResult{
		Label:           label,
		EdgeKind:        kind,
		Evolving:        evolving,
		TrainBPC:        trBPC,
		ValBPC:          vaBPC,
		TestBPC:         teBPC,
		TestPerplexity:  math.Pow(2.0, teBPC),
		TestAccuracy:    teAcc,
		WordHitRate:     whr,
		MeanGenEntropy:  meanEnt,
		Parameters:      g.Parameters(),
		DegreeHistogram: g.DegreeHistogram(),
		Steps:           steps,
		Events:          len(evs),
		Compute:         g.Compute,
		TotalOps:        g.Compute.TotalOps(),
		CheckpointFile:  ckptFile,
		CheckpointSHA:   ckptSHA,
		SampleText:      sample,
	}
}

func main() {
	corpusPath := flag.String("corpus", "", "optional path to text corpus (defaults to built-in English prose)")
	seeds := flag.Int("seeds", 5, "number of independent seeds")
	seed := flag.Int64("seed", 4000, "starting seed")
	embDim := flag.Int("emb", 6, "character embedding dimension")
	hidden := flag.Int("hidden", 24, "maximum recurrent hidden state dimension")
	initHidden := flag.Int("init-hidden", 0, "initial active hidden units for evolving_adaptive (0 = hidden)")
	chunkLen := flag.Int("chunk", 24, "BPTT chunk length")
	budget := flag.Int64("budget", 1200000000, "exact FLOP budget shared by every model")
	lr := flag.Float64("lr", 0.015, "initial learning rate")
	relTol := flag.Float64("rel-tol", 0.002, "cumulative relative validation tolerance")
	maxPruneFrac := flag.Float64("max-prune-frac", 0.10, "max prune fraction per evolution pass")
	prompt := flag.String("prompt", "", "generation prompt for post-training qualitative & lexical evaluation")
	flag.Parse()

	text := seq.DefaultCorpus()
	corpusName := "builtin"
	if *corpusPath != "" {
		raw, err := os.ReadFile(*corpusPath)
		if err != nil {
			panic(err)
		}
		text = string(raw)
		corpusName = strings.TrimSuffix(filepath.Base(*corpusPath), filepath.Ext(*corpusPath))
	}

	genPrompt := *prompt
	if genPrompt == "" {
		if corpusName == "builtin" {
			genPrompt = "a learning "
		} else {
			genPrompt = "Once upon a time, "
		}
	}

	vocab := seq.NewVocab(text)
	allIDs := vocab.Encode(text)
	n := len(allIDs)
	trEnd := int(float64(n) * 0.80)
	vaEnd := int(float64(n) * 0.90)

	trainIDs := allIDs[:trEnd]
	valFull := allIDs[trEnd:vaEnd]
	testIDs := allIDs[vaEnd:]
	if len(valFull) > 4000 {
		valFull = valFull[:4000]
	}
	if len(testIDs) > 4000 {
		testIDs = testIDs[:4000]
	}
	valEvolve := valFull
	if len(valEvolve) > 384 {
		valEvolve = valEvolve[:384]
	}

	trainWords := extractWordSet(vocab.Decode(trainIDs))

	initH := *initHidden
	if initH <= 0 || initH > *hidden {
		initH = *hidden
	}
	cfg := Stage3BConfig{
		Corpus:           corpusName,
		VocabSize:        vocab.Size(),
		EmbedDim:         *embDim,
		HiddenDim:        *hidden,
		InitHidden:       initH,
		ChunkLen:         *chunkLen,
		BudgetOps:        *budget,
		EvolveFracs:      []float64{0.25, 0.55},
		LearningRate:     *lr,
		RelTolerance:     *relTol,
		MaxPruneFraction: *maxPruneFrac,
		Prompt:           genPrompt,
		Seed:             *seed,
		NumSeeds:         *seeds,
	}

	if err := os.MkdirAll("runs", 0o755); err != nil {
		panic(err)
	}

	summary := Summary{
		Config:              cfg,
		MeanTestBPC:         make(map[string]float64),
		MeanTestPerplexity:  make(map[string]float64),
		MeanTestAcc:         make(map[string]float64),
		MeanWordHitRate:     make(map[string]float64),
		MeanParams:          make(map[string]float64),
		MeanSteps:           make(map[string]float64),
		MeanTotalOps:        make(map[string]float64),
		MeanEvolveOps:       make(map[string]float64),
		MeanDegreeHistogram: make(map[string][4]float64),
		Seeds:               make([]SeedResult, 0, *seeds),
	}

	fmt.Printf("Running Stage 3B PolyGRU benchmark: corpus=%s chars=%d vocab=%d emb=%d hidden=%d (init=%d) chunk=%d budget=%dM ops seeds=%d\n",
		corpusName, len(allIDs), vocab.Size(), *embDim, *hidden, initH, *chunkLen, *budget/1_000_000, *seeds)
	fmt.Printf("%-5s | %-11s | %-11s | %-11s | %-11s\n", "seed", "evolve_adap", "fixed_quad", "fix_quad_in", "fixed_scal")

	for i := 0; i < *seeds; i++ {
		s := *seed + int64(i)
		saveFirst := i == 0
		ea := runCell("evolving_adaptive", substrate.EdgeAdaptive, cfg.HiddenDim, cfg.InitHidden, true, saveFirst, cfg, vocab, trainWords, trainIDs, valEvolve, valFull, testIDs, s)
		fq := runCell("fixed_quadratic", substrate.EdgeQuadratic, cfg.HiddenDim, cfg.HiddenDim, false, false, cfg, vocab, trainWords, trainIDs, valEvolve, valFull, testIDs, s)
		fqi := runCell("fixed_quadratic_init", substrate.EdgeQuadratic, cfg.InitHidden, cfg.InitHidden, false, false, cfg, vocab, trainWords, trainIDs, valEvolve, valFull, testIDs, s)
		fs := runCell("fixed_scalar", substrate.EdgeScalar, cfg.HiddenDim, cfg.HiddenDim, false, false, cfg, vocab, trainWords, trainIDs, valEvolve, valFull, testIDs, s)

		if ea.TestBPC < fq.TestBPC {
			summary.AdaptiveVsFixedQuadratic++
		}
		if ea.TestBPC < fqi.TestBPC {
			summary.AdaptiveVsFixedQuadInit++
		}
		if ea.TestBPC < fs.TestBPC {
			summary.AdaptiveVsFixedScalar++
		}
		if fq.TestBPC < fs.TestBPC {
			summary.QuadVsFixedScalar++
		}

		for _, c := range []CellResult{ea, fq, fqi, fs} {
			nf := float64(*seeds)
			summary.MeanTestBPC[c.Label] += c.TestBPC / nf
			summary.MeanTestPerplexity[c.Label] += c.TestPerplexity / nf
			summary.MeanTestAcc[c.Label] += c.TestAccuracy / nf
			summary.MeanWordHitRate[c.Label] += c.WordHitRate / nf
			summary.MeanParams[c.Label] += float64(c.Parameters) / nf
			summary.MeanSteps[c.Label] += float64(c.Steps) / nf
			summary.MeanTotalOps[c.Label] += float64(c.TotalOps) / nf
			summary.MeanEvolveOps[c.Label] += float64(c.Compute.EvolveOps) / nf
			h := summary.MeanDegreeHistogram[c.Label]
			for d := 0; d < 4; d++ {
				h[d] += float64(c.DegreeHistogram[d]) / nf
			}
			summary.MeanDegreeHistogram[c.Label] = h
		}

		summary.Seeds = append(summary.Seeds, SeedResult{
			Seed:               s,
			EvolvingAdaptive:   ea,
			FixedQuadratic:     fq,
			FixedQuadraticInit: fqi,
			FixedScalar:        fs,
		})

		fmt.Printf("%-5d | %.4f bpc  | %.4f bpc  | %.4f bpc  | %.4f bpc\n", s, ea.TestBPC, fq.TestBPC, fqi.TestBPC, fs.TestBPC)
	}

	fmt.Println("\nSummary (mean test BPC / PPL / acc / word-hit / params / steps / ops / degrees [d0 d1 d2 d3]):")
	for _, label := range []string{"evolving_adaptive", "fixed_quadratic", "fixed_quadratic_init", "fixed_scalar"} {
		h := summary.MeanDegreeHistogram[label]
		fmt.Printf("  %-21s bpc=%.4f ppl=%.2f acc=%.1f%% words=%.0f%% params=%6.1f steps=%5.0f ops=%10.0f (ev=%7.0f) deg=[%.0f %.0f %.0f %.0f]\n",
			label, summary.MeanTestBPC[label], summary.MeanTestPerplexity[label], summary.MeanTestAcc[label]*100,
			summary.MeanWordHitRate[label]*100, summary.MeanParams[label], summary.MeanSteps[label],
			summary.MeanTotalOps[label], summary.MeanEvolveOps[label], h[0], h[1], h[2], h[3])
	}
	fmt.Printf("Wins (evolving_adaptive vs fixed_quad[H=%d] / init[H=%d] / scalar[H=%d]): %d/%d | %d/%d | %d/%d\n",
		cfg.HiddenDim, cfg.InitHidden, cfg.HiddenDim,
		summary.AdaptiveVsFixedQuadratic, *seeds, summary.AdaptiveVsFixedQuadInit, *seeds, summary.AdaptiveVsFixedScalar, *seeds)
	fmt.Printf("Wins (fixed_quadratic vs fixed_scalar):                                  %d/%d\n",
		summary.QuadVsFixedScalar, *seeds)
	if len(summary.Seeds) > 0 {
		s0 := summary.Seeds[0]
		fmt.Printf("\nSample (evolving_adaptive, word_hit=%.0f%%, ent=%.2f bits, ckpt=%s sha=%s):\n  %q\n",
			s0.EvolvingAdaptive.WordHitRate*100, s0.EvolvingAdaptive.MeanGenEntropy,
			s0.EvolvingAdaptive.CheckpointFile, s0.EvolvingAdaptive.CheckpointSHA[:12],
			cfg.Prompt+s0.EvolvingAdaptive.SampleText)
		fmt.Printf("Sample (fixed_scalar GRU, word_hit=%.0f%%, ent=%.2f bits):\n  %q\n",
			s0.FixedScalar.WordHitRate*100, s0.FixedScalar.MeanGenEntropy,
			cfg.Prompt+s0.FixedScalar.SampleText)
	}

	outPath := filepath.Join("runs", fmt.Sprintf("stage3b_polygrus_%s_seed%d_n%d.json", corpusName, *seed, *seeds))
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
