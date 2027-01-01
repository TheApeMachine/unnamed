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

type Result struct {
	Label           string                 `json:"label"`
	Architecture    string                 `json:"architecture"`
	FinalHidden     int                    `json:"final_hidden"`
	Density         float64                `json:"density"`
	TestBPC         float64                `json:"test_bpc"`
	TestPerplexity  float64                `json:"test_perplexity"`
	TestAccuracy    float64                `json:"test_accuracy"`
	WordHitRate     float64                `json:"word_hit_rate"`
	MeanGenEntropy  float64                `json:"mean_gen_entropy"`
	Parameters      int                    `json:"active_parameters"`
	DegreeHistogram [4]int                 `json:"degree_histogram"`
	Steps           int                    `json:"steps"`
	RewireSwaps     int                    `json:"rewire_swaps"`
	TotalOps        int64                  `json:"total_ops"`
	CheckpointFile  string                 `json:"checkpoint_file,omitempty"`
	CheckpointSHA   string                 `json:"checkpoint_sha256,omitempty"`
	SampleText      string                 `json:"sample_text"`
	Compute         substrate.ComputeStats `json:"compute"`
}

func extractWords(text string) map[string]bool {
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

func main() {
	corpusPath := flag.String("corpus", "data/blended_4m.txt", "path to text corpus")
	embDim := flag.Int("emb", 16, "embedding dim")
	denseH := flag.Int("hidden", 64, "dense baseline hidden dim per layer")
	wideH := flag.Int("wide-hidden", 96, "wide hidden dim per layer for dense/static/RigL comparisons")
	density := flag.Float64("density", 0.42, "weight density for wide sparse true GRUs")
	chunkLen := flag.Int("chunk", 64, "BPTT chunk length")
	budget := flag.Int64("budget", 1200000000000, "exact FLOP budget per model")
	lr := flag.Float64("lr", 0.010, "peak learning rate (3% linear warmup + cosine decay)")
	rewireEvery := flag.Int("rewire-every", 200, "RigL rewiring interval in steps")
	rewireFrac := flag.Float64("rewire-frac", 0.25, "initial RigL cosine-annealed swap fraction")
	seed := flag.Int64("seed", 5000, "random seed")
	flag.Parse()

	raw, err := os.ReadFile(*corpusPath)
	if err != nil {
		panic(err)
	}
	text := string(raw)
	vocab := seq.NewVocab(text)
	allIDs := vocab.Encode(text)
	n := len(allIDs)
	trainIDs := allIDs[:int(float64(n)*0.80)]
	valFull := allIDs[int(float64(n)*0.80):int(float64(n)*0.90)]
	testIDs := allIDs[int(float64(n)*0.90):]
	if len(valFull) > 4000 {
		valFull = valFull[:4000]
	}
	if len(testIDs) > 4000 {
		testIDs = testIDs[:4000]
	}
	valProbe := valFull
	if len(valProbe) > 512 {
		valProbe = valProbe[:512]
	}
	trainWords := extractWords(vocab.Decode(trainIDs))
	prompt := "Once upon a time, "
	corpusBase := strings.TrimSuffix(filepath.Base(*corpusPath), filepath.Ext(*corpusPath))

	if err := os.MkdirAll("runs", 0o755); err != nil {
		panic(err)
	}

	avgEnt := func(traces []seq.TokenTrace) float64 {
		if len(traces) == 0 {
			return 0
		}
		sum := 0.0
		for _, tr := range traces {
			sum += tr.Entropy
		}
		return sum / float64(len(traces))
	}

	saveJSON := func(label string, model any) (string, string) {
		ckptFile := filepath.Join("runs", fmt.Sprintf("checkpoint_stage3e_%s_%s_seed%d.json", corpusBase, label, *seed))
		b, err := json.Marshal(model)
		if err != nil {
			panic(err)
		}
		if err := os.WriteFile(ckptFile, b, 0o644); err != nil {
			panic(err)
		}
		sum := sha256.Sum256(b)
		return ckptFile, hex.EncodeToString(sum[:])
	}

	fmt.Printf("Running Stage 3E 4-way True-GRU showdown: corpus=%s H=%d wide=%d density=%.2f chunk=%d budget=%dB ops\n",
		filepath.Base(*corpusPath), *denseH, *wideH, *density, *chunkLen, *budget/1_000_000_000)

	// 1. Fixed dense Cho et al. GRU (H=64)
	fmt.Printf("\n--> Training fixed_dense_true_gru_h%d (dense, budget=%dB ops)\n", *denseH, *budget/1_000_000_000)
	g64, err := seq.NewStackedTrueGRU(vocab.Size(), *embDim, *denseH, *seed)
	if err != nil {
		panic(err)
	}
	steps64, err := g64.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr)
	if err != nil {
		panic(err)
	}
	_, bpc64, acc64, _ := g64.Evaluate(testIDs)
	samp64, tr64 := g64.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	ckpt64, sha64 := saveJSON(fmt.Sprintf("fixed_dense_true_gru_h%d", *denseH), g64)
	r64 := Result{
		Label: fmt.Sprintf("fixed_dense_true_gru_h%d", *denseH), Architecture: "dense_true_gru",
		FinalHidden: *denseH, Density: 1.0,
		TestBPC: bpc64, TestPerplexity: math.Pow(2.0, bpc64), TestAccuracy: acc64,
		WordHitRate: wordHitRate(samp64, trainWords), MeanGenEntropy: avgEnt(tr64),
		Parameters: g64.Parameters(), Steps: steps64, TotalOps: g64.Compute.TotalOps(),
		CheckpointFile: ckpt64, CheckpointSHA: sha64, SampleText: samp64, Compute: g64.Compute,
	}

	// 2. Fixed dense Cho et al. GRU (H=96, tests whether wider dense is better or starved at same FLOPs)
	fmt.Printf("\n--> Training fixed_dense_true_gru_h%d (dense, budget=%dB ops)\n", *wideH, *budget/1_000_000_000)
	g96, err := seq.NewStackedTrueGRU(vocab.Size(), *embDim, *wideH, *seed)
	if err != nil {
		panic(err)
	}
	steps96, err := g96.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr)
	if err != nil {
		panic(err)
	}
	_, bpc96, acc96, _ := g96.Evaluate(testIDs)
	samp96, tr96 := g96.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	ckpt96, sha96 := saveJSON(fmt.Sprintf("fixed_dense_true_gru_h%d", *wideH), g96)
	r96 := Result{
		Label: fmt.Sprintf("fixed_dense_true_gru_h%d", *wideH), Architecture: "dense_true_gru",
		FinalHidden: *wideH, Density: 1.0,
		TestBPC: bpc96, TestPerplexity: math.Pow(2.0, bpc96), TestAccuracy: acc96,
		WordHitRate: wordHitRate(samp96, trainWords), MeanGenEntropy: avgEnt(tr96),
		Parameters: g96.Parameters(), Steps: steps96, TotalOps: g96.Compute.TotalOps(),
		CheckpointFile: ckpt96, CheckpointSHA: sha96, SampleText: samp96, Compute: g96.Compute,
	}

	// 3. Static sparse Cho et al. GRU (H=96, density=0.42, fixed random mask — isolates wide+sparse init)
	fmt.Printf("\n--> Training static_sparse_true_gru_h%d (d=%.2f, no rewiring, budget=%dB ops)\n", *wideH, *density, *budget/1_000_000_000)
	gStat, err := seq.NewSparseStackedTrueGRU(vocab.Size(), *embDim, *wideH, *density, *seed)
	if err != nil {
		panic(err)
	}
	stepsStat, _, err := gStat.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr, 0, 0)
	if err != nil {
		panic(err)
	}
	_, bpcStat, accStat, _ := gStat.Evaluate(testIDs)
	sampStat, trStat := gStat.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	ckptStat, shaStat := saveJSON(fmt.Sprintf("static_sparse_true_gru_h%d", *wideH), gStat)
	rStat := Result{
		Label: fmt.Sprintf("static_sparse_true_gru_h%d", *wideH), Architecture: "sparse_true_gru",
		FinalHidden: *wideH, Density: *density,
		TestBPC: bpcStat, TestPerplexity: math.Pow(2.0, bpcStat), TestAccuracy: accStat,
		WordHitRate: wordHitRate(sampStat, trainWords), MeanGenEntropy: avgEnt(trStat),
		Parameters: gStat.Parameters(), DegreeHistogram: gStat.DegreeHistogram(),
		Steps: stepsStat, TotalOps: gStat.Compute.TotalOps(),
		CheckpointFile: ckptStat, CheckpointSHA: shaStat, SampleText: sampStat, Compute: gStat.Compute,
	}

	// 4. Dynamic RigL sparse Cho et al. GRU (H=96, density=0.42, drop smallest |w|, grow largest |g|)
	fmt.Printf("\n--> Training rigl_sparse_true_gru_h%d (d=%.2f, every=%d frac=%.2f, budget=%dB ops)\n",
		*wideH, *density, *rewireEvery, *rewireFrac, *budget/1_000_000_000)
	gRigL, err := seq.NewSparseStackedTrueGRU(vocab.Size(), *embDim, *wideH, *density, *seed)
	if err != nil {
		panic(err)
	}
	stepsRigL, swapsRigL, err := gRigL.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr, *rewireEvery, *rewireFrac)
	if err != nil {
		panic(err)
	}
	_, bpcRigL, accRigL, _ := gRigL.Evaluate(testIDs)
	sampRigL, trRigL := gRigL.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	ckptRigL, shaRigL := saveJSON(fmt.Sprintf("rigl_sparse_true_gru_h%d", *wideH), gRigL)
	rRigL := Result{
		Label: fmt.Sprintf("rigl_sparse_true_gru_h%d", *wideH), Architecture: "sparse_true_gru",
		FinalHidden: *wideH, Density: *density,
		TestBPC: bpcRigL, TestPerplexity: math.Pow(2.0, bpcRigL), TestAccuracy: accRigL,
		WordHitRate: wordHitRate(sampRigL, trainWords), MeanGenEntropy: avgEnt(trRigL),
		Parameters: gRigL.Parameters(), DegreeHistogram: gRigL.DegreeHistogram(),
		Steps: stepsRigL, RewireSwaps: swapsRigL, TotalOps: gRigL.Compute.TotalOps(),
		CheckpointFile: ckptRigL, CheckpointSHA: shaRigL, SampleText: sampRigL, Compute: gRigL.Compute,
	}

	results := []Result{r64, r96, rStat, rRigL}
	fmt.Println("\nSummary (Stage 3E True-GRU 4-Way Showdown, matched FLOPs):")
	for _, r := range results {
		fmt.Printf("  %-28s bpc=%.4f ppl=%.2f acc=%.1f%% words=%.0f%% params=%6d steps=%5d swaps=%6d ev=%9d\n",
			r.Label, r.TestBPC, r.TestPerplexity, r.TestAccuracy*100, r.WordHitRate*100,
			r.Parameters, r.Steps, r.RewireSwaps, r.Compute.EvolveOps)
	}
	fmt.Printf("\nSample (%s, word_hit=%.0f%%, ent=%.2f bits, sha=%s):\n  %q\n",
		r64.Label, r64.WordHitRate*100, r64.MeanGenEntropy, r64.CheckpointSHA[:12], prompt+r64.SampleText)
	fmt.Printf("Sample (%s, word_hit=%.0f%%, ent=%.2f bits, sha=%s):\n  %q\n",
		rRigL.Label, rRigL.WordHitRate*100, rRigL.MeanGenEntropy, rRigL.CheckpointSHA[:12], prompt+rRigL.SampleText)

	outPath := filepath.Join("runs", fmt.Sprintf("stage3e_true_gru_4way_%s_seed%d.json", corpusBase, *seed))
	f, err := os.Create(outPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(results); err != nil {
		panic(err)
	}
	fmt.Printf("Artifact written to %s\n", outPath)
}
