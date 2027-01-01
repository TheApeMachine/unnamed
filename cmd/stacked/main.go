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
	FinalHidden     int                    `json:"final_hidden"`
	TestBPC         float64                `json:"test_bpc"`
	TestPerplexity  float64                `json:"test_perplexity"`
	TestAccuracy    float64                `json:"test_accuracy"`
	WordHitRate     float64                `json:"word_hit_rate"`
	MeanGenEntropy  float64                `json:"mean_gen_entropy"`
	Parameters      int                    `json:"active_parameters"`
	DegreeHistogram [4]int                 `json:"degree_histogram"`
	Steps           int                    `json:"steps"`
	Events          int                    `json:"events"`
	TotalOps        int64                  `json:"total_ops"`
	BasisStats      *seq.BasisStats        `json:"basis_stats,omitempty"`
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
	hidden := flag.Int("hidden", 64, "hidden dim per layer")
	chunkLen := flag.Int("chunk", 64, "BPTT chunk length")
	budget := flag.Int64("budget", 1200000000000, "exact hoisted FLOP budget per model")
	lr := flag.Float64("lr", 0.010, "peak learning rate (3% linear warmup + cosine decay)")
	promoPerPass := flag.Float64("promo-frac", 0.15, "fraction of edges promoted per checkpoint for bottom-up adaptive")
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

	saveMGU := func(label string, g *seq.StackedPolyGRU) (string, string) {
		ckptFile := filepath.Join("runs", fmt.Sprintf("checkpoint_2layer_%s_%s_seed%d.json", corpusBase, label, *seed))
		b, err := json.Marshal(g)
		if err != nil {
			panic(err)
		}
		if err := os.WriteFile(ckptFile, b, 0o644); err != nil {
			panic(err)
		}
		sum := sha256.Sum256(b)
		return ckptFile, hex.EncodeToString(sum[:])
	}

	fmt.Printf("Running hoisted-basis 4-way 2-layer benchmark: corpus=%s H=%d chunk=%d budget=%dB ops\n",
		filepath.Base(*corpusPath), *hidden, *chunkLen, *budget/1_000_000_000)

	// 1. Bottom-up adaptive MGU: starts cheap scalar (d=1), promotes top promoPerPass at 20% & 40%.
	fmt.Printf("\n--> Training bottom_up_adaptive_mgu (H=%d, d=1->2, budget=%dB ops)\n", *hidden, *budget/1_000_000_000)
	gBU, err := seq.NewStackedPolyGRU(vocab.Size(), *embDim, *hidden, *hidden, substrate.EdgeAdaptive, *seed)
	if err != nil {
		panic(err)
	}
	stepsBU, evsBU, err := gBU.TrainBudgetBottomUp(trainIDs, valProbe, *budget, *chunkLen, 100, *lr, 2, []float64{0.20, 0.40}, *promoPerPass)
	if err != nil {
		panic(err)
	}
	_, teBPCBU, teAccBU, _ := gBU.Evaluate(testIDs)
	sampBU, trBU := gBU.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	bsBU := gBU.MeasureBasisStats(valFull)
	ckptBU, shaBU := saveMGU("bottom_up_adaptive_mgu", gBU)
	rBU := Result{
		Label: "bottom_up_adaptive_mgu", FinalHidden: *hidden,
		TestBPC: teBPCBU, TestPerplexity: math.Pow(2.0, teBPCBU), TestAccuracy: teAccBU,
		WordHitRate: wordHitRate(sampBU, trainWords), MeanGenEntropy: avgEnt(trBU),
		Parameters: gBU.Parameters(), DegreeHistogram: gBU.DegreeHistogram(),
		Steps: stepsBU, Events: len(evsBU), TotalOps: gBU.Compute.TotalOps(),
		BasisStats: &bsBU, CheckpointFile: ckptBU, CheckpointSHA: shaBU,
		SampleText: sampBU, Compute: gBU.Compute,
	}

	// 2. Fixed quadratic MGU (H=64, hoisted FLOPs: 2x scalar/edge).
	fmt.Printf("\n--> Training fixed_2layer_quad_mgu (H=%d, d=2 hoisted, budget=%dB ops)\n", *hidden, *budget/1_000_000_000)
	gQuad, err := seq.NewStackedPolyGRU(vocab.Size(), *embDim, *hidden, *hidden, substrate.EdgeQuadratic, *seed)
	if err != nil {
		panic(err)
	}
	stepsQ, _, _, err := gQuad.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr, 0, 0.008, nil, substrate.EvolveConfig{})
	if err != nil {
		panic(err)
	}
	_, teBPCQ, teAccQ, _ := gQuad.Evaluate(testIDs)
	sampQ, trQ := gQuad.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	bsQ := gQuad.MeasureBasisStats(valFull)
	ckptQ, shaQ := saveMGU("fixed_2layer_quad_mgu", gQuad)
	rQuad := Result{
		Label: "fixed_2layer_quad_mgu", FinalHidden: *hidden,
		TestBPC: teBPCQ, TestPerplexity: math.Pow(2.0, teBPCQ), TestAccuracy: teAccQ,
		WordHitRate: wordHitRate(sampQ, trainWords), MeanGenEntropy: avgEnt(trQ),
		Parameters: gQuad.Parameters(), DegreeHistogram: gQuad.DegreeHistogram(),
		Steps: stepsQ, TotalOps: gQuad.Compute.TotalOps(),
		BasisStats: &bsQ, CheckpointFile: ckptQ, CheckpointSHA: shaQ,
		SampleText: sampQ, Compute: gQuad.Compute,
	}

	// 3. Fixed scalar MGU (H=64, compute-optimal 1-gate MGU control).
	fmt.Printf("\n--> Training fixed_2layer_scalar_mgu (H=%d, d=1, budget=%dB ops)\n", *hidden, *budget/1_000_000_000)
	gScal, err := seq.NewStackedPolyGRU(vocab.Size(), *embDim, *hidden, *hidden, substrate.EdgeScalar, *seed)
	if err != nil {
		panic(err)
	}
	stepsS, _, _, err := gScal.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr, 0, 0.008, nil, substrate.EvolveConfig{})
	if err != nil {
		panic(err)
	}
	_, teBPCS, teAccS, _ := gScal.Evaluate(testIDs)
	sampS, trS := gScal.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	rScal := Result{
		Label: "fixed_2layer_scalar_mgu", FinalHidden: *hidden,
		TestBPC: teBPCS, TestPerplexity: math.Pow(2.0, teBPCS), TestAccuracy: teAccS,
		WordHitRate: wordHitRate(sampS, trainWords), MeanGenEntropy: avgEnt(trS),
		Parameters: gScal.Parameters(), DegreeHistogram: gScal.DegreeHistogram(),
		Steps: stepsS, TotalOps: gScal.Compute.TotalOps(),
		SampleText: sampS, Compute: gScal.Compute,
	}

	// 4. True 2-gate Cho et al. (2014) GRU (H=64, update gate z_t + reset gate r_t * h_{t-1}).
	fmt.Printf("\n--> Training fixed_2layer_true_gru (H=%d, 2-gate Cho GRU, budget=%dB ops)\n", *hidden, *budget/1_000_000_000)
	gGRU, err := seq.NewStackedTrueGRU(vocab.Size(), *embDim, *hidden, *seed)
	if err != nil {
		panic(err)
	}
	stepsG, err := gGRU.TrainBudget(trainIDs, valProbe, *budget, *chunkLen, 100, *lr)
	if err != nil {
		panic(err)
	}
	_, teBPCG, teAccG, _ := gGRU.Evaluate(testIDs)
	sampG, trG := gGRU.Generate(vocab, prompt, 180, 0.65, 8, *seed+777)
	rGRU := Result{
		Label: "fixed_2layer_true_gru", FinalHidden: *hidden,
		TestBPC: teBPCG, TestPerplexity: math.Pow(2.0, teBPCG), TestAccuracy: teAccG,
		WordHitRate: wordHitRate(sampG, trainWords), MeanGenEntropy: avgEnt(trG),
		Parameters: gGRU.Parameters(), DegreeHistogram: [4]int{0, 0, 0, 0},
		Steps: stepsG, TotalOps: gGRU.Compute.TotalOps(),
		SampleText: sampG, Compute: gGRU.Compute,
	}

	results := []Result{rBU, rQuad, rScal, rGRU}
	fmt.Println("\nSummary (Hoisted-Basis 4-Way Comparison, matched FLOPs):")
	for _, r := range results {
		fmt.Printf("  %-24s bpc=%.4f ppl=%.2f acc=%.1f%% words=%.0f%% params=%6d steps=%5d ev=%9d deg=%v\n",
			r.Label, r.TestBPC, r.TestPerplexity, r.TestAccuracy*100, r.WordHitRate*100,
			r.Parameters, r.Steps, r.Compute.EvolveOps, r.DegreeHistogram)
	}
	fmt.Printf("\nHidden-state BasisStats (fixed_2layer_quad_mgu on valFull, n=%d):\n", bsQ.Samples)
	fmt.Printf("  L0: mean(h)=%+.4f std(h)=%.4f E[P2(h)]=%+.4f E[h*P2(h)]=%+.4f\n", bsQ.MeanH0, bsQ.StdH0, bsQ.MeanP2H0, bsQ.MeanHP2H0)
	fmt.Printf("  L1: mean(h)=%+.4f std(h)=%.4f E[P2(h)]=%+.4f E[h*P2(h)]=%+.4f\n", bsQ.MeanH1, bsQ.StdH1, bsQ.MeanP2H1, bsQ.MeanHP2H1)
	fmt.Printf("\nSample (bottom_up_adaptive_mgu, word_hit=%.0f%%, ent=%.2f bits, sha=%s):\n  %q\n",
		rBU.WordHitRate*100, rBU.MeanGenEntropy, rBU.CheckpointSHA[:12], prompt+rBU.SampleText)
	fmt.Printf("Sample (fixed_2layer_quad_mgu, word_hit=%.0f%%, ent=%.2f bits, sha=%s):\n  %q\n",
		rQuad.WordHitRate*100, rQuad.MeanGenEntropy, rQuad.CheckpointSHA[:12], prompt+rQuad.SampleText)
	fmt.Printf("Sample (fixed_2layer_true_gru, word_hit=%.0f%%, ent=%.2f bits):\n  %q\n",
		rGRU.WordHitRate*100, rGRU.MeanGenEntropy, prompt+rGRU.SampleText)

	outPath := filepath.Join("runs", fmt.Sprintf("stage3d_hoisted_4way_%s_seed%d.json", corpusBase, *seed))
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
