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
)

type PromptEval struct {
	Prompt        string           `json:"prompt"`
	GeneratedText string           `json:"generated_text"`
	WordHitRate   float64          `json:"word_hit_rate"`
	MeanEntropy   float64          `json:"mean_entropy_bits"`
	TokenTraces   []seq.TokenTrace `json:"token_traces"`
}

type Stage4Artifact struct {
	CheckpointFile   string       `json:"checkpoint_file"`
	CheckpointSHA256 string       `json:"checkpoint_sha256"`
	Corpus           string       `json:"corpus"`
	VocabSize        int          `json:"vocab_size"`
	ActiveHidden     int          `json:"active_hidden"`
	HiddenDim        int          `json:"hidden_dim"`
	ActiveParameters int          `json:"active_parameters"`
	DegreeHistogram  [4]int       `json:"degree_histogram"`
	TestBPC          float64      `json:"test_bpc"`
	TestPerplexity   float64      `json:"test_perplexity"`
	TestAccuracy     float64      `json:"test_accuracy"`
	Temperature      float64      `json:"temperature"`
	TopK             int          `json:"top_k"`
	Seed             int64        `json:"seed"`
	Generations      []PromptEval `json:"generations"`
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

func loadCheckpoint(path string) (*seq.PolyGRU, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	sum := sha256.Sum256(raw)
	sha := hex.EncodeToString(sum[:])

	var g seq.PolyGRU
	if err := json.Unmarshal(raw, &g); err != nil {
		return nil, "", err
	}
	// Re-hydrate transient scratch buffers and sparse adjacency indices.
	loaded, err := seq.NewPolyGRUWithInit(g.VocabSize, g.EmbedDim, g.HiddenDim, g.ActiveHidden, g.EdgeKind, 1)
	if err != nil {
		return nil, "", err
	}
	copy(loaded.Embed, g.Embed)
	copy(loaded.Wz, g.Wz)
	copy(loaded.Bz, g.Bz)
	copy(loaded.Cand.Degree, g.Cand.Degree)
	copy(loaded.Cand.A, g.Cand.A)
	copy(loaded.Cand.B, g.Cand.B)
	copy(loaded.Cand.C, g.Cand.C)
	copy(loaded.Cand.Bias, g.Cand.Bias)
	copy(loaded.Out.Degree, g.Out.Degree)
	copy(loaded.Out.A, g.Out.A)
	copy(loaded.Out.B, g.Out.B)
	copy(loaded.Out.C, g.Out.C)
	copy(loaded.Out.Bias, g.Out.Bias)
	loaded.Cand.RebuildIndex()
	loaded.Out.RebuildIndex()
	return loaded, sha, nil
}

func main() {
	ckptPath := flag.String("ckpt", "", "path to saved PolyGRU checkpoint JSON")
	corpusPath := flag.String("corpus", "data/tinystories_1m.txt", "path to training corpus used to build vocab")
	tokens := flag.Int("tokens", 160, "number of characters to generate per prompt")
	temp := flag.Float64("temp", 0.65, "sampling temperature")
	topK := flag.Int("top-k", 8, "top-k sampling cutoff")
	seed := flag.Int64("seed", 777, "sampling seed")
	customPrompt := flag.String("prompt", "", "optional single custom prompt")
	flag.Parse()

	if *ckptPath == "" {
		fmt.Fprintln(os.Stderr, "usage: go run ./cmd/stage4 -ckpt runs/checkpoint_....json [-corpus data/tinystories_1m.txt]")
		os.Exit(1)
	}

	rawCorpus, err := os.ReadFile(*corpusPath)
	if err != nil {
		panic(err)
	}
	text := string(rawCorpus)
	vocab := seq.NewVocab(text)
	allIDs := vocab.Encode(text)
	vaEnd := int(float64(len(allIDs)) * 0.90)
	testIDs := allIDs[vaEnd:]
	if len(testIDs) > 4000 {
		testIDs = testIDs[:4000]
	}
	trainWords := extractWords(vocab.Decode(allIDs[:int(float64(len(allIDs))*0.80)]))

	g, sha, err := loadCheckpoint(*ckptPath)
	if err != nil {
		panic(err)
	}

	_, teBPC, teAcc, _ := g.Evaluate(testIDs)

	prompts := []string{
		"Once upon a time, ",
		"One day, a little ",
		"The little girl named ",
	}
	if *customPrompt != "" {
		prompts = []string{*customPrompt}
	}

	evals := make([]PromptEval, 0, len(prompts))
	fmt.Printf("Stage 4 Auditable Evaluation\n")
	fmt.Printf("  checkpoint: %s\n  sha256:     %s\n  hidden:     %d/%d  params=%d  degrees=%v\n",
		*ckptPath, sha, g.ActiveHidden, g.HiddenDim, g.Parameters(), g.DegreeHistogram())
	fmt.Printf("  held-out:   bpc=%.4f  ppl=%.2f  acc=%.1f%%\n\n", teBPC, math.Pow(2.0, teBPC), teAcc*100)

	for i, p := range prompts {
		gen, traces := g.Generate(vocab, p, *tokens, *temp, *topK, *seed+int64(i))
		meanEnt := 0.0
		for _, tr := range traces {
			meanEnt += tr.Entropy
		}
		if len(traces) > 0 {
			meanEnt /= float64(len(traces))
		}
		whr := wordHitRate(gen, trainWords)
		evals = append(evals, PromptEval{
			Prompt:        p,
			GeneratedText: gen,
			WordHitRate:   whr,
			MeanEntropy:   meanEnt,
			TokenTraces:   traces,
		})
		fmt.Printf("[Prompt %d | word_hit=%.0f%% | mean_ent=%.2f bits]\n  %q\n\n", i+1, whr*100, meanEnt, p+gen)
	}

	artifact := Stage4Artifact{
		CheckpointFile:   *ckptPath,
		CheckpointSHA256: sha,
		Corpus:           filepath.Base(*corpusPath),
		VocabSize:        vocab.Size(),
		ActiveHidden:     g.ActiveHidden,
		HiddenDim:        g.HiddenDim,
		ActiveParameters: g.Parameters(),
		DegreeHistogram:  g.DegreeHistogram(),
		TestBPC:          teBPC,
		TestPerplexity:   math.Pow(2.0, teBPC),
		TestAccuracy:     teAcc,
		Temperature:      *temp,
		TopK:             *topK,
		Seed:             *seed,
		Generations:      evals,
	}

	outPath := filepath.Join("runs", fmt.Sprintf("stage4_eval_%s.json", sha[:12]))
	f, err := os.Create(outPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(artifact); err != nil {
		panic(err)
	}
	fmt.Printf("Auditable evaluation artifact written to %s\n", outPath)
}
