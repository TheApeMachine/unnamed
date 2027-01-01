package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"unnamed/internal/seq"
)

type EvalModel interface {
	Evaluate(ids []int) (ce, bpc, acc float64, ops int64)
	Generate(vocab *seq.Vocab, prompt string, maxTokens int, temp float64, topK int, seed int64) (string, []seq.TokenTrace)
	Parameters() int
	DegreeHistogram() [4]int
}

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
	Architecture     string       `json:"architecture"`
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

func findLatestCheckpoint() (string, error) {
	matches, err := filepath.Glob(filepath.Join("runs", "checkpoint_*.json"))
	if err != nil || len(matches) == 0 {
		return "", fmt.Errorf("no checkpoints found in runs/checkpoint_*.json (run `make tinystories-2layer` or `make tinystories` first)")
	}
	type item struct {
		path string
		mod  int64
	}
	items := make([]item, 0, len(matches))
	for _, m := range matches {
		info, err := os.Stat(m)
		if err == nil {
			items = append(items, item{path: m, mod: info.ModTime().UnixNano()})
		}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].mod > items[j].mod })
	return items[0].path, nil
}

func inferCorpusForCheckpoint(ckptPath string) string {
	base := filepath.Base(ckptPath)
	candidates := []struct {
		key  string
		path string
	}{
		{"blended_4m", "data/blended_4m.txt"},
		{"tinystories_4m", "data/tinystories_4m.txt"},
		{"tinystories_1m", "data/tinystories_1m.txt"},
	}
	for _, c := range candidates {
		if strings.Contains(base, c.key) {
			if _, err := os.Stat(c.path); err == nil {
				return c.path
			}
		}
	}
	for _, c := range candidates {
		if _, err := os.Stat(c.path); err == nil {
			return c.path
		}
	}
	return ""
}

func loadCheckpoint(path string) (model EvalModel, arch string, activeH, maxH int, sha string, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", 0, 0, "", err
	}
	sum := sha256.Sum256(raw)
	sha = hex.EncodeToString(sum[:])

	var probe map[string]json.RawMessage
	if err := json.Unmarshal(raw, &probe); err != nil {
		return nil, "", 0, 0, "", err
	}

	if _, isStacked := probe["l0"]; isStacked {
		if _, isSparse := probe["density"]; isSparse {
			var g seq.SparseStackedTrueGRU
			if err := json.Unmarshal(raw, &g); err != nil {
				return nil, "", 0, 0, "", err
			}
			loaded, err := seq.NewSparseStackedTrueGRU(g.VocabSize, g.EmbedDim, g.HiddenDim, g.Density, 1)
			if err != nil {
				return nil, "", 0, 0, "", err
			}
			copy(loaded.Embed, g.Embed)
			copy(loaded.OutW, g.OutW)
			copy(loaded.OutB, g.OutB)
			copyCell := func(dst, src *seq.SparseTrueGRUCell) {
				copy(dst.Wz.Data, src.Wz.Data)
				copy(dst.Wz.Mask, src.Wz.Mask)
				copy(dst.Uz.Data, src.Uz.Data)
				copy(dst.Uz.Mask, src.Uz.Mask)
				copy(dst.Bz, src.Bz)
				copy(dst.Wr.Data, src.Wr.Data)
				copy(dst.Wr.Mask, src.Wr.Mask)
				copy(dst.Ur.Data, src.Ur.Data)
				copy(dst.Ur.Mask, src.Ur.Mask)
				copy(dst.Br, src.Br)
				copy(dst.Wh.Data, src.Wh.Data)
				copy(dst.Wh.Mask, src.Wh.Mask)
				copy(dst.Uh.Data, src.Uh.Data)
				copy(dst.Uh.Mask, src.Uh.Mask)
				copy(dst.Bh, src.Bh)
			}
			copyCell(loaded.L0, g.L0)
			copyCell(loaded.L1, g.L1)
			loaded.RebuildIndices()
			return loaded, "2layer_sparse_true_gru", loaded.HiddenDim, loaded.HiddenDim, sha, nil
		}
		if _, isTrueGRU := probe["out_w"]; isTrueGRU {
			var g seq.StackedTrueGRU
			if err := json.Unmarshal(raw, &g); err != nil {
				return nil, "", 0, 0, "", err
			}
			loaded, err := seq.NewStackedTrueGRU(g.VocabSize, g.EmbedDim, g.HiddenDim, 1)
			if err != nil {
				return nil, "", 0, 0, "", err
			}
			copy(loaded.Embed, g.Embed)
			copy(loaded.OutW, g.OutW)
			copy(loaded.OutB, g.OutB)
			copyCell := func(dst, src *seq.TrueGRUCell) {
				copy(dst.Wz, src.Wz)
				copy(dst.Uz, src.Uz)
				copy(dst.Bz, src.Bz)
				copy(dst.Wr, src.Wr)
				copy(dst.Ur, src.Ur)
				copy(dst.Br, src.Br)
				copy(dst.Wh, src.Wh)
				copy(dst.Uh, src.Uh)
				copy(dst.Bh, src.Bh)
			}
			copyCell(loaded.L0, g.L0)
			copyCell(loaded.L1, g.L1)
			return loaded, "2layer_dense_true_gru", loaded.HiddenDim, loaded.HiddenDim, sha, nil
		}

		var g seq.StackedPolyGRU
		if err := json.Unmarshal(raw, &g); err != nil {
			return nil, "", 0, 0, "", err
		}
		loaded, err := seq.NewStackedPolyGRU(g.VocabSize, g.EmbedDim, g.HiddenDim, g.ActiveHidden, g.EdgeKind, 1)
		if err != nil {
			return nil, "", 0, 0, "", err
		}
		copy(loaded.Embed, g.Embed)
		copy(loaded.L0.Wz, g.L0.Wz)
		copy(loaded.L0.Bz, g.L0.Bz)
		copy(loaded.L0.Cand.Degree, g.L0.Cand.Degree)
		copy(loaded.L0.Cand.A, g.L0.Cand.A)
		copy(loaded.L0.Cand.B, g.L0.Cand.B)
		copy(loaded.L0.Cand.C, g.L0.Cand.C)
		copy(loaded.L0.Cand.Bias, g.L0.Cand.Bias)
		copy(loaded.L1.Wz, g.L1.Wz)
		copy(loaded.L1.Bz, g.L1.Bz)
		copy(loaded.L1.Cand.Degree, g.L1.Cand.Degree)
		copy(loaded.L1.Cand.A, g.L1.Cand.A)
		copy(loaded.L1.Cand.B, g.L1.Cand.B)
		copy(loaded.L1.Cand.C, g.L1.Cand.C)
		copy(loaded.L1.Cand.Bias, g.L1.Cand.Bias)
		copy(loaded.Out.Degree, g.Out.Degree)
		copy(loaded.Out.A, g.Out.A)
		copy(loaded.Out.B, g.Out.B)
		copy(loaded.Out.C, g.Out.C)
		copy(loaded.Out.Bias, g.Out.Bias)
		loaded.L0.Cand.RebuildIndex()
		loaded.L1.Cand.RebuildIndex()
		loaded.Out.RebuildIndex()
		return loaded, "2layer_stacked_poly_gru", loaded.ActiveHidden, loaded.HiddenDim, sha, nil
	}

	var g seq.PolyGRU
	if err := json.Unmarshal(raw, &g); err != nil {
		return nil, "", 0, 0, "", err
	}
	loaded, err := seq.NewPolyGRUWithInit(g.VocabSize, g.EmbedDim, g.HiddenDim, g.ActiveHidden, g.EdgeKind, 1)
	if err != nil {
		return nil, "", 0, 0, "", err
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
	return loaded, "1layer_poly_gru", loaded.ActiveHidden, loaded.HiddenDim, sha, nil
}

func runBatchEval(
	model EvalModel,
	vocab *seq.Vocab,
	trainWords map[string]bool,
	ckptPath, sha, arch, corpusName string,
	activeH, maxH int,
	teBPC, teAcc float64,
	prompts []string,
	tokens int,
	temp float64,
	topK int,
	seed int64,
) {
	evals := make([]PromptEval, 0, len(prompts))
	for i, p := range prompts {
		gen, traces := model.Generate(vocab, p, tokens, temp, topK, seed+int64(i))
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
		CheckpointFile:   ckptPath,
		CheckpointSHA256: sha,
		Architecture:     arch,
		Corpus:           corpusName,
		VocabSize:        vocab.Size(),
		ActiveHidden:     activeH,
		HiddenDim:        maxH,
		ActiveParameters: model.Parameters(),
		DegreeHistogram:  model.DegreeHistogram(),
		TestBPC:          teBPC,
		TestPerplexity:   math.Pow(2.0, teBPC),
		TestAccuracy:     teAcc,
		Temperature:      temp,
		TopK:             topK,
		Seed:             seed,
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

func runInteractive(
	model EvalModel,
	vocab *seq.Vocab,
	trainWords map[string]bool,
	ckptPath, sha, arch, corpusName string,
	activeH, maxH int,
	teBPC, teAcc float64,
	tokens int,
	temp float64,
	topK int,
	seed int64,
	maxCtxChars int,
) {
	fmt.Println("Interactive Evaluation REPL (rolling context window enabled)")
	fmt.Println("Commands: /reset  /context  /temp <f>  /tokens <n>  /topk <k>  /eval  /quit")
	fmt.Println("Type any text and press Enter to continue from the current context window.")
	fmt.Println()

	scanner := bufio.NewScanner(os.Stdin)
	context := ""
	turn := int64(0)

	for {
		fmt.Printf("[ctx=%d/%d | T=%.2f | k=%d] > ", len(context), maxCtxChars, temp, topK)
		if !scanner.Scan() {
			fmt.Println()
			return
		}
		line := scanner.Text()
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}

		if strings.HasPrefix(trimmed, "/") {
			parts := strings.Fields(trimmed)
			switch parts[0] {
			case "/quit", "/exit":
				return
			case "/reset", "/clear":
				context = ""
				fmt.Println("Context window cleared.")
			case "/context", "/ctx":
				if context == "" {
					fmt.Println("(context window is empty)")
				} else {
					fmt.Printf("--- Current Context (%d chars) ---\n%s\n----------------------------------\n", len(context), context)
				}
			case "/temp":
				if len(parts) == 2 {
					if v, err := strconv.ParseFloat(parts[1], 64); err == nil && v > 0 {
						temp = v
						fmt.Printf("Temperature set to %.2f\n", temp)
					} else {
						fmt.Println("Usage: /temp 0.65")
					}
				}
			case "/tokens":
				if len(parts) == 2 {
					if v, err := strconv.Atoi(parts[1]); err == nil && v > 0 {
						tokens = v
						fmt.Printf("Tokens per turn set to %d\n", tokens)
					} else {
						fmt.Println("Usage: /tokens 160")
					}
				}
			case "/topk":
				if len(parts) == 2 {
					if v, err := strconv.Atoi(parts[1]); err == nil && v > 0 {
						topK = v
						fmt.Printf("Top-k set to %d\n", topK)
					} else {
						fmt.Println("Usage: /topk 8")
					}
				}
			case "/eval":
				prompts := []string{
					"Once upon a time, ",
					"The little system grew and its name was ",
					"In the light of the candle, they called it ",
				}
				runBatchEval(model, vocab, trainWords, ckptPath, sha, arch, corpusName, activeH, maxH, teBPC, teAcc, prompts, tokens, temp, topK, seed)
			default:
				fmt.Println("Unknown command. Use /reset, /context, /temp, /tokens, /topk, /eval, /quit")
			}
			continue
		}

		// Append user prompt to rolling context window.
		if context != "" && !strings.HasSuffix(context, " ") && !strings.HasSuffix(context, "\n") {
			context += " "
		}
		context += line
		if len(context) > maxCtxChars {
			context = context[len(context)-maxCtxChars:]
		}

		gen, traces := model.Generate(vocab, context, tokens, temp, topK, seed+turn)
		turn++

		meanEnt := 0.0
		for _, tr := range traces {
			meanEnt += tr.Entropy
		}
		if len(traces) > 0 {
			meanEnt /= float64(len(traces))
		}
		whr := wordHitRate(gen, trainWords)

		fmt.Printf("\n%s%s\n", line, gen)
		fmt.Printf("  [word_hit=%.0f%% | mean_ent=%.2f bits | %d chars generated]\n\n", whr*100, meanEnt, len(gen))

		context += gen
		if len(context) > maxCtxChars {
			context = context[len(context)-maxCtxChars:]
		}
	}
}

func main() {
	ckptPath := flag.String("ckpt", "", "path to checkpoint JSON (defaults to latest runs/checkpoint_*.json)")
	corpusPath := flag.String("corpus", "", "path to corpus used to build vocab (auto-inferred if omitted)")
	tokens := flag.Int("tokens", 160, "number of characters to generate per prompt")
	temp := flag.Float64("temp", 0.65, "sampling temperature")
	topK := flag.Int("top-k", 8, "top-k sampling cutoff")
	seed := flag.Int64("seed", 777, "sampling seed")
	maxCtx := flag.Int("max-ctx", 512, "rolling context window size in characters for interactive mode")
	interactive := flag.Bool("interactive", false, "launch interactive evaluation REPL with rolling context window")
	customPrompt := flag.String("prompt", "", "optional single custom prompt (non-interactive)")
	flag.Parse()

	ckpt := *ckptPath
	if ckpt == "" {
		latest, err := findLatestCheckpoint()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		ckpt = latest
	}

	cPath := *corpusPath
	if cPath == "" {
		cPath = inferCorpusForCheckpoint(ckpt)
	}

	var text string
	corpusName := "builtin"
	if cPath != "" {
		rawCorpus, err := os.ReadFile(cPath)
		if err != nil {
			panic(err)
		}
		text = string(rawCorpus)
		corpusName = filepath.Base(cPath)
	} else {
		text = seq.DefaultCorpus()
	}

	vocab := seq.NewVocab(text)
	allIDs := vocab.Encode(text)
	vaEnd := int(float64(len(allIDs)) * 0.90)
	testIDs := allIDs[vaEnd:]
	if len(testIDs) > 4000 {
		testIDs = testIDs[:4000]
	}
	trainWords := extractWords(vocab.Decode(allIDs[:int(float64(len(allIDs))*0.80)]))

	model, arch, activeH, maxH, sha, err := loadCheckpoint(ckpt)
	if err != nil {
		panic(err)
	}

	_, teBPC, teAcc, _ := model.Evaluate(testIDs)

	fmt.Printf("Stage 4 Model Evaluation (%s)\n", arch)
	fmt.Printf("  checkpoint: %s\n  sha256:     %s\n  corpus:     %s (vocab=%d)\n", ckpt, sha[:16], corpusName, vocab.Size())
	fmt.Printf("  topology:   hidden=%d/%d  params=%d  degrees=%v\n", activeH, maxH, model.Parameters(), model.DegreeHistogram())
	fmt.Printf("  held-out:   bpc=%.4f  ppl=%.2f  acc=%.1f%%\n\n", teBPC, math.Pow(2.0, teBPC), teAcc*100)

	if *interactive {
		runInteractive(model, vocab, trainWords, ckpt, sha, arch, corpusName, activeH, maxH, teBPC, teAcc, *tokens, *temp, *topK, *seed, *maxCtx)
		return
	}

	prompts := []string{
		"Once upon a time, ",
		"The little system grew and its name was ",
		"In the light of the candle, they called it ",
	}
	if *customPrompt != "" {
		prompts = []string{*customPrompt}
	}
	runBatchEval(model, vocab, trainWords, ckpt, sha, arch, corpusName, activeH, maxH, teBPC, teAcc, prompts, *tokens, *temp, *topK, *seed)
}
