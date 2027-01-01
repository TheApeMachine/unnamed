TASK        ?= multidim_sparse
SEEDS       ?= 10
SEED        ?= 7
STEPS       ?= 200
GENERATIONS ?= 6
WARMUP      ?= 1
HIDDEN      ?= 10
INIT_HIDDEN ?= 6
LR          ?= 0.01
REL_TOL     ?= 0.01
PLATEAU     ?= 0.01

.PHONY: run benchmark single stage2 stage3 stage3b stage3e tinystories tinystories-large tinystories-250b tinystories-2layer paper test clean

## Launch interactive evaluation REPL for the latest trained model checkpoint.
run:
	go run ./cmd/stage4 -interactive

## Run the Stage 2 deep multi-class classification benchmark.
stage2:
	go run ./cmd/stage2 -seeds $(SEEDS) -seed 2000

## Run the Stage 3 character-level language model BPC benchmark.
stage3:
	go run ./cmd/stage3 -seeds 5 -seed 3000

## Run the Stage 3B recurrent PolyGRU BPC benchmark.
stage3b:
	go run ./cmd/stage3b -seeds 5 -seed 4000

## Train and evaluate PolyGRU on TinyStories (1M chars, progressive growth 32->48->64 vs fixed 64 at matched FLOPs).
tinystories:
	go run ./cmd/stage3b -corpus data/tinystories_1m.txt -emb 8 -hidden 64 -init-hidden 32 -chunk 32 -budget 8000000000 -seeds 3 -seed 5000

## Scaled TinyStories run (H=48->72->96, 60B FLOPs/model) + Stage 4 auditable evaluation.
tinystories-large:
	go run ./cmd/stage3b -corpus data/tinystories_1m.txt -emb 12 -hidden 96 -init-hidden 48 -chunk 48 -budget 60000000000 -seeds 1 -seed 5000
	go run ./cmd/stage4 -ckpt runs/checkpoint_tinystories_1m_evolving_adaptive_seed5000.json -corpus data/tinystories_1m.txt

## Heavy TinyStories run (4M chars, H=64->96->128, 250B FLOPs/model) + Stage 4 auditable evaluation.
tinystories-250b:
	go run ./cmd/stage3b -corpus data/tinystories_4m.txt -emb 16 -hidden 128 -init-hidden 64 -chunk 64 -budget 250000000000 -seeds 1 -seed 5000
	go run ./cmd/stage4 -ckpt runs/checkpoint_tinystories_4m_evolving_adaptive_seed5000.json -corpus data/tinystories_4m.txt

## 2-layer hoisted-basis 4-way showdown (bottom-up adaptive, quad MGU, scalar MGU, true 2-gate GRU).
tinystories-2layer:
	go run ./cmd/stacked -corpus data/blended_4m.txt -emb 16 -hidden 64 -chunk 64 -budget 1200000000000 -promo-frac 0.15 -seed 5000
	go run ./cmd/stage4 -ckpt runs/checkpoint_2layer_blended_4m_bottom_up_adaptive_mgu_seed5000.json -corpus data/blended_4m.txt

## Stage 3E: 4-way True-GRU showdown (dense H=64, dense H=96, static sparse H=96, dynamic RigL H=96).
stage3e:
	go run ./cmd/stage3e -corpus data/blended_4m.txt -emb 16 -hidden 64 -wide-hidden 96 -density 0.42 -chunk 64 -budget 1200000000000 -seed 5000
	go run ./cmd/stage4 -ckpt runs/checkpoint_stage3e_blended_4m_rigl_sparse_true_gru_h96_seed5000.json -corpus data/blended_4m.txt

benchmark:
	go run ./cmd/experiment -benchmark \
		-task $(TASK) \
		-seeds $(SEEDS) \
		-seed $(SEED) \
		-steps $(STEPS) \
		-generations $(GENERATIONS) \
		-warmup $(WARMUP) \
		-hidden $(HIDDEN) \
		-init-hidden $(INIT_HIDDEN) \
		-lr $(LR) \
		-rel-tol $(REL_TOL) \
		-plateau $(PLATEAU)

## Run a single-seed experiment (writes runs/history.jsonl and runs/final.json).
single:
	go run ./cmd/experiment \
		-task $(TASK) \
		-seed $(SEED) \
		-steps $(STEPS) \
		-generations $(GENERATIONS) \
		-warmup $(WARMUP) \
		-hidden $(HIDDEN) \
		-init-hidden $(INIT_HIDDEN) \
		-lr $(LR) \
		-rel-tol $(REL_TOL) \
		-plateau $(PLATEAU)

## Run unit tests and finite-difference gradient checks.
test:
	go test -v ./...

## Build the LaTeX research paper (paper/main.pdf) with live plots from runs/*.json.
paper:
	python3 paper/gen_plots.py
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

## Remove generated run artifacts.
clean:
	rm -rf runs
