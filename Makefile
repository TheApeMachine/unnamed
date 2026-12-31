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

.PHONY: run benchmark single stage2 stage3 stage3b tinystories test clean

## Run the 10-seed 2x2 matched-compute evaluation benchmark.
run: benchmark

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

## Remove generated run artifacts.
clean:
	rm -rf runs
