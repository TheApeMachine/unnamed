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

## Train and evaluate PolyGRU on TinyStories (1M chars, matched FLOPs).
tinystories:
	go run ./cmd/stage3b -corpus data/tinystories_1m.txt -emb 8 -hidden 48 -chunk 32 -budget 4000000000 -seeds 3 -seed 5000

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
