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

.PHONY: run benchmark single test clean

## Run the 10-seed 2x2 matched-compute evaluation benchmark.
run: benchmark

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
