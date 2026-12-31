package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"unnamed/internal/evolve"
)

type Record struct {
	Generation     int            `json:"generation"`
	TrainLoss      float64        `json:"train_loss"`
	ValidationLoss float64        `json:"validation_loss"`
	ActiveEdges    int            `json:"active_edges"`
	Parameters     int            `json:"active_parameters"`
	Events         []evolve.Event `json:"events"`
}

func main() {
	steps := flag.Int("steps", 3000, "training steps per generation")
	seed := flag.Int64("seed", 7, "deterministic random seed")
	generations := flag.Int("generations", 8, "number of train/evolve generations")
	flag.Parse()

	train, validation, test := evolve.Dataset(1000, *seed+100)
	net := evolve.NewNetwork(1, 12, *seed)
	if err := os.MkdirAll("runs", 0o755); err != nil {
		panic(err)
	}
	history, err := os.Create(filepath.Join("runs", "history.jsonl"))
	if err != nil {
		panic(err)
	}
	defer history.Close()
	enc := json.NewEncoder(history)

	for generation := 0; generation < *generations; generation++ {
		net.Train(train, *steps, 0.002)
		tr := net.Loss(train, -1)
		va := net.Loss(validation, -1)
		events := net.Evolve(validation, va, 0.002)
		// Recovery training after any structural change.
		if len(events) > 0 {
			net.Train(train, *steps/5, 0.001)
		}
		record := Record{generation, tr, va, net.ActiveEdges(), net.Parameters(), events}
		if err := enc.Encode(record); err != nil {
			panic(err)
		}
		fmt.Printf("generation=%d train=%.6f validation=%.6f active_edges=%d parameters=%d events=%d\n",
			generation, tr, va, net.ActiveEdges(), net.Parameters(), len(events))
	}

	result := map[string]any{
		"seed":              *seed,
		"generations":       *generations,
		"active_edges":      net.ActiveEdges(),
		"active_parameters": net.Parameters(),
		"train_loss":        net.Loss(train, -1),
		"validation_loss":   net.Loss(validation, -1),
		"test_loss":         net.Loss(test, -1),
		"edges":             net.Edges,
	}
	out, err := os.Create(filepath.Join("runs", "final.json"))
	if err != nil {
		panic(err)
	}
	defer out.Close()
	if err := json.NewEncoder(out).Encode(result); err != nil {
		panic(err)
	}
}
