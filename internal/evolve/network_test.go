package evolve

import "testing"

func TestForwardRejectsWrongInputDimension(t *testing.T) {
	n := NewNetwork(1, 2, 1)
	if _, err := n.Forward([]float64{1, 2}, -1); err == nil {
		t.Fatal("expected dimension error")
	}
}

func TestPruningNeverUsesTestData(t *testing.T) {
	train, validation, _ := Dataset(100, 1)
	n := NewNetwork(1, 4, 2)
	n.Train(train, 10, 0.01)
	before := n.ActiveEdges()
	_ = n.Evolve(validation, n.Loss(validation, -1), 0.01)
	if n.ActiveEdges() > before {
		t.Fatal("pruning pass unexpectedly grew network")
	}
}
