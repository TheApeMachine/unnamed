package seq

import "strings"

// DefaultCorpus returns a deterministic, 100% non-repeating English prose
// corpus (~11 KB of unique sentences) so chronological train/val/test splits
// have strictly zero sentence overlap. Use -corpus <path> for larger corpora.
func DefaultCorpus() string {
	passages := []string{
		"a learning system begins with simple connections and refines its structure through measured evidence rather than fixed assumptions. ",
		"when an edge carries no useful signal on held out validation data, removing that edge frees compute for the pathways that truly matter. ",
		"in orthogonal polynomial bases, each higher order term remains independent of lower order terms and independent of the node bias. ",
		"because the second legendre polynomial integrates to zero across the symmetric interval, it cannot disguise a constant offset as curvature. ",
		"when validation loss reaches a plateau without overfitting, restoring capacity in a function preserving manner allows gradient descent to explore new directions without disturbing prior knowledge. ",
		"a fixed architecture must guess its capacity before seeing the data, often wasting parameters on irrelevant inputs or starving complex interactions. ",
		"by contrast, a sparse evolving substrate adapts both its connectivity graph and the polynomial resolution of each individual edge. ",
		"simple linear relationships naturally demote to degree one scalar connections, while nonlinear interactions retain quadratic or cubic curvature. ",
		"measuring every arithmetic operation across training, recovery, and structural evaluation prevents self deception and enforces fair comparisons. ",
		"language emerges from sequential regularities where recent characters strongly constrain the next symbol and longer patterns shape word boundaries and meaning. ",
		"predicting the next character in a stream of text requires balancing short range spelling habits with broader syntactic structure and vocabulary. ",
		"small character models learn vowels, consonants, common prefixes, suffixes, and spaces long before they master distant semantic dependencies. ",
		"as context length grows, not every historical position contributes equally to predicting the immediate next character in every situation. ",
		"selective pruning across context positions reveals which temporal offsets carry active information and which channels can be safely silenced. ",
		"deterministic random seeds and auditable json artifacts allow any observer to reproduce every weight update, every pruned edge, and every generated token. ",
		"science advances when predictions are stated before the experiment runs and when negative or mixed results are recorded as honestly as victories. ",
		"a model should not claim a name by borrowing prose from an external generator; it must earn coherence from its own learned weights and transparent sampling trace. ",
		"iterative refinement turns rough prototypes into reliable instruments: first verify the gradients, then harden the baselines, then scale the substrate to sequences. ",
		"every forward pass transforms embedded symbols through bounded activations into logits, and every backward pass attributes error directly to active parameters. ",
		"sparsity is only meaningful when inactive connections consume zero arithmetic operations and when the saved compute translates into faster convergence or better generalization. ",
		"biological brains do not allocate identical synaptic machinery to every pair of neurons; they prune silent links and strengthen pathways that repeatedly explain sensory surprise. ",
		"in numerical analysis, legendre polynomials form a clean basis on the unit interval because their inner products vanish whenever their degrees differ. ",
		"third order terms capture asymmetric s shaped transitions that neither a flat line nor a symmetric parabola can represent on a single edge. ",
		"when a hidden unit loses all incoming connections, its output collapses into a static constant that can be folded directly into the downstream bias without altering a single prediction. ",
		"first order gradient saliency can mislead pruning near a local minimum where slopes approach zero even on critical connections carrying large signal energy. ",
		"second order gauss newton curvature avoids that trap by estimating the squared perturbation each removed edge induces on the network output across validation samples. ",
		"a recurrent state compresses arbitrarily long prefixes into a compact vector, allowing a small network to remember word beginnings and phrase structure across dozens of characters. ",
		"gated updates let each hidden coordinate decide smoothly whether to preserve its prior memory or blend in a fresh nonlinear candidate from the current symbol. ",
		"keeping both token embeddings and recurrent states strictly inside the open unit interval ensures that polynomial edge activations remain well conditioned during backpropagation through time. ",
		"mini batch averaging reduces gradient noise across independent sequence chunks and stabilizes adaptive moment estimates without inflating total memory footprint. ",
		"cosine learning rate schedules start aggressively enough to break symmetry early and then cool smoothly so weights settle into sharp valleys without late stage spikes. ",
		"evaluating fixed controls with validation early stopping closes a common experimental loophole where baselines silently overfit while adaptive methods monitor validation loss. ",
		"matched initial width controls separate the genuine benefit of edge level sparsity from the accidental advantage of starting with fewer parameters. ",
		"cross entropy measures how many nats of surprise remain when predicting the next symbol, and dividing by the natural logarithm of two converts that loss directly into bits per character. ",
		"a character predictor that knows only letter frequencies hovers near four bits per character, whereas mastering common syllables, spaces, and words pushes error steadily downward. ",
		"reallocation replaces one way capacity shrinkage with dynamic rewiring: low impact edges yield their parameter budget to high gradient pathways that need extra curvature. ",
		"unseen random seeds guard against researcher degrees of freedom, ensuring that any reported improvement reflects the algorithm rather than lucky tuning on a handful of trials. ",
		"every claim in an empirical repository should be backed by a single command that regenerates the exact metrics from source with zero hidden state or external service calls. ",
		"clean interfaces between layers, optimizers, and evolutionary policies let researchers swap a feed forward block for a recurrent cell without rewriting the underlying math. ",
		"when an architecture finally reaches coherent language generation on held out text, its own probability distribution can speak for itself in a completely verifiable log. ",
		// Validation & held-out test prose (100% distinct sentences, shared domain vocabulary).
		"transparent benchmarks separate genuine algorithmic progress from accidental artifacts of step count, learning rate schedules, or unequal validation access. ",
		"when redundant weights are pruned honestly, each remaining active edge carries measurable explanatory power verified directly on unseen validation sequences. ",
		"polynomial connections offer a middle ground between rigid scalar synapses and heavy multi layer blocks, placing modest nonlinearity right along the graph edges. ",
		"careful finite difference checks catch subtle indexing mistakes in recurrent backpropagation long before they can corrupt multi seed benchmark conclusions. ",
		"if a sparse adaptive network matches or surpasses dense baselines at equal compute, its smaller parameter footprint becomes a concrete practical advantage. ",
		"as training budgets scale to larger corpora, weight sharing across time lets recurrent cells amortize their polynomial edges over long streams of English text. ",
		"recording per token entropy alongside sampled characters shows whether a model is genuinely confident in its spelling or merely guessing among uniform alternatives. ",
		"disciplined engineering keeps experiments small enough to audit line by line while still testing falsifiable hypotheses against strong, fair baselines. ",
		"every step along the ladder from tabular regression to multi class classification to sequence modeling reveals where adaptive structure helps most and where dense capacity still leads. ",
		"until a sequence model built on this substrate earns its own coherent voice on held out text, the project remains unnamed by design. ",
	}
	var b strings.Builder
	for _, p := range passages {
		b.WriteString(p)
	}
	return b.String()
}
