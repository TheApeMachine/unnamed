package seq

import (
	"fmt"
	"math"
	"sort"

	"unnamed/internal/substrate"
)

type SeqSample struct {
	Context []int
	Target  int
}

// BuildWindows creates non-leaking sliding context->target pairs from token IDs.
func BuildWindows(ids []int, contextLen int) []SeqSample {
	if len(ids) <= contextLen {
		return nil
	}
	out := make([]SeqSample, 0, len(ids)-contextLen)
	for i := contextLen; i < len(ids); i++ {
		ctx := make([]int, contextLen)
		copy(ctx, ids[i-contextLen:i])
		out = append(out, SeqSample{Context: ctx, Target: ids[i]})
	}
	return out
}

// CharLM is an autoregressive character-level language model combining
// tanh-bounded learnable character embeddings with an evolving orthogonal-
// Legendre PolyLayer stack.
type CharLM struct {
	VocabSize  int                    `json:"vocab_size"`
	ContextLen int                    `json:"context_len"`
	EmbedDim   int                    `json:"embed_dim"`
	EdgeKind   substrate.EdgeKind     `json:"edge_kind"`
	Embed      []float64              `json:"embed"` // [VocabSize * EmbedDim]
	Net        *substrate.MLP         `json:"net"`
	Compute    substrate.ComputeStats `json:"compute"`

	// Scratch buffers & Adam state for embeddings.
	xBuf    []float64 // [ContextLen * EmbedDim]
	gEmbed  []float64
	mEmbed  []float64
	vEmbed  []float64
	tEmbed  []int
	touched []bool
	probs   []float64
	rng     *substrate.RNG
}

func NewCharLM(vocabSize, contextLen, embedDim int, hiddenWidths []int, kind substrate.EdgeKind, seed int64) (*CharLM, error) {
	if vocabSize < 2 || contextLen < 1 || embedDim < 1 {
		return nil, fmt.Errorf("invalid CharLM dimensions: vocab=%d ctx=%d emb=%d", vocabSize, contextLen, embedDim)
	}
	widths := make([]int, 0, len(hiddenWidths)+2)
	widths = append(widths, contextLen*embedDim)
	widths = append(widths, hiddenWidths...)
	widths = append(widths, vocabSize)

	net, err := substrate.NewMLP(widths, kind, substrate.LossCrossEntropy, seed+1)
	if err != nil {
		return nil, err
	}

	r := substrate.NewRNG(seed)
	embN := vocabSize * embedDim
	embed := make([]float64, embN)
	scale := 0.5 / math.Sqrt(float64(embedDim))
	for i := range embed {
		embed[i] = (r.Float64()*2 - 1) * scale
	}

	return &CharLM{
		VocabSize:  vocabSize,
		ContextLen: contextLen,
		EmbedDim:   embedDim,
		EdgeKind:   kind,
		Embed:      embed,
		Net:        net,
		xBuf:       make([]float64, contextLen*embedDim),
		gEmbed:     make([]float64, embN),
		mEmbed:     make([]float64, embN),
		vEmbed:     make([]float64, embN),
		tEmbed:     make([]int, embN),
		touched:    make([]bool, vocabSize),
		probs:      make([]float64, vocabSize),
		rng:        r,
	}, nil
}

// encodeContext fills m.xBuf with tanh(Embed[tok]) for each position in ctx.
func (m *CharLM) encodeContext(ctx []int) int64 {
	var ops int64
	for p := 0; p < m.ContextLen; p++ {
		tok := ctx[p]
		if tok < 0 || tok >= m.VocabSize {
			tok = 0
		}
		ebase := tok * m.EmbedDim
		xbase := p * m.EmbedDim
		for d := 0; d < m.EmbedDim; d++ {
			m.xBuf[xbase+d] = math.Tanh(m.Embed[ebase+d])
			ops += 10
		}
	}
	return ops
}

func (m *CharLM) Forward(ctx []int) ([]float64, int64, error) {
	if len(ctx) != m.ContextLen {
		return nil, 0, fmt.Errorf("context length: got %d, want %d", len(ctx), m.ContextLen)
	}
	ops := m.encodeContext(ctx)
	logits, nops, err := m.Net.Forward(m.xBuf)
	return logits, ops + nops, err
}

func softmaxProbs(logits, dst []float64) int64 {
	maxL := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > maxL {
			maxL = logits[i]
		}
	}
	sum := 0.0
	for i, v := range logits {
		e := math.Exp(v - maxL)
		dst[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := range dst {
		dst[i] *= inv
	}
	return int64(len(logits) * 6)
}

// Evaluate returns mean cross-entropy (nats), bits-per-character (BPC), accuracy, and ops.
func (m *CharLM) Evaluate(data []SeqSample) (ce, bpc, acc float64, ops int64) {
	if len(data) == 0 {
		return math.Inf(1), math.Inf(1), 0, 0
	}
	correct := 0
	for _, s := range data {
		logits, fops, err := m.Forward(s.Context)
		ops += fops
		if err != nil {
			return math.Inf(1), math.Inf(1), 0, ops
		}
		ops += softmaxProbs(logits, m.probs)
		p := m.probs[s.Target]
		if p < 1e-15 {
			p = 1e-15
		}
		ce += -math.Log(p)
		bestK := 0
		for k := 1; k < len(logits); k++ {
			if logits[k] > logits[bestK] {
				bestK = k
			}
		}
		if bestK == s.Target {
			correct++
		}
	}
	n := float64(len(data))
	ce /= n
	bpc = ce / math.Ln2
	acc = float64(correct) / n
	return ce, bpc, acc, ops
}

// ComputeBatchGradients runs forward+backward through MLP and into Embed table.
func (m *CharLM) ComputeBatchGradients(batch []SeqSample) (float64, int64, error) {
	if len(batch) == 0 {
		return 0, 0, fmt.Errorf("empty batch")
	}
	for _, l := range m.Net.Layers {
		l.ZeroGrads()
	}
	clear(m.gEmbed)
	clear(m.touched)

	invN := 1.0 / float64(len(batch))
	totalLoss := 0.0
	var ops int64

	for _, s := range batch {
		logits, fops, err := m.Forward(s.Context)
		ops += fops
		if err != nil {
			return 0, ops, err
		}
		loss, dIn, bops := m.Net.BackwardCrossEntropy(logits, s.Target, invN)
		totalLoss += loss * invN
		ops += bops

		// Backprop through tanh-bounded embeddings.
		for p := 0; p < m.ContextLen; p++ {
			tok := s.Context[p]
			if tok < 0 || tok >= m.VocabSize {
				tok = 0
			}
			m.touched[tok] = true
			ebase := tok * m.EmbedDim
			xbase := p * m.EmbedDim
			for d := 0; d < m.EmbedDim; d++ {
				y := m.xBuf[xbase+d]
				m.gEmbed[ebase+d] += dIn[xbase+d] * (1.0 - y*y)
				ops += 4
			}
		}
	}
	return totalLoss, ops, nil
}

func (m *CharLM) applyEmbedAdam(lr float64) int64 {
	const (
		beta1 = 0.9
		beta2 = 0.999
		eps   = 1e-8
	)
	var ops int64
	for tok := 0; tok < m.VocabSize; tok++ {
		if !m.touched[tok] {
			continue
		}
		base := tok * m.EmbedDim
		for d := 0; d < m.EmbedDim; d++ {
			idx := base + d
			m.tEmbed[idx]++
			g := m.gEmbed[idx]
			m.mEmbed[idx] = beta1*m.mEmbed[idx] + (1-beta1)*g
			m.vEmbed[idx] = beta2*m.vEmbed[idx] + (1-beta2)*g*g
			mh := m.mEmbed[idx] / (1 - math.Pow(beta1, float64(m.tEmbed[idx])))
			vh := m.vEmbed[idx] / (1 - math.Pow(beta2, float64(m.tEmbed[idx])))
			m.Embed[idx] -= lr * mh / (math.Sqrt(vh) + eps)
			ops += 10
		}
	}
	return ops
}

func (m *CharLM) stepBatch(batch []SeqSample, lr float64) (int64, error) {
	_, ops, err := m.ComputeBatchGradients(batch)
	if err != nil {
		return ops, err
	}
	for _, l := range m.Net.Layers {
		ops += l.ApplyAdam(lr)
	}
	ops += m.applyEmbedAdam(lr)
	if !m.IsFinite() {
		return ops, fmt.Errorf("non-finite parameters detected in CharLM")
	}
	return ops, nil
}

func (m *CharLM) TrainSteps(data []SeqSample, steps int, cfg substrate.TrainConfig) error {
	if len(data) == 0 {
		return fmt.Errorf("empty training set")
	}
	bs := cfg.BatchSize
	if bs <= 0 || bs > len(data) {
		bs = len(data)
	}
	perm := make([]int, len(data))
	for i := range perm {
		perm[i] = i
	}
	batch := make([]SeqSample, bs)
	cursor := len(data)

	for s := 0; s < steps; s++ {
		if cursor+bs > len(data) {
			for i := len(perm) - 1; i > 0; i-- {
				j := m.rng.Intn(i + 1)
				perm[i], perm[j] = perm[j], perm[i]
			}
			cursor = 0
		}
		for k := 0; k < bs; k++ {
			batch[k] = data[perm[cursor+k]]
		}
		cursor += bs

		ops, err := m.stepBatch(batch, cfg.LearningRate)
		if cfg.Recovery {
			m.Compute.RecoveryOps += ops
		} else {
			m.Compute.TrainOps += ops
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func (m *CharLM) TrainBudgetEarlyStop(train, val []SeqSample, maxTotalOps int64, valInterval int, cfg substrate.TrainConfig) (int, error) {
	if len(train) == 0 {
		return 0, fmt.Errorf("empty training set")
	}
	if valInterval <= 0 {
		valInterval = 40
	}
	bs := cfg.BatchSize
	if bs <= 0 || bs > len(train) {
		bs = len(train)
	}
	baseLR := cfg.LearningRate
	minLR := baseLR * 0.25

	bestVal, _, _, vops := m.Evaluate(val)
	m.Compute.EvolveOps += vops
	bestSnap := m.Snapshot()

	perm := make([]int, len(train))
	for i := range perm {
		perm[i] = i
	}
	batch := make([]SeqSample, bs)
	cursor := len(train)

	steps := 0
	for m.Compute.TotalOps() < maxTotalOps {
		if cursor+bs > len(train) {
			for i := len(perm) - 1; i > 0; i-- {
				j := m.rng.Intn(i + 1)
				perm[i], perm[j] = perm[j], perm[i]
			}
			cursor = 0
		}
		for k := 0; k < bs; k++ {
			batch[k] = train[perm[cursor+k]]
		}
		cursor += bs

		progress := float64(m.Compute.TotalOps()) / float64(maxTotalOps)
		if progress > 1 {
			progress = 1
		}
		lr := minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))

		ops, err := m.stepBatch(batch, lr)
		if cfg.Recovery {
			m.Compute.RecoveryOps += ops
		} else {
			m.Compute.TrainOps += ops
		}
		if err != nil {
			return steps, err
		}
		steps++

		if len(val) > 0 && steps%valInterval == 0 && m.Compute.TotalOps() < maxTotalOps {
			v, _, _, eops := m.Evaluate(val)
			m.Compute.EvolveOps += eops
			if substrate.IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = m.Snapshot()
			}
		}
	}

	if len(val) > 0 {
		v, _, _, eops := m.Evaluate(val)
		m.Compute.EvolveOps += eops
		if substrate.IsFinite(v) && v < bestVal {
			bestSnap = m.Snapshot()
		}
		m.Restore(bestSnap)
	}
	return steps, nil
}

// TrainBudgetEvolve trains a CharLM to an exact FLOP budget maxTotalOps with
// cosine LR decay, periodic validation checkpointing, and structural evolution
// triggered at specified budget fractions (e.g. [0.30, 0.50, 0.70, 0.85]).
// Saved FLOPs from pruning/demotion are automatically reinvested into extra
// gradient steps within the same compute budget.
func (m *CharLM) TrainBudgetEvolve(
	train, val []SeqSample,
	maxTotalOps int64,
	valInterval int,
	evolveFracs []float64,
	tcfg substrate.TrainConfig,
	ecfg substrate.EvolveConfig,
) (int, []substrate.Event, error) {
	if len(train) == 0 {
		return 0, nil, fmt.Errorf("empty training set")
	}
	if valInterval <= 0 {
		valInterval = 50
	}
	bs := tcfg.BatchSize
	if bs <= 0 || bs > len(train) {
		bs = len(train)
	}
	baseLR := tcfg.LearningRate
	minLR := baseLR * 0.25

	bestVal, _, _, vops := m.Evaluate(val)
	m.Compute.EvolveOps += vops
	bestSnap := m.Snapshot()
	prevTrain := math.Inf(1)
	prevVal := bestVal

	trainProbe := train
	if len(trainProbe) > len(val) && len(val) > 0 {
		trainProbe = train[:len(val)]
	}

	perm := make([]int, len(train))
	for i := range perm {
		perm[i] = i
	}
	batch := make([]SeqSample, bs)
	cursor := len(train)
	nextEv := 0
	allEvents := make([]substrate.Event, 0)

	steps := 0
	for m.Compute.TotalOps() < maxTotalOps {
		if cursor+bs > len(train) {
			for i := len(perm) - 1; i > 0; i-- {
				j := m.rng.Intn(i + 1)
				perm[i], perm[j] = perm[j], perm[i]
			}
			cursor = 0
		}
		for k := 0; k < bs; k++ {
			batch[k] = train[perm[cursor+k]]
		}
		cursor += bs

		progress := float64(m.Compute.TotalOps()) / float64(maxTotalOps)
		if progress > 1 {
			progress = 1
		}
		lr := minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))

		ops, err := m.stepBatch(batch, lr)
		m.Compute.TrainOps += ops
		if err != nil {
			return steps, allEvents, err
		}
		steps++

		if len(val) > 0 && steps%valInterval == 0 && m.Compute.TotalOps() < maxTotalOps {
			v, _, _, eops := m.Evaluate(val)
			m.Compute.EvolveOps += eops
			if substrate.IsFinite(v) && v < bestVal {
				bestVal = v
				bestSnap = m.Snapshot()
			}
		}

		// Trigger structural evolution when crossing the next FLOP-budget checkpoint.
		if nextEv < len(evolveFracs) && float64(m.Compute.TotalOps()) >= evolveFracs[nextEv]*float64(maxTotalOps) {
			trCE, _, _, trops := m.Evaluate(trainProbe)
			vaCE, _, _, vaops := m.Evaluate(val)
			m.Compute.EvolveOps += trops + vaops

			passCfg := ecfg
			passCfg.TrainLoss = trCE
			passCfg.PrevTrainLoss = prevTrain
			passCfg.PrevValLoss = prevVal
			passCfg.AllowRegrow = nextEv < len(evolveFracs)-1

			evs := m.Evolve(val, bestVal, passCfg)
			allEvents = append(allEvents, evs...)

			prevTrain = trCE
			prevVal = vaCE
			if substrate.IsFinite(vaCE) && vaCE < bestVal {
				bestVal = vaCE
				bestSnap = m.Snapshot()
			}
			nextEv++
		}
	}

	if len(val) > 0 {
		v, _, _, eops := m.Evaluate(val)
		m.Compute.EvolveOps += eops
		if substrate.IsFinite(v) && v < bestVal {
			bestSnap = m.Snapshot()
		}
		m.Restore(bestSnap)
	}
	return steps, allEvents, nil
}

// Evolve runs one O(1) Gauss-Newton structural evolution pass on the PolyLayer
// stack using embedded validation samples (charging all ops to m.Compute.EvolveOps).
func (m *CharLM) Evolve(val []SeqSample, bestValSoFar float64, cfg substrate.EvolveConfig) []substrate.Event {
	// Materialize embedded validation samples once for the Net.Evolve call.
	samples := make([]substrate.Sample, len(val))
	for i, s := range val {
		m.Compute.EvolveOps += m.encodeContext(s.Context)
		x := make([]float64, len(m.xBuf))
		copy(x, m.xBuf)
		samples[i] = substrate.Sample{X: x, Label: s.Target}
	}
	beforeOps := m.Net.Compute.EvolveOps
	events := m.Net.Evolve(samples, bestValSoFar, cfg)
	m.Compute.EvolveOps += (m.Net.Compute.EvolveOps - beforeOps)
	return events
}

// ActiveEdgesPerContextPos returns active Layer-0 edges grouped by context
// position [0..ContextLen-1] (0 = oldest char, ContextLen-1 = most recent char).
func (m *CharLM) ActiveEdgesPerContextPos() []int {
	perIn := m.Net.ActiveEdgesPerInput()
	out := make([]int, m.ContextLen)
	for p := 0; p < m.ContextLen; p++ {
		sum := 0
		for d := 0; d < m.EmbedDim; d++ {
			sum += perIn[p*m.EmbedDim+d]
		}
		out[p] = sum
	}
	return out
}

func (m *CharLM) Parameters() int {
	return len(m.Embed) + m.Net.Parameters()
}

func (m *CharLM) IsFinite() bool {
	for _, v := range m.Embed {
		if !substrate.IsFinite(v) {
			return false
		}
	}
	return m.Net.IsFinite()
}

type CharLMSnapshot struct {
	Embed []float64
	Net   substrate.MLPSnapshot
}

func (m *CharLM) Snapshot() CharLMSnapshot {
	emb := make([]float64, len(m.Embed))
	copy(emb, m.Embed)
	return CharLMSnapshot{Embed: emb, Net: m.Net.Snapshot()}
}

func (m *CharLM) Restore(s CharLMSnapshot) {
	copy(m.Embed, s.Embed)
	m.Net.Restore(s.Net)
}

type TokenTrace struct {
	Char    string  `json:"char"`
	Prob    float64 `json:"prob"`
	Entropy float64 `json:"entropy"`
}

// Generate samples maxTokens characters autoregressively from prompt using
// temperature + top-k sampling, returning the generated string and auditable
// per-token probability/entropy traces.
func (m *CharLM) Generate(vocab *Vocab, prompt string, maxTokens int, temp float64, topK int, seed int64) (string, []TokenTrace) {
	if temp <= 0 {
		temp = 1.0
	}
	if topK <= 0 || topK > vocab.Size() {
		topK = vocab.Size()
	}
	r := substrate.NewRNG(seed)
	ids := vocab.Encode(prompt)
	ctx := make([]int, m.ContextLen)
	if len(ids) >= m.ContextLen {
		copy(ctx, ids[len(ids)-m.ContextLen:])
	} else {
		copy(ctx[m.ContextLen-len(ids):], ids)
	}

	type kv struct {
		id int
		p  float64
	}
	scaled := make([]float64, vocab.Size())
	probs := make([]float64, vocab.Size())
	genIDs := make([]int, 0, maxTokens)
	traces := make([]TokenTrace, 0, maxTokens)

	for step := 0; step < maxTokens; step++ {
		logits, _, err := m.Forward(ctx)
		if err != nil {
			break
		}
		for k, v := range logits {
			scaled[k] = v / temp
		}
		softmaxProbs(scaled, probs)

		ent := 0.0
		for _, p := range probs {
			if p > 1e-12 {
				ent -= p * math.Log2(p)
			}
		}

		cands := make([]kv, vocab.Size())
		for k, p := range probs {
			cands[k] = kv{id: k, p: p}
		}
		sort.Slice(cands, func(i, j int) bool { return cands[i].p > cands[j].p })
		if topK < len(cands) {
			cands = cands[:topK]
		}
		sumP := 0.0
		for _, c := range cands {
			sumP += c.p
		}
		u := r.Float64() * sumP
		chosen := cands[0].id
		acc := 0.0
		for _, c := range cands {
			acc += c.p
			if u <= acc {
				chosen = c.id
				break
			}
		}

		genIDs = append(genIDs, chosen)
		traces = append(traces, TokenTrace{
			Char:    vocab.Decode([]int{chosen}),
			Prob:    probs[chosen],
			Entropy: ent,
		})
		copy(ctx, ctx[1:])
		ctx[m.ContextLen-1] = chosen
	}

	return vocab.Decode(genIDs), traces
}
