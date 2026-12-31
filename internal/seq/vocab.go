package seq

import "sort"

// Vocab maps characters (runes) deterministically to dense token IDs [0..Size-1].
type Vocab struct {
	Chars   []rune
	Char2ID map[rune]int
	UnkID   int
}

func NewVocab(text string) *Vocab {
	seen := make(map[rune]bool)
	for _, r := range text {
		seen[r] = true
	}
	chars := make([]rune, 0, len(seen)+1)
	chars = append(chars, 0) // index 0 = <UNK> / pad
	for r := range seen {
		if r != 0 {
			chars = append(chars, r)
		}
	}
	sort.Slice(chars[1:], func(i, j int) bool { return chars[i+1] < chars[j+1] })
	c2i := make(map[rune]int, len(chars))
	for i, r := range chars {
		c2i[r] = i
	}
	return &Vocab{Chars: chars, Char2ID: c2i, UnkID: 0}
}

func (v *Vocab) Size() int { return len(v.Chars) }

func (v *Vocab) Encode(text string) []int {
	runes := []rune(text)
	ids := make([]int, len(runes))
	for i, r := range runes {
		if id, ok := v.Char2ID[r]; ok {
			ids[i] = id
		} else {
			ids[i] = v.UnkID
		}
	}
	return ids
}

func (v *Vocab) Decode(ids []int) string {
	out := make([]rune, 0, len(ids))
	for _, id := range ids {
		if id > 0 && id < len(v.Chars) {
			out = append(out, v.Chars[id])
		}
	}
	return string(out)
}
