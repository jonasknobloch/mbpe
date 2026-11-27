package mbpe

import (
	"hash/fnv"
	"math/rand/v2"
)

type Scrambler struct {
	segmenter Segmenter
	seed      uint64

	PreserveMergedWhitespace bool
}

func NewScrambler(segmenter Segmenter, seed uint64) *Scrambler {
	return &Scrambler{
		segmenter: segmenter,
		seed:      seed,
	}
}

func (s *Scrambler) Segment(text string) ([]string, bool) {
	template, ok := s.segmenter.Segment(text)

	n := len(template) - 1 // number of internal bounds

	if !ok || n == 0 {
		return template, ok
	}

	segmentation := make([]string, 0, n+1)

	runes := []rune(text)

	h := fnv.New64a()

	_, _ = h.Write([]byte(text))

	rng := rand.New(rand.NewPCG(s.seed, h.Sum64()))

	start := 1

	if s.PreserveMergedWhitespace && runes[0] == 'Ġ' && template[0] != "Ġ" {
		start = 2
	}

	j := len(runes) - start // number of possible bounds

	prev := 0

	for i := range j {
		m := len(segmentation)

		if m == n {
			break
		}

		if rng.IntN(j-i) < n-m {
			b := start + i
			segmentation = append(segmentation, string(runes[prev:b]))
			prev = b
		}
	}

	segmentation = append(segmentation, string(runes[prev:]))

	return segmentation, ok
}
