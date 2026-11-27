package mbpe

import (
	"reflect"
	"testing"
)

type baseScrambler struct {
	segments []string
}

func (s *baseScrambler) Segment(text string) ([]string, bool) {
	return s.segments, true
}

func TestScrambler_Segment(t *testing.T) {
	s := NewScrambler(&baseScrambler{segments: []string{"foo", "bar"}}, 10)

	segmentation, _ := s.Segment("foobar")

	expected := []string{"fooba", "r"}

	if !reflect.DeepEqual(segmentation, expected) {
		t.Errorf("expected %v but got %v", expected, segmentation)
	}
}

func TestScrambler_PreserveMergedWhitespace(t *testing.T) {
	cases := []struct {
		name     string
		preserve bool
		base     []string
		want     []string
	}{
		{"false_split", false, []string{"Ġ", "foo"}, []string{"Ġ", "foo"}},
		{"false_merged", false, []string{"Ġf", "oo"}, []string{"Ġ", "foo"}},
		{"true_split", true, []string{"Ġ", "foo"}, []string{"Ġ", "foo"}},
		{"true_merged", true, []string{"Ġf", "oo"}, []string{"Ġf", "oo"}},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := NewScrambler(&baseScrambler{segments: c.base}, 10) // seed 10 would split after Ġ

			s.PreserveMergedWhitespace = c.preserve

			got, _ := s.Segment("Ġfoo")

			if !reflect.DeepEqual(got, c.want) {
				t.Errorf("expected %v but got %v", c.want, got)
			}
		})
	}
}
