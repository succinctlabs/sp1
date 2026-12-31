//go:build cuda

package gpu

import (
	"fmt"
	"slices"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bn254"
)

func TestPatterns(t *testing.T) {
	boolRow := []uint32{12, 2, 1, 1, 1, 0, 3, 1, 1, 1, 0, 0}
	square := []uint32{14, 2, 2, 1, 2, 1, 3, 2, 2, 1, 3, 2, 1, 3}
	change := func(src []uint32, i int, v uint32) []uint32 { r := slices.Clone(src); r[i] = v; return r }
	cases := []struct {
		name                string
		row                 []uint32
		inputs              int
		pattern             r1cPattern
		data                []int64
		failPlan, failSolve bool
	}{
		{"wrong coeff 1", boolRow, 2, binaryR1C, []int64{1, 1}, false, true},
		{"wrong coeff 3", boolRow, 2, binaryR1C, []int64{1, 1}, false, true},
		{"wrong coeff 0", boolRow, 2, binaryR1C, []int64{1, 0}, false, true},
		{"zero", boolRow, 2, binaryR1C, []int64{1, 0}, false, false},
		{"one", boolRow, 2, binaryR1C, []int64{1, 1}, false, false},
		{"negative", boolRow, 2, binaryR1C, []int64{1, -1}, false, true},
		{"two", boolRow, 2, binaryR1C, []int64{1, 2}, false, true},
		{"wrong constant", boolRow, 2, binaryR1C, []int64{2, 1}, false, true},
		{"unassigned bit", boolRow, 1, binaryR1C, []int64{1, 0}, true, false},
		{"different bit", change(boolRow, 9, 0), 2, ordinaryR1C, []int64{1, 0}, false, true},
		{"different sign", change(boolRow, 6, 1), 2, ordinaryR1C, []int64{1, 1}, false, true},
		{"different output", change(boolRow, 10, 1), 2, ordinaryR1C, []int64{1, 0}, false, true},
		{"square", square, 3, squareR1C, []int64{1, 7, -1, 0}, false, false},
		{"negated output", change(square, 12, 3), 3, squareR1C, []int64{1, 7, -1, 0}, false, false},
		{"scaled output", change(square, 12, 2), 3, squareR1C, []int64{1, 7, -1, 0}, false, false},
		{"zero output coefficient", change(square, 12, 0), 3, squareR1C, []int64{1, 7, -1, 0}, false, true},
		{"wrong result", square, 4, squareR1C, []int64{1, 7, -1, 226}, false, true},
		{"known result", square, 4, squareR1C, []int64{1, 7, -1, 225}, false, false},
		{"different coefficient", change(square, 8, 1), 3, ordinaryR1C, []int64{1, 7, -1, 0}, false, false},
		{"different wire", change(square, 9, 0), 3, ordinaryR1C, []int64{1, 7, -1, 0}, false, false},
		{"alias", change(square, 13, 1), 3, squareR1C, []int64{1, 7, -1}, false, true},
		{"multiple unsolved", change(square, 5, 3), 3, ordinaryR1C, []int64{1, 7, -1, 0}, true, false},
		{"duplicate target", []uint32{12, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 2}, 2, ordinaryR1C, []int64{1, 7, 0}, true, false},
		{"no output", []uint32{8, 1, 1, 0, 1, 1, 1, 1}, 2, ordinaryR1C, []int64{1, 7}, false, true},
		{"solve L", []uint32{10, 1, 1, 1, 1, 2, 1, 1, 1, 0}, 2, ordinaryR1C, []int64{1, 7, 0}, false, false},
		{"solve R", []uint32{10, 1, 1, 1, 1, 1, 1, 2, 1, 0}, 2, ordinaryR1C, []int64{1, 7, 0}, false, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			raw := cs.NewR1CS(0)
			raw.Public = make([]string, c.inputs)
			for _, idx := range []int{0, 1, 3} {
				if c.name == fmt.Sprintf("wrong coeff %d", idx) {
					raw.Coefficients[idx].SetInt64(2)
				}
			}
			raw.NbInternalVariables = len(c.data) - c.inputs
			raw.Blueprints = []constraint.Blueprint{&constraint.BlueprintGenericR1C{}}
			raw.Instructions = []constraint.PackedInstruction{{}}
			raw.Levels = [][]uint32{{0}}
			raw.CallData = c.row
			raw.NbConstraints = 1
			s, err := newR1CSSolver(raw, nil)
			if (err != nil) != c.failPlan {
				t.Fatalf("plan error %v", err)
			}
			if err != nil {
				return
			}
			defer unmapElements(s.terms)
			if s.patterns[0] != c.pattern {
				t.Fatalf("pattern %d", s.patterns[0])
			}
			run := func() ([]fr.Element, error) {
				s.values = make([]fr.Element, len(c.data))
				for j, v := range c.data {
					s.values[j].SetInt64(v)
				}
				err := s.solveR1C(s.order[0])
				return s.values, err
			}
			got, err := run()
			s.patterns = nil
			want, werr := run()
			if (err != nil) != c.failSolve || fmt.Sprint(err) != fmt.Sprint(werr) || !slices.Equal(got, want) {
				t.Fatalf("got %v %v, want %v %v", got, err, want, werr)
			}
		})
	}
}
