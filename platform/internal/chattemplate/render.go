package chattemplate

import (
	"fmt"
	"math"
	"strings"
	"time"
)

// ---- evaluation --------------------------------------------------------

type scope struct {
	vars   map[string]value
	parent *scope
}

func (s *scope) lookup(name string) (value, bool) {
	for cur := s; cur != nil; cur = cur.parent {
		if v, ok := cur.vars[name]; ok {
			return v, true
		}
	}
	return value{}, false
}

type env struct {
	global *scope
	cur    *scope
	macros map[string]*macroNode
	now    time.Time
	budget *renderBudget
}

func (e *env) child(vars map[string]value) *env {
	return &env{global: e.global, cur: &scope{vars: vars, parent: e.cur}, macros: e.macros, now: e.now, budget: e.budget}
}

// renderBudget is the shared accounting every render in one
// Render call draws from: child scopes and macro invocations all
// carry the same pointer, so nesting cannot reset a budget.
type renderBudget struct {
	steps     int // nodes rendered plus loop iterations executed
	depth     int // macro calls currently open
	exprDepth int // expression evaluations currently open
	written   int // bytes produced, output and intermediate alike
}

// step charges one unit of work against the step budget.
func (b *renderBudget) step() error {
	b.steps++
	if b.steps > maxRenderSteps {
		return fmt.Errorf("%w: more than %d evaluated nodes and loop iterations", ErrBudget, maxRenderSteps)
	}
	return nil
}

// write charges produced text against the output budget. Every
// sink counts, including a macro's private buffer, so text must
// fit the budget at production time, not at the print site.
func (b *renderBudget) write(n int) error {
	b.written += n
	if b.written > maxRenderOutput {
		return fmt.Errorf("%w: more than %d bytes of output", ErrBudget, maxRenderOutput)
	}
	return nil
}

// enterMacro opens a macro call against the depth budget.
func (b *renderBudget) enterMacro(name string) error {
	b.depth++
	if b.depth > maxMacroDepth {
		return fmt.Errorf("%w: macro call depth over %d at %q", ErrBudget, maxMacroDepth, name)
	}
	return nil
}

// enterExpr opens one level of expression evaluation against
// the expression depth budget (critic cycle 1, L11). The parser
// bounds its own recursion with the same maxExprDepth, but the
// iterative grammar loops (a + a + a ..., a.b.c..., x or y or
// ...) build left-leaning trees of unbounded depth from a flat
// parse, and the evaluator walks those recursively: without
// this charge, a long flat expression stack-overflowed the
// process at render time.
func (b *renderBudget) enterExpr() error {
	b.exprDepth++
	if b.exprDepth > maxExprDepth {
		return fmt.Errorf("%w: expression depth over %d", ErrBudget, maxExprDepth)
	}
	return nil
}

func (b *renderBudget) exitExpr() { b.exprDepth-- }

func renderNodes(nodes []node, e *env, sb *strings.Builder) error {
	for _, n := range nodes {
		if err := e.budget.step(); err != nil {
			return err
		}
		switch n := n.(type) {
		case textNode:
			if err := e.budget.write(len(n.s)); err != nil {
				return err
			}
			sb.WriteString(n.s)
		case printNode:
			v, err := eval(n.expr, e)
			if err != nil {
				return err
			}
			s, err := v.stringify()
			if err != nil {
				return err
			}
			if err := e.budget.write(len(s)); err != nil {
				return err
			}
			sb.WriteString(s)
		case setNode:
			v, err := eval(n.expr, e)
			if err != nil {
				return err
			}
			if err := assign(e, n.target, v); err != nil {
				return err
			}
		case macroNode:
			e.macros[n.name] = &n
		case forNode:
			iter, err := eval(n.iter, e)
			if err != nil {
				return err
			}
			if iter.kind != vList {
				return fmt.Errorf("%w: for over a non-list value", ErrUnsupported)
			}
			for i, item := range iter.list {
				// An empty loop body spends no node steps, so
				// iterations charge the step budget directly:
				// a loop over an attacker-sized list is work
				// even when it prints nothing.
				if err := e.budget.step(); err != nil {
					return err
				}
				vars := map[string]value{
					"loop": dictValue(map[string]value{
						"index":  numValue(float64(i + 1)),
						"index0": numValue(float64(i)),
						"first":  boolValue(i == 0),
						"last":   boolValue(i == len(iter.list)-1),
						"length": numValue(float64(len(iter.list))),
					}),
				}
				if len(n.vars) == 2 {
					if item.kind != vList || len(item.list) != 2 {
						return fmt.Errorf("%w: for pair target over a non-pair item", ErrUnsupported)
					}
					vars[n.vars[0]] = item.list[0]
					vars[n.vars[1]] = item.list[1]
				} else {
					vars[n.vars[0]] = item
				}
				if err := renderNodes(n.body, e.child(vars), sb); err != nil {
					return err
				}
			}
		case ifNode:
			for _, br := range n.branches {
				if br.cond == nil {
					if err := renderNodes(br.body, e, sb); err != nil {
						return err
					}
					break
				}
				cond, err := eval(br.cond, e)
				if err != nil {
					return err
				}
				if cond.truthy() {
					if err := renderNodes(br.body, e, sb); err != nil {
						return err
					}
					break
				}
			}
		}
	}
	return nil
}

// eval evaluates one expression node under the expression
// depth budget: every recursive step of the tree walk passes
// through here, so the live depth of the walk is the depth of
// the expression tree, and enterExpr refuses past maxExprDepth
// by name instead of letting the walk overflow the stack.
func eval(x *vExpr, e *env) (value, error) {
	if err := e.budget.enterExpr(); err != nil {
		return value{}, err
	}
	defer e.budget.exitExpr()
	return evalNode(x, e)
}

func evalNode(x *vExpr, e *env) (value, error) {
	switch x.kind {
	case "lit":
		return strValue(x.s), nil
	case "num":
		return numValue(x.n), nil
	case "bool":
		return boolValue(x.b), nil
	case "none":
		return value{kind: vNone}, nil
	case "name":
		if v, ok := e.cur.lookup(x.s); ok {
			return v, nil
		}
		return undefValue(x.s), nil
	case "listlit":
		elems := make([]value, 0, len(x.args))
		for _, a := range x.args {
			v, err := eval(a, e)
			if err != nil {
				return value{}, err
			}
			elems = append(elems, v)
		}
		return listValue(elems), nil
	case "dictlit":
		d := make(map[string]value, len(x.args)/2)
		for i := 0; i+1 < len(x.args); i += 2 {
			k, err := eval(x.args[i], e)
			if err != nil {
				return value{}, err
			}
			if k.kind != vStr {
				return value{}, fmt.Errorf("%w: mapping literal key is not a string", ErrUnsupported)
			}
			v, err := eval(x.args[i+1], e)
			if err != nil {
				return value{}, err
			}
			d[k.s] = v
		}
		return dictValue(d), nil
	case "attr":
		base, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		return getAttr(base, x.s), nil
	case "index":
		base, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		idx, err := eval(x.rhs, e)
		if err != nil {
			return value{}, err
		}
		return getIndex(base, idx)
	case "add":
		l, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		r, err := eval(x.rhs, e)
		if err != nil {
			return value{}, err
		}
		// The ATEM template concatenates a string with a filtered
		// value ('...' + rns.recipients | join(', ')): Jinja binds
		// the filter tighter than +, so the right operand parses
		// as one filtered primary. This parser reads a whole
		// conditional expression there instead, leaving the
		// filter node as the top of its tree; evaluate that node
		// here, which composes because filters are pure. The
		// parse-level binding stays the subtree case this
		// codebase has always had: a filter whose base is itself
		// the concatenation is outside it and refuses by name.
		if r.kind == vUndef {
			if fr, ok := trailingFilter(x.rhs); ok {
				r, err = evalFilter(fr, e)
				if err != nil {
					return value{}, err
				}
			}
		}
		out, err := addValues(l, r)
		if err != nil {
			return value{}, err
		}
		// Concatenation materializes a new string or list, so
		// it charges the output budget: a doubling chain of
		// '+' over a value produces bytes long before any
		// print site sees them.
		if err := e.budget.write(valueBytes(out)); err != nil {
			return value{}, err
		}
		return out, nil
	case "eq", "ne":
		l, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		r, err := eval(x.rhs, e)
		if err != nil {
			return value{}, err
		}
		eq := valuesEqual(l, r)
		if x.kind == "ne" {
			eq = !eq
		}
		return boolValue(eq), nil
	case "in", "notin":
		l, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		r, err := eval(x.rhs, e)
		if err != nil {
			return value{}, err
		}
		in, err := valueIn(l, r)
		if err != nil {
			return value{}, err
		}
		if x.kind == "notin" {
			in = !in
		}
		return boolValue(in), nil
	case "and":
		l, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		if !l.truthy() {
			return l, nil
		}
		return eval(x.rhs, e)
	case "or":
		l, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		if l.truthy() {
			return l, nil
		}
		return eval(x.rhs, e)
	case "not":
		l, err := eval(x.lhs, e)
		if err != nil {
			return value{}, err
		}
		return boolValue(!l.truthy()), nil
	case "test":
		return evalTest(x, e)
	case "cond":
		c, err := eval(x.cond, e)
		if err != nil {
			return value{}, err
		}
		if c.truthy() {
			return eval(x.lhs, e)
		}
		return eval(x.rhs, e)
	case "filter":
		return evalFilter(x, e)
	case "method":
		return evalMethod(x, e)
	case "call":
		return evalCall(x, e)
	}
	return value{}, fmt.Errorf("%w: expression kind %q", ErrUnsupported, x.kind)
}

func getAttr(base value, name string) value {
	if base.kind == vDict {
		if v, ok := base.dict[name]; ok {
			return v
		}
	}
	if base.kind == vUndef {
		return base
	}
	return undefValue(name)
}

func getIndex(base, idx value) (value, error) {
	switch base.kind {
	case vDict:
		if idx.kind != vStr {
			return value{}, fmt.Errorf("%w: mapping index is not a string", ErrUnsupported)
		}
		if v, ok := base.dict[idx.s]; ok {
			return v, nil
		}
		return undefValue(idx.s), nil
	case vList:
		if idx.kind != vNum {
			return value{}, fmt.Errorf("%w: list index is not a number", ErrUnsupported)
		}
		// A fractional index used to truncate silently toward
		// zero, serving the wrong element with no sign anything
		// was off (critic cycle 1, L128); refuse it by name.
		// (NaN fails this check too: Trunc(NaN) != NaN.)
		if idx.n != math.Trunc(idx.n) {
			return value{}, fmt.Errorf("%w: list index %v is not an integer", ErrUnsupported, idx.n)
		}
		i := int(idx.n)
		if i < 0 || i >= len(base.list) {
			return value{}, fmt.Errorf("%w: list index %d out of range", ErrUnsupported, i)
		}
		return base.list[i], nil
	case vUndef:
		return base, nil
	}
	return value{}, fmt.Errorf("%w: indexing a non-container", ErrUnsupported)
}

func addValues(l, r value) (value, error) {
	switch {
	case l.kind == vStr && r.kind == vStr:
		return strValue(l.s + r.s), nil
	case l.kind == vNum && r.kind == vNum:
		return numValue(l.n + r.n), nil
	case l.kind == vList && r.kind == vList:
		out := make([]value, 0, len(l.list)+len(r.list))
		out = append(out, l.list...)
		out = append(out, r.list...)
		return listValue(out), nil
	}
	return value{}, fmt.Errorf("%w: '+' over values that do not add", ErrUnsupported)
}
