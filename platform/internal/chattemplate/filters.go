package chattemplate

import (
	"fmt"
	"strings"
)

// assign implements {% set %}: a plain name binds in the current
// scope; name.attr mutates the named mapping in place, which is
// how namespace() state survives loop iterations.
func assign(e *env, target []string, v value) error {
	if len(target) == 1 {
		e.cur.vars[target[0]] = v
		return nil
	}
	base, ok := e.cur.lookup(target[0])
	if !ok || base.kind != vDict {
		return fmt.Errorf("%w: set %s.%s on a non-mapping", ErrUnsupported, target[0], target[1])
	}
	// A key the mapping does not carry yet joins its iteration
	// order at the end, as Python dict assignment does; the
	// scope's stored copy of the mapping header has to see the
	// new order slice, so write it back.
	if _, seen := base.dict[target[1]]; !seen && base.keys != nil {
		base.keys = append(base.keys, target[1])
		if scopeVars, found := findScopeVars(e.cur, target[0]); found {
			scopeVars[target[0]] = base
		}
	}
	base.dict[target[1]] = v
	return nil
}

// findScopeVars returns the vars map that binds name, walking the
// scope chain the way lookup does.
func findScopeVars(s *scope, name string) (map[string]value, bool) {
	for cur := s; cur != nil; cur = cur.parent {
		if _, ok := cur.vars[name]; ok {
			return cur.vars, true
		}
	}
	return nil, false
}

func evalTest(x *vExpr, e *env) (value, error) {
	v, err := eval(x.lhs, e)
	if err != nil {
		return value{}, err
	}
	var out bool
	switch x.s {
	case "defined":
		out = v.kind != vUndef
	case "undefined":
		out = v.kind == vUndef
	case "none":
		out = v.kind == vNone
	case "string":
		out = v.kind == vStr
	case "boolean":
		out = v.kind == vBool
	case "number":
		out = v.kind == vNum
	case "mapping":
		out = v.kind == vDict
	case "iterable":
		out = v.kind == vList || v.kind == vDict || v.kind == vStr
	default:
		return value{}, fmt.Errorf("%w: test %q", ErrUnsupported, x.s)
	}
	if x.neg {
		out = !out
	}
	return boolValue(out), nil
}

func evalFilter(x *vExpr, e *env) (value, error) {
	base, err := eval(x.lhs, e)
	if err != nil {
		return value{}, err
	}
	argStr := func(i int) (string, error) {
		if len(x.args) <= i {
			return "", fmt.Errorf("%w: filter %q needs %d arguments", ErrUnsupported, x.s, i+1)
		}
		v, err := eval(x.args[i], e)
		if err != nil {
			return "", err
		}
		if v.kind != vStr {
			return "", fmt.Errorf("%w: filter %q argument is not a string", ErrUnsupported, x.s)
		}
		return v.s, nil
	}
	switch x.s {
	case "trim":
		if base.kind != vStr {
			return value{}, fmt.Errorf("%w: filter trim over a non-string", ErrUnsupported)
		}
		return strValue(strings.TrimSpace(base.s)), nil
	case "lower":
		if base.kind != vStr {
			return value{}, fmt.Errorf("%w: filter lower over a non-string", ErrUnsupported)
		}
		return strValue(strings.ToLower(base.s)), nil
	case "replace":
		if base.kind != vStr {
			return value{}, fmt.Errorf("%w: filter replace over a non-string", ErrUnsupported)
		}
		from, err := argStr(0)
		if err != nil {
			return value{}, err
		}
		to, err := argStr(1)
		if err != nil {
			return value{}, err
		}
		out := strings.ReplaceAll(base.s, from, to)
		// A replace can multiply its input (every byte becomes
		// a longer string), so the result charges the output
		// budget like any other produced text.
		if err := e.budget.write(len(out)); err != nil {
			return value{}, err
		}
		return strValue(out), nil
	case "join":
		if base.kind != vList {
			return value{}, fmt.Errorf("%w: filter join over a non-list", ErrUnsupported)
		}
		sep, err := argStr(0)
		if err != nil {
			return value{}, err
		}
		parts := make([]string, 0, len(base.list))
		for _, el := range base.list {
			s, err := el.stringify()
			if err != nil {
				return value{}, err
			}
			parts = append(parts, s)
		}
		out := strings.Join(parts, sep)
		if err := e.budget.write(len(out)); err != nil {
			return value{}, err
		}
		return strValue(out), nil
	case "tojson":
		return evalToJSON(x, e, base)
	}
	return value{}, fmt.Errorf("%w: filter %q", ErrUnsupported, x.s)
}

func evalMethod(x *vExpr, e *env) (value, error) {
	base, err := eval(x.lhs, e)
	if err != nil {
		return value{}, err
	}
	switch x.s {
	case "get":
		if base.kind != vDict {
			return value{}, fmt.Errorf("%w: method get on a non-mapping", ErrUnsupported)
		}
		if len(x.args) < 1 || len(x.args) > 2 {
			return value{}, fmt.Errorf("%w: method get with %d arguments", ErrUnsupported, len(x.args))
		}
		key, err := eval(x.args[0], e)
		if err != nil {
			return value{}, err
		}
		if key.kind != vStr {
			return value{}, fmt.Errorf("%w: method get with a non-string key", ErrUnsupported)
		}
		if v, ok := base.dict[key.s]; ok {
			return v, nil
		}
		if len(x.args) == 2 {
			return eval(x.args[1], e)
		}
		return value{kind: vNone}, nil
	case "split":
		if base.kind != vStr {
			return value{}, fmt.Errorf("%w: method split on a non-string", ErrUnsupported)
		}
		if len(x.args) != 1 {
			return value{}, fmt.Errorf("%w: method split with %d arguments", ErrUnsupported, len(x.args))
		}
		sep, err := eval(x.args[0], e)
		if err != nil {
			return value{}, err
		}
		if sep.kind != vStr || sep.s == "" {
			return value{}, fmt.Errorf("%w: method split with a bad separator", ErrUnsupported)
		}
		parts := strings.Split(base.s, sep.s)
		out := make([]value, len(parts))
		for i, part := range parts {
			out[i] = strValue(part)
		}
		return listValue(out), nil
	case "items":
		if base.kind != vDict {
			return value{}, fmt.Errorf("%w: method items on a non-mapping", ErrUnsupported)
		}
		// Pair items in the mapping's iteration order: the
		// insertion order caller data arrived in, or sorted
		// order for mappings without one (see values.go). The
		// ATEM template prints one parameter block per pair,
		// so this order is prompt text, not an internal detail.
		keys := base.orderedKeys()
		out := make([]value, 0, len(keys))
		for _, k := range keys {
			out = append(out, listValue([]value{strValue(k), base.dict[k]}))
		}
		return listValue(out), nil
	}
	return value{}, fmt.Errorf("%w: method call %s(...)", ErrUnsupported, x.s)
}

func evalCall(x *vExpr, e *env) (value, error) {
	if x.s == "namespace" {
		d := map[string]value{}
		for name, argExpr := range x.kw {
			v, err := eval(argExpr, e)
			if err != nil {
				return value{}, err
			}
			d[name] = v
		}
		if len(x.args) > 0 {
			return value{}, fmt.Errorf("%w: namespace() with positional arguments", ErrUnsupported)
		}
		return dictValue(d), nil
	}
	if _, isMacro := e.macros[x.s]; !isMacro {
		if v, ok := e.cur.lookup(x.s); ok && v.kind == vBuiltin {
			return evalBuiltin(v.s, x, e)
		}
	}
	m, ok := e.macros[x.s]
	if !ok {
		// raise_exception and every other unknown call refuse by
		// name when actually evaluated; untaken branches never
		// reach here.
		return value{}, fmt.Errorf("%w: function call %s(...)", ErrUnsupported, x.s)
	}
	// Jinja raises on arguments the macro cannot take; silently
	// dropping them hides template bugs (G400). A surplus
	// positional, a keyword naming no parameter, and a keyword
	// duplicating a positionally filled parameter all refuse.
	if len(x.args) > len(m.params) {
		return value{}, fmt.Errorf("%w: macro %q takes %d arguments, got %d positional", ErrUnsupported, x.s, len(m.params), len(x.args))
	}
	for name := range x.kw {
		known := false
		for i, param := range m.params {
			if param == name {
				known = true
				if i < len(x.args) {
					return value{}, fmt.Errorf("%w: macro %q got multiple values for argument %q", ErrUnsupported, x.s, name)
				}
				break
			}
		}
		if !known {
			return value{}, fmt.Errorf("%w: macro %q has no parameter %q", ErrUnsupported, x.s, name)
		}
	}
	vars := map[string]value{}
	for i, param := range m.params {
		if i < len(x.args) {
			v, err := eval(x.args[i], e)
			if err != nil {
				return value{}, err
			}
			if err := e.budget.write(valueBytes(v)); err != nil {
				return value{}, err
			}
			vars[param] = v
		} else if kwExpr, ok := x.kw[param]; ok {
			v, err := eval(kwExpr, e)
			if err != nil {
				return value{}, err
			}
			if err := e.budget.write(valueBytes(v)); err != nil {
				return value{}, err
			}
			vars[param] = v
		} else {
			vars[param] = undefValue(param)
		}
	}
	// A macro call charges a step of its own, on top of the
	// nodes its body renders, so the total call count in one
	// render is bounded directly and not only through bodies.
	if err := e.budget.step(); err != nil {
		return value{}, err
	}
	if err := e.budget.enterMacro(x.s); err != nil {
		return value{}, err
	}
	defer func() { e.budget.depth-- }()
	// Macros see the global scope plus their parameters, as in
	// Jinja; the caller's locals do not leak in.
	macroEnv := &env{global: e.global, cur: &scope{vars: vars, parent: e.global}, macros: e.macros, now: e.now, budget: e.budget}
	var sb strings.Builder
	if err := renderNodes(m.body, macroEnv, &sb); err != nil {
		return value{}, err
	}
	// The returned text is materialized here and will be
	// charged again wherever it is consumed (printed or passed
	// on as an argument); charging it at production too keeps
	// a macro that duplicates its argument a constant number
	// of times per call from growing memory a level at a time
	// while the charges land only at the final print.
	if err := e.budget.write(sb.Len()); err != nil {
		return value{}, err
	}
	return strValue(sb.String()), nil
}

// trailingFilter reports whether an expression tree's root is a
// bare filter application over a name or attribute chain — the
// shape the add case completes. Grouped operands (parentheses in
// Jinja) parse as the same root shape here, which is harmless:
// those are exactly the operands Jinja binds the filter to.
func trailingFilter(x *vExpr) (*vExpr, bool) {
	if x == nil || x.kind != "filter" {
		return nil, false
	}
	switch x.lhs.kind {
	case "name", "attr", "index":
		return x, true
	}
	return nil, false
}

// valueBytes measures the bytes a value stands for, for the
// output budget: the string itself, or the element total of a
// container. Scalars carry no production cost worth charging.
func valueBytes(v value) int {
	switch v.kind {
	case vStr:
		return len(v.s)
	case vList:
		n := 0
		for _, el := range v.list {
			n += valueBytes(el)
		}
		return n
	case vDict:
		n := 0
		for _, el := range v.dict {
			n += valueBytes(el)
		}
		return n
	}
	return 0
}
