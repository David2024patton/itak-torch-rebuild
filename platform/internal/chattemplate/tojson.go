package chattemplate

import (
	"fmt"
	"strconv"
	"strings"
)

// evalToJSON implements the tojson filter with Jinja's semantics:
// the value is serialized as Python's json.dumps serializes it,
// then marked safe, which in this print-only renderer means the
// JSON text passes through unchanged (without the HTML entity
// escaping Jinja applies on top, which belongs to autoescaping
// web contexts, not prompt building). The default dump uses the
// compact separators and sorts mapping keys — the ATEM template
// relies on exactly this when it serializes tool schemas, whose
// key order in the prompt is therefore sorted, as under Jinja.
// The indent keyword (a non-negative integer) switches to the
// pretty form with ", " after colons and one entry per line, and
// sort_keys (default true) may be set false to keep recorded
// insertion order. The encoded text charges the output budget
// like any other produced text: a filter can be applied to a
// whole tool schema at every message.
// maxToJSONIndent is the largest tojson indent the renderer
// honors: past it the padding is a memory lever, not formatting.
const maxToJSONIndent = 8

func evalToJSON(x *vExpr, e *env, base value) (value, error) {
	if len(x.args) > 0 {
		return value{}, fmt.Errorf("%w: filter \"tojson\" takes keyword arguments only", ErrUnsupported)
	}
	indent := -1
	sortKeys := true
	for name, argExpr := range x.kw {
		v, err := eval(argExpr, e)
		if err != nil {
			return value{}, err
		}
		switch name {
		case "indent":
			if v.kind != vNum || v.n < 0 || v.n != float64(int(v.n)) {
				return value{}, fmt.Errorf("%w: filter \"tojson\" indent is not a non-negative integer", ErrUnsupported)
			}
			if v.n > maxToJSONIndent {
				// The indent is refused at validation time, before
				// the padding is materialized: an unbounded indent
				// is a memory lever the output budget only sees
				// after the allocation.
				return value{}, fmt.Errorf("%w: filter \"tojson\" indent over %d", ErrBudget, maxToJSONIndent)
			}
			indent = int(v.n)
		case "sort_keys":
			if v.kind != vBool {
				return value{}, fmt.Errorf("%w: filter \"tojson\" sort_keys is not a boolean", ErrUnsupported)
			}
			sortKeys = v.b
		default:
			return value{}, fmt.Errorf("%w: filter \"tojson\" argument %q", ErrUnsupported, name)
		}
	}
	var sb strings.Builder
	if err := writeJSONValue(&sb, base, indent, sortKeys, 0); err != nil {
		return value{}, err
	}
	out := sb.String()
	if err := e.budget.write(len(out)); err != nil {
		return value{}, err
	}
	return strValue(out), nil
}

// writeJSONValue serializes a value the way Python's json.dumps
// does, which is what Jinja's tojson wraps: strings escape the
// backslash and control characters as \u00XX (with the short
// escapes for newline, tab, and carriage return), the quote
// itself as \" (or \u0022 in Jinja's HTML-safe pass, which also
// escapes <, >, & and ' the same unicode way; the fixture's
// schema dumps come through llama.cpp's minja runtime, whose
// tojson is a plain nlohmann::json dump, and this encoder
// follows that plain form for the quote — tool schemas pinned
// against the reference environment are byte-compared in the
// golden tests), plus <, >, and & as \u003c, \u003e, \u0026
// (shared by the HTML-safe form), and non-ASCII characters as
// \uXXXX because ensure_ascii defaults to true. Numbers print
// as Python prints them: integral floats without a fraction,
// other floats in the shortest round-trip decimal; NaN and the
// infinities print as Python's bare NaN/Infinity/-Infinity
// tokens, as json.dumps emits them by default. Mappings print
// their keys sorted unless sortKeys is false and the mapping
// carries an insertion order. Container nesting is bounded
// explicitly (Python bounds it with its recursion limit): a
// pathological value refuses by name instead of overflowing the
// stack.
func writeJSONValue(sb *strings.Builder, v value, indent int, sortKeys bool, depth int) error {
	const maxJSONDepth = 512
	if depth > maxJSONDepth {
		return fmt.Errorf("%w: filter \"tojson\" over a value nested deeper than %d", ErrUnsupported, maxJSONDepth)
	}
	switch v.kind {
	case vStr:
		writeJSONString(sb, v.s)
	case vNum:
		sb.WriteString(jsonNumber(v.n))
	case vBool:
		if v.b {
			sb.WriteString("true")
		} else {
			sb.WriteString("false")
		}
	case vNone:
		sb.WriteString("null")
	case vList:
		if len(v.list) == 0 {
			sb.WriteString("[]")
			return nil
		}
		sb.WriteByte('[')
		for i, el := range v.list {
			if i > 0 {
				sb.WriteByte(',')
			}
			writeJSONIndent(sb, indent, depth+1, i > 0)
			if err := writeJSONValue(sb, el, indent, sortKeys, depth+1); err != nil {
				return err
			}
		}
		writeJSONIndent(sb, indent, depth, len(v.list) > 0)
		sb.WriteByte(']')
	case vDict:
		if len(v.dict) == 0 {
			sb.WriteString("{}")
			return nil
		}
		keys := v.orderedKeys()
		if !sortKeys {
			// Insertion order already; nothing to arrange.
		} else {
			sorted := make([]string, len(keys))
			copy(sorted, keys)
			sortStrings(sorted)
			keys = sorted
		}
		sb.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				sb.WriteByte(',')
			}
			writeJSONIndent(sb, indent, depth+1, i > 0)
			writeJSONString(sb, k)
			sb.WriteByte(':')
			if indent >= 0 {
				sb.WriteByte(' ')
			}
			if err := writeJSONValue(sb, v.dict[k], indent, sortKeys, depth+1); err != nil {
				return err
			}
		}
		writeJSONIndent(sb, indent, depth, len(v.dict) > 0)
		sb.WriteByte('}')
	default:
		return fmt.Errorf("%w: filter \"tojson\" over a value with no JSON form", ErrUnsupported)
	}
	return nil
}

// writeJSONIndent emits the pretty-print line break and padding
// for one entry when indent is on, and nothing in compact form.
// The first entry of a container opens on the container's own
// line; every entry, first included, ends up indented by its
// level once the comma or opening bracket before it is written.
func writeJSONIndent(sb *strings.Builder, indent, level int, afterComma bool) {
	if indent < 0 {
		return
	}
	_ = afterComma
	sb.WriteByte('\n')
	for i := 0; i < indent*level; i++ {
		sb.WriteByte(' ')
	}
}

// writeJSONString writes one string with Python json escaping.
func writeJSONString(sb *strings.Builder, s string) {
	sb.WriteByte('"')
	for _, r := range s {
		switch {
		case r == '"':
			sb.WriteString(`\"`)
		case r == '\\':
			sb.WriteString(`\\`)
		case r == '\n':
			sb.WriteString(`\n`)
		case r == '\r':
			sb.WriteString(`\r`)
		case r == '\t':
			sb.WriteString(`\t`)
		case r == '\b':
			sb.WriteString(`\b`)
		case r == '\f':
			sb.WriteString(`\f`)
		case r == '<':
			sb.WriteString(`\u003c`)
		case r == '>':
			sb.WriteString(`\u003e`)
		case r == '&':
			sb.WriteString(`\u0026`)
		case r < 0x20:
			fmt.Fprintf(sb, `\u%04x`, r)
		case r < 0x80:
			sb.WriteRune(r)
		case r <= 0xFFFF:
			fmt.Fprintf(sb, `\u%04x`, r)
		default:
			// Above the basic multilingual plane, Python emits
			// a UTF-16 surrogate pair.
			r -= 0x10000
			fmt.Fprintf(sb, `\u%04x\u%04x`, 0xD800+(r>>10), 0xDC00+(r&0x3FF))
		}
	}
	sb.WriteByte('"')
}

// jsonNumber formats a float the way Python's repr does for the
// magnitudes chat data carries: integral values print without a
// fraction, others go through pythonNumber, the one shared
// Python-repr formatter for both number exits in this package.
func jsonNumber(n float64) string {
	if n != n {
		return "NaN"
	}
	if n > 1.7976931348623157e308 {
		return "Infinity"
	}
	if n < -1.7976931348623157e308 {
		return "-Infinity"
	}
	if n == float64(int64(n)) && n < 9.0e15 && n > -9.0e15 {
		return strconv.FormatInt(int64(n), 10)
	}
	return pythonNumber(n)
}

// pythonNumber formats a finite float the way Python's repr does:
// the shortest digit string that round-trips, in plain decimal
// notation while the decimal exponent stays in [-4, 16), and in
// scientific notation outside that range, with the mantissa
// carrying a decimal point only when it has more than one digit
// and the exponent signed and at least two digits. The tojson
// encoder and direct printing (values.go stringify) both call
// this, so one value renders as one text under either construct.
func pythonNumber(n float64) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	// strconv's 'e' form carries the shortest round-trip digit
	// string with its decimal exponent: d.dddde±XX.
	s := strconv.FormatFloat(n, 'e', -1, 64)
	ePos := strings.IndexByte(s, 'e')
	exp, _ := strconv.Atoi(s[ePos+1:])
	digits := s[:ePos]
	if len(digits) > 1 {
		digits = digits[:1] + digits[2:] // drop the point
	}
	var out string
	if exp >= -4 && exp < 16 {
		// Plain notation: the point sits after exp+1 digits.
		point := exp + 1
		switch {
		case point >= len(digits):
			out = digits + strings.Repeat("0", point-len(digits))
		case point > 0:
			out = digits[:point] + "." + digits[point:]
		default:
			out = "0." + strings.Repeat("0", -point) + digits
		}
	} else {
		mant := digits
		if len(digits) > 1 {
			mant = digits[:1] + "." + digits[1:]
		}
		sign := "+"
		if exp < 0 {
			sign = "-"
			exp = -exp
		}
		es := strconv.Itoa(exp)
		if len(es) < 2 {
			es = "0" + es
		}
		out = mant + "e" + sign + es
	}
	if neg {
		return "-" + out
	}
	return out
}

func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}
