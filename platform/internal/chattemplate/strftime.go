package chattemplate

import (
	"fmt"
	"strings"
	"time"
)

// evalBuiltin runs a call to a builtin function value. The only
// builtin is strftime_now(format), the host-clock function the
// reference template environment defines; it exists so templates
// that print the current date (guarded by `is defined`, as the
// Glimmer ATEM template does) render the same text llama.cpp
// renders. The format language is the strftime subset chat
// templates use; an unknown specifier refuses by name.
func evalBuiltin(name string, x *vExpr, e *env) (value, error) {
	if name != "strftime_now" {
		return value{}, fmt.Errorf("%w: function call %s(...)", ErrUnsupported, name)
	}
	if len(x.args) != 1 || len(x.kw) > 0 {
		return value{}, fmt.Errorf("%w: strftime_now takes one format argument", ErrUnsupported)
	}
	fv, err := eval(x.args[0], e)
	if err != nil {
		return value{}, err
	}
	if fv.kind != vStr {
		return value{}, fmt.Errorf("%w: strftime_now format is not a string", ErrUnsupported)
	}
	out, err := formatStrftime(e.now, fv.s)
	if err != nil {
		return value{}, err
	}
	return strValue(out), nil
}

func formatStrftime(t time.Time, format string) (string, error) {
	var sb strings.Builder
	for i := 0; i < len(format); i++ {
		if format[i] != '%' {
			sb.WriteByte(format[i])
			continue
		}
		i++
		if i >= len(format) {
			return "", fmt.Errorf("%w: strftime format ends with a lone %%", ErrUnsupported)
		}
		switch format[i] {
		case '%':
			sb.WriteByte('%')
		case 'Y':
			fmt.Fprintf(&sb, "%04d", t.Year())
		case 'y':
			fmt.Fprintf(&sb, "%02d", t.Year()%100)
		case 'm':
			fmt.Fprintf(&sb, "%02d", int(t.Month()))
		case 'd':
			fmt.Fprintf(&sb, "%02d", t.Day())
		case 'H':
			fmt.Fprintf(&sb, "%02d", t.Hour())
		case 'M':
			fmt.Fprintf(&sb, "%02d", t.Minute())
		case 'S':
			fmt.Fprintf(&sb, "%02d", t.Second())
		case 'j':
			fmt.Fprintf(&sb, "%03d", t.YearDay())
		default:
			return "", fmt.Errorf("%w: strftime specifier %%%c", ErrUnsupported, format[i])
		}
	}
	return sb.String(), nil
}
