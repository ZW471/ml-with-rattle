"""A small syntax highlighter for the site's code blocks: Rust (the library's API), bash, Starlark/Python
and BibTeX. Produces <span class="h-..."> tokens; the classes are styled in site.css."""
import html, re

RUST_KW = set("as break const continue crate else enum extern false fn for if impl in let loop match mod move mut "
              "pub ref return self Self static struct super trait true type unsafe use where while dyn".split())
PY_KW = set("def return import from if else elif for in not and or True False None lambda with as class pass".split())

TOKEN = re.compile(r"""
    (?P<comment>//[^\n]*|\#[^\n]*)|
    (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n]){2,}')|
    (?P<char>'(?:\\.|[^'\\])')|
    (?P<lifetime>'[A-Za-z_][A-Za-z0-9_]*)|
    (?P<number>\b\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?(?:f32|f64|u8|u16|u32|u64|usize|i8|i16|i32|i64|isize)?\b)|
    (?P<macro>\b[A-Za-z_][A-Za-z0-9_]*!)|
    (?P<ident>\b[A-Za-z_][A-Za-z0-9_]*\b)|
    (?P<punct>::|->|=>|[{}()\[\];,.:&|<>=+\-*/%!?@])|
    (?P<space>\s+)|
    (?P<other>.)""", re.X | re.S)

def _span(cls, text):
    text = html.escape(text, quote=False)
    return f'<span class="h-{cls}">{text}</span>' if cls else text

def _code(code, keywords, comment_marker, call_color=True, type_color=True):
    out = []
    for m in TOKEN.finditer(code):
        kind, text = m.lastgroup, m.group()
        cls = None
        if kind == "comment":
            if text.startswith(comment_marker):
                cls = "cm"
            else:  # a '#' in Rust or '//' in bash is not a comment: re-emit as punctuation
                out.append(_span(None, text[0]))
                out.append(_code(text[1:], keywords, comment_marker, call_color, type_color))
                continue
        elif kind in ("string", "char"):
            cls = "str"
        elif kind == "number":
            cls = "num"
        elif kind == "macro":
            cls = "mac"
        elif kind == "lifetime":
            cls = "lt"
        elif kind == "ident":
            if text in keywords:
                cls = "kw"
            elif type_color and re.match(r"[A-Z]", text) and text != "T":
                cls = "ty"
            elif call_color and code[m.end():m.end() + 1] == "(":
                cls = "fn"
        out.append(_span(cls, text))
    return "".join(out)

def _bash(code):
    out = []
    for line in code.split("\n"):
        if line.lstrip().startswith("#"):
            out.append(_span("cm", line)); continue
        # comment after the command
        body, hash_, comment = line.partition("  #")
        parts = []
        first = True
        for tok in re.split(r"(\s+)", body):
            if tok.strip() == "":
                parts.append(html.escape(tok)); continue
            if re.match(r"^[A-Z_][A-Z0-9_]*=", tok):
                parts.append(_span("ty", tok))
            elif first:
                parts.append(_span("fn", tok)); first = False
            elif tok.startswith("-"):
                parts.append(_span("kw", tok))
            elif re.match(r"^\d", tok):
                parts.append(_span("num", tok))
            else:
                parts.append(html.escape(tok))
            if tok in ("&&", "|", ";"):
                first = True
        out.append("".join(parts) + (_span("cm", hash_ + comment) if hash_ else ""))
    return "\n".join(out)

def _bibtex(code):
    code = html.escape(code, quote=False)
    code = re.sub(r"(@\w+)", r'<span class="h-kw">\1</span>', code)
    code = re.sub(r"(?m)^(\s*)(\w+)(\s*=)", r'\1<span class="h-fn">\2</span>\3', code)
    code = re.sub(r"(\{[^{}]*\})", r'<span class="h-str">\1</span>', code)
    return code

def highlight(code, lang):
    lang = (lang or "").lower()
    if lang in ("rust", "rs", "rattle"):
        return _code(code, RUST_KW, "//")
    if lang in ("python", "py", "starlark", "bzl", "bazel"):
        return _code(code, PY_KW, "#")
    if lang in ("bash", "sh", "shell", "console"):
        return _bash(code)
    if lang == "bibtex":
        return _bibtex(code)
    return html.escape(code, quote=False)
