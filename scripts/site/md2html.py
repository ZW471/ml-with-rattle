"""Converts one of the repository's markdown files into a page of the site: the shared top bar, a table
of contents, highlighted code, and the links rewritten so that a file with a page of its own points at
that page, any other file points at the repository on GitHub, and an image under docs/images is served
from the site. build_site.py calls convert_file for the reference and example pages; on its own the
script converts one file:

    python3 scripts/site/md2html.py SRC.md DST.html [REPO_PATH_OF_SRC] [NAV_CURRENT]
"""
import html
import os
import posixpath
import re
import sys

from highlight import highlight
from nav import nav_html

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "https://github.com/ZW471/ml-with-rattle/blob/main/"
EXAMPLES = ["mnist_flow", "mnist_mlp", "mnist_ae", "tiny_shakespeare", "sbm_gnn", "autograd_demo", "bench"]
# Repository paths that have a page of their own on the site.
PAGES = {"docs/API_ML.md": "api-ml.html", "docs/API_PLOT.md": "api-plot.html"}
PAGES.update({f"examples/{e}/README.md": f"example-{e}.html" for e in EXAMPLES})


def slug(text, seen):
    s = re.sub(r"<[^>]+>", "", text)
    s = html.unescape(s).lower()
    s = re.sub(r"[^a-z0-9 _-]", "", s).strip().replace(" ", "-")
    base, i = s or "section", 1
    while s in seen:
        i += 1; s = f"{base}-{i}"
    seen.add(s); return s

def repo_path(h, base):
    """A link relative to the markdown file (in the folder `base` of the repository), as a path from the repository root."""
    return posixpath.normpath(posixpath.join(base, h))

SITE = "https://zw471.github.io/ml-with-rattle/"


def fix_href(h, base):
    if h.startswith(SITE): return h[len(SITE):] or "index.html"  # the site's own pages, relative
    if re.match(r"^[a-z]+:", h) or h.startswith("#"): return h
    path, _, frag = h.partition("#")
    full = repo_path(path, base)
    if full in PAGES: return PAGES[full] + ("#" + frag if frag else "")
    if full == "README.md" and frag == "rattle-versus-pytorch-on-one-h100": return "benchmarks.html"
    if full.startswith("docs/images/"): return full[len("docs/"):]
    return REPO + full + ("#" + frag if frag else "")

def fix_src(h, base):
    """An image's path on the site: the repository's docs/images folder is the site's images folder."""
    if re.match(r"^[a-z]+:", h): return h
    full = repo_path(h, base)
    return full[len("docs/"):] if full.startswith("docs/") else REPO.replace("/blob/", "/raw/") + full

def inline(t, base):
    codes = []
    def keep(m):
        codes.append("<code>" + html.escape(m.group(1), quote=False) + "</code>")
        return f"\x00{len(codes)-1}\x00"
    t = re.sub(r"`([^`]+)`", keep, t)
    t = html.escape(t, quote=False)
    t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", lambda m: f'<img class="shot" src="{html.escape(fix_src(m.group(2), base))}" alt="{m.group(1)}" loading="lazy">', t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{html.escape(fix_href(m.group(2), base))}">{m.group(1)}</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", t)
    t = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], t)
    return t

def split_row(line):
    line = line.strip()
    if line.startswith("|"): line = line[1:]
    if line.endswith("|"): line = line[:-1]
    cells, cur, incode = [], "", False
    for ch in line:
        if ch == "`": incode = not incode
        if ch == "|" and not incode:
            cells.append(cur.strip()); cur = ""
        else: cur += ch
    cells.append(cur.strip()); return [c.replace('\\|', '|') for c in cells]

def convert(md, base):
    """The title, the table of contents and the body of the markdown `md`, whose file is in the repository folder `base`."""
    lines = md.split("\n"); out = []; toc = []; seen = set(); i = 0; title = ""
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            lang = l[3:].strip(); buf = []; i += 1
            while not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            cls = f' class="language-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>" + highlight("\n".join(buf), lang) + "</code></pre>")
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", l)
        if m:
            n = len(m.group(1)); txt = inline(m.group(2), base)
            if n == 1:
                title = m.group(2); out.append(f"<h1>{txt}</h1>")
            else:
                s = slug(txt, seen); toc.append((n, s, txt))
                out.append(f'<h{n} id="{s}"><a class="anchor" href="#{s}">{txt}</a></h{n}>')
            i += 1; continue
        if l.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?\s*$", lines[i+1]):
            head = split_row(l); i += 2; rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            t = ['<div class="table-wrap"><table>', "<thead><tr>" + "".join(f"<th>{inline(c, base)}</th>" for c in head) + "</tr></thead>", "<tbody>"]
            for r in rows:
                assert len(r) == len(head), (r, head)
                t.append("<tr>" + "".join(f"<td>{inline(c, base)}</td>" for c in r) + "</tr>")
            t.append("</tbody></table></div>"); out.append("\n".join(t)); continue
        lm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", l)
        if lm:
            ordered = lm.group(2)[0].isdigit(); tag = "ol" if ordered else "ul"; items = []
            while i < len(lines):
                mm = re.match(r"^([-*]|\d+\.)\s+(.*)$", lines[i])
                if mm and (mm.group(1)[0].isdigit()) == ordered:
                    items.append(mm.group(2)); i += 1
                elif lines[i].startswith("  ") and lines[i].strip() and items:
                    items[-1] += " " + lines[i].strip(); i += 1
                else: break
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x, base)}</li>" for x in items) + f"</{tag}>"); continue
        if not l.strip():
            i += 1; continue
        buf = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("```", "#", "|")) and not re.match(r"^([-*]|\d+\.)\s", lines[i]):
            buf.append(lines[i].strip()); i += 1
        text = " ".join(buf)
        if re.match(r"^(!\[[^\]]*\]\([^)]+\)\s*)+$", text):
            out.append('<p class="figure">' + inline(text, base) + "</p>")
        elif text.startswith("*") and text.endswith("*") and not text.startswith("**"):
            out.append('<p class="caption">' + inline(text, base) + "</p>")
        else:
            out.append("<p>" + inline(text, base) + "</p>")
    return title, toc, "\n".join(out)

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | ml-with-rattle</title>
<meta name="description" content="{title}: documentation of ml-with-rattle, a proved machine-learning library built with Rattle.">
<meta property="og:type" content="article">
<meta property="og:site_name" content="ml-with-rattle">
<meta property="og:title" content="{title} | ml-with-rattle">
<meta property="og:description" content="{title}: documentation of ml-with-rattle, a proved machine-learning library built with Rattle.">
<meta property="og:url" content="{url}">
<meta property="og:image" content="https://zw471.github.io/ml-with-rattle/images/social.png">
<meta property="og:image:width" content="2400">
<meta property="og:image:height" content="1200">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="https://zw471.github.io/ml-with-rattle/images/social.png">
<link rel="stylesheet" href="site.css">
<link rel="icon" type="image/svg+xml" href="favicon.svg">
<link rel="alternate icon" type="image/png" href="favicon.png">
<script src="site.js" defer></script>
</head>
<body class="doc-page">
<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="index.html"><img class="brand-icon" src="images/logo.svg" alt="">ml-with-rattle</a>
{nav}
  </div>
</header>
<div class="doc-layout">
  <aside class="toc">
    <details open>
      <summary>On this page</summary>
      <ul>
{toc}
      </ul>
    </details>
  </aside>
  <main class="doc">
{body}
    <p class="doc-source">This page is generated from <a href="{src_url}">{src}</a> in the repository.</p>
  </main>
</div>
<footer class="footer">
  <p><a href="https://github.com/ZW471/ml-with-rattle/blob/main/LICENSE">Apache 2.0 license</a>, the same as Rattle. Built on <a href="https://github.com/anthropics/rattle">anthropics/rattle</a>. Written with Claude Code.</p>
</footer>
<script>
// Highlight the table-of-contents entry for the section in view.
(function () {{
  var links = document.querySelectorAll('.toc a');
  var map = {{}};
  links.forEach(function (a) {{ map[a.getAttribute('href').slice(1)] = a; }});
  if (!('IntersectionObserver' in window)) return;
  var obs = new IntersectionObserver(function (entries) {{
    entries.forEach(function (e) {{
      if (e.isIntersecting && map[e.target.id]) {{
        links.forEach(function (a) {{ a.classList.remove('active'); }});
        map[e.target.id].classList.add('active');
      }}
    }});
  }}, {{ rootMargin: '0px 0px -75% 0px' }});
  document.querySelectorAll('main h2[id], main h3[id]').forEach(function (h) {{ obs.observe(h); }});
}})();
</script>
</body>
</html>
"""


def inline_site_js(page):
    """Puts the site's script into the page itself, so no page depends on fetching site.js."""
    js = open(os.path.join(ROOT, "docs", "site.js"), encoding="utf-8").read()
    return page.replace('<script src="site.js" defer></script>', "<script>\n" + js + "</script>")


def convert_file(src, dst, rel, current):
    """Writes the page for the markdown file `src` to `dst`. `rel` is src's path from the repository root,
    which resolves its relative links and is named at the foot of the page; `current` is the page the
    top bar marks as current."""
    title, toc, body = convert(open(src, encoding="utf-8").read(), posixpath.dirname(rel))
    toc_html = "\n".join(f'        <li class="toc-h{n}"><a href="#{s}">{re.sub(r"<(?!/?code)[^>]+>", "", t)}</a></li>' for n, s, t in toc if n <= 3)
    page = TEMPLATE.format(title=html.escape(title), toc=toc_html, body=body, src=rel,
        src_url=REPO + rel, url=SITE + os.path.basename(dst),
        nav=nav_html(current))
    with open(dst, "w", encoding="utf-8") as f:
        f.write(inline_site_js(page))


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    rel = sys.argv[3] if len(sys.argv) > 3 else "docs/" + os.path.basename(src)
    current = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(dst)
    convert_file(src, dst, rel, current)
