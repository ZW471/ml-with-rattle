"""Builds the GitHub Pages site in docs/ from the repository's markdown. Run it from anywhere; every path
is taken from the script's own location:

    python3 scripts/site/build_site.py

It reads
  - README.md: the Rattle-versus-PyTorch and kernel benchmark tables, the quick start, the API taste,
    the GPT sample and the BibTeX entry, which build_index.py fills into index.tpl.html, the single-page
    template whose sections become index.html, get-started.html, examples.html and benchmarks.html;
  - proofs.tpl.html, the proofs page's own content;
  - docs/API_ML.md and docs/API_PLOT.md, which md2html.py turns into api-ml.html and api-plot.html;
  - examples/*/README.md, which md2html.py turns into one example-NAME.html each.

Every page gets the shared top bar of nav.py, its code blocks highlighted by highlight.py and docs/site.js
inlined. On a clean checkout the build reproduces the committed pages byte for byte (check with `git status
docs/`); validate.py then checks the pages for unbalanced tags and broken links. Only the Python standard
library is needed.
"""
import html as _html
import os
import re

from build_index import build_index
from highlight import highlight as _highlight
from md2html import EXAMPLES, convert_file, inline_site_js
from nav import nav_html

SITE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SITE))
P = build_index(ROOT)

SITE_URL = "https://zw471.github.io/ml-with-rattle/"  # the published address, for the social-card tags
HEAD = P[:P.index("</head>")]
TOPBAR = P[P.index('<header class="topbar">'):P.index("</header>") + len("</header>")]
HERO_ALL = P[P.index('  <div class="hero">'):P.index('  <section id="taste">')]
# the hero's figure becomes its own section after the API taste
_fig = HERO_ALL.index('    <figure>')
HERO = HERO_ALL[:_fig] + "  </div>\n\n"
SHOWCASE = ('  <section id="showcase">\n    <p class="eyebrow">The headline example</p>\n    <h2>A vision transformer that draws digits</h2>\n'
            + HERO_ALL[_fig:HERO_ALL.rindex('  </div>')] + '  </section>\n\n')
FOOT = P[P.index('<footer class="footer">'):]
SECTIONS = {m.group(1): m.group(0) for m in re.finditer(r'  <section id="([^"]+)">.*?</section>\n', P, flags=re.S)}
assert set(SECTIONS) >= {"taste", "ml-in-rattle", "get-started", "examples", "versus-pytorch", "contributing", "citation"}, SECTIONS.keys()

def topbar(current):
    return re.sub(r'<nav class="topnav".*?</nav>', lambda m: nav_html(current), TOPBAR, flags=re.S)

def head(title, description, name="index.html"):
    """The template's head with this page's title, description and social-card tags."""
    h = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", HEAD, flags=re.S)
    h = re.sub(r'<meta name="description" content="[^"]*">', f'<meta name="description" content="{description}">', h)
    h = re.sub(r'<meta property="og:title" content="[^"]*">', f'<meta property="og:title" content="{title}">', h)
    h = re.sub(r'<meta property="og:description" content="[^"]*">', f'<meta property="og:description" content="{description}">', h)
    url = SITE_URL if name == "index.html" else SITE_URL + name
    return re.sub(r'<meta property="og:url" content="[^"]*">', f'<meta property="og:url" content="{url}">', h)

def relink(body, page):
    """Anchors that pointed into the single page now point at the pages."""
    targets = {"#taste": "index.html#taste", "#get-started": "get-started.html", "#examples": "examples.html",
               "#versus-pytorch": "benchmarks.html", "#contributing": "index.html#contributing", "#citation": "index.html#citation"}
    for anchor, dest in targets.items():
        if page == "index.html" and dest.startswith("index.html"):
            continue
        body = body.replace(f'href="{anchor}"', f'href="{dest}"')
    return body

def page_section(section):
    """A dedicated page's section: its heading becomes the page title."""
    return section.replace("<h2>", '<h1 class="page-title">', 1).replace("</h2>", "</h1>", 1)

EXPLORE = '''  <section id="explore">
    <p class="eyebrow">Go deeper</p>
    <h2>Guides and results</h2>
    <div class="crates explore">
      <a class="crate" href="get-started.html"><h3>Get started</h3><p>Set up a Linux machine with the Rattle compiler and CUDA, read the training loop line by line, and build your first program.</p><span class="more">Read more &rarr;</span></a>
      <a class="crate" href="examples.html"><h3>Examples</h3><p>Seven complete programs: the flow-matching ViT, an MLP classifier, a 2-d autoencoder, a character-level GPT, a graph network over a planted-partition graph, an autograd check and a benchmark, with their figures.</p><span class="more">Read more &rarr;</span></a>
      <a class="crate" href="benchmarks.html"><h3>Benchmarks</h3><p>Every training example measured against its PyTorch twin on one H100: wall time, throughput, peak memory and the final metric.</p><span class="more">Read more &rarr;</span></a>
      <a class="crate" href="proofs.html"><h3>Proofs</h3><p>Why a proved build is a stronger claim than a tested one, what a bug does here and in PyTorch, how to read a verdict, and what is proved and what is not.</p><span class="more">Read more &rarr;</span></a>
    </div>
  </section>

'''

def highlight_all(page):
    """Runs every <pre><code class="language-X"> block that is still plain text through the highlighter."""
    def one(m):
        lang, inner = m.group(1), m.group(2)
        if '<span class="h-' in inner:
            return m.group(0)
        return f'<pre><code class="language-{lang}">' + _highlight(_html.unescape(inner), lang) + "</code></pre>"
    return re.sub(r'<pre><code class="language-([\w-]+)">(.*?)</code></pre>', one, page, flags=re.S)

def write(name, title, description, main_class, parts):
    body = "".join(parts)
    body = relink(body, name)
    body = highlight_all(body)
    doc = head(title, description, name) + "</head>\n<body>\n" + topbar(name) + f'\n\n<main class="{main_class}">\n' + body + "</main>\n\n" + FOOT
    doc = inline_site_js(doc)
    with open(os.path.join(ROOT, "docs", name), "w", encoding="utf-8") as f:
        f.write(doc)
    print(name, len(doc), "bytes")

DESC = "A proved machine-learning library built with Rattle, Anthropic's Rust-like verified-systems language"
write("index.html", "ml-with-rattle: a proved machine-learning library built with Rattle",
      DESC + ": tensors, autograd, layers, plotting and CUDA, with seven examples that train real models on a GPU and are measured against PyTorch on one H100.",
      "wrap", [HERO, SECTIONS["taste"], SHOWCASE, SECTIONS["ml-in-rattle"], EXPLORE, SECTIONS["contributing"], SECTIONS["citation"]])
write("get-started.html", "Get started | ml-with-rattle", "How to set up, run and extend ml-with-rattle, " + DESC[0].lower() + DESC[1:] + ".",
      "wrap page", [page_section(SECTIONS["get-started"])])
write("examples.html", "Examples | ml-with-rattle", "The seven example programs of ml-with-rattle and their figures: a flow-matching ViT, an MLP classifier, a 2-d autoencoder, a character-level GPT, an autograd check and a benchmark.",
      "wrap page", [page_section(SECTIONS["examples"])])
write("proofs.html", "Proofs | ml-with-rattle", "Why ml-with-rattle is proved and not only tested: what a bug does here and in PyTorch, how to read a verdict, and what is proved: the shapes, the CPU kernels, the autograd arena, the derivatives and the chain rule, every kernel's float clause, and the float bound on backward's gradients.",
      "wrap page", [open(os.path.join(SITE, "proofs.tpl.html"), encoding="utf-8").read()])
write("benchmarks.html", "Benchmarks | ml-with-rattle", "ml-with-rattle measured against PyTorch on one H100: wall time, throughput, peak memory and the final metric of every example.",
      "wrap page", [page_section(SECTIONS["versus-pytorch"])])

# The reference pages and one page per example, from their markdown.
for md, out in (("docs/API_ML.md", "api-ml.html"), ("docs/API_PLOT.md", "api-plot.html")):
    convert_file(os.path.join(ROOT, md), os.path.join(ROOT, "docs", out), md, out)
    print(out)
for e in EXAMPLES:
    convert_file(os.path.join(ROOT, "examples", e, "README.md"), os.path.join(ROOT, "docs", f"example-{e}.html"), f"examples/{e}/README.md", "examples.html")
    print(f"example-{e}.html")
