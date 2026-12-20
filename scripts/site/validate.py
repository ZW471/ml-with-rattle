"""Checks the generated pages in docs/: tags close in order, every local link and image exists, every
same-page anchor is defined, and no link leaves for a site other than GitHub or bazel.build.

    python3 scripts/site/validate.py [PAGE.html ...]     # by default every page build_site.py writes

Prints one line per page and exits with status 1 if any page has a problem."""
import os
import re
import sys
from html.parser import HTMLParser

from md2html import EXAMPLES

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs")
VOID = {"meta", "link", "img", "br", "hr", "input", "source", "wbr"}
PAGES = (["index.html", "get-started.html", "examples.html", "benchmarks.html", "proofs.html", "api-ml.html", "api-plot.html"]
         + [f"example-{e}.html" for e in EXAMPLES])


class Page(HTMLParser):
    """Collects the ids, the link and image targets, and the tag nesting errors of one page."""
    def __init__(self):
        super().__init__()
        self.stack, self.err, self.refs, self.ids = [], [], [], set()

    def handle_starttag(self, t, a):
        a = dict(a)
        if "id" in a:
            self.ids.add(a["id"])
        for k in ("src", "href"):
            if k in a:
                self.refs.append(a[k])
        if t not in VOID:
            self.stack.append((t, self.getpos()))

    def handle_endtag(self, t):
        if not self.stack or self.stack[-1][0] != t:
            self.err.append(f"mismatch </{t}> at {self.getpos()} stack top {self.stack[-1] if self.stack else None}")
        else:
            self.stack.pop()


def check(name):
    """Prints what is wrong with the page `name` in docs/ and says whether nothing is."""
    p = Page()
    p.feed(open(os.path.join(DOCS, name), encoding="utf-8").read())
    p.close()
    bad = []
    for r in p.refs:
        if re.match(r"^(https?:|mailto:)", r):
            if r.startswith("http") and "github.com" not in r and "bazel.build" not in r:
                bad.append("external? " + r)
            continue
        path, _, frag = r.partition("#")
        if path and not os.path.exists(os.path.join(DOCS, path)):
            bad.append("missing " + r)
        if frag and not path and frag not in p.ids:
            bad.append("bad anchor " + r)
    print(name, "unclosed:", p.stack, "errors:", p.err, "bad refs:", bad, "refs:", len(p.refs))
    return not (p.stack or p.err or bad)


if __name__ == "__main__":
    results = [check(name) for name in (sys.argv[1:] or PAGES)]
    sys.exit(0 if all(results) else 1)
