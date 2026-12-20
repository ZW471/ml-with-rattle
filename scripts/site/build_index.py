"""Fills index.tpl.html, the single-page template of the site, from README.md: the Rattle-versus-PyTorch
table and the kernel benchmark table, the GPT sample, the quick start, the BibTeX entry and the API
taste, each highlighted where it is code. build_site.py splits the result into the site's pages."""
import html
import os
import re

from highlight import highlight
from nav import MARK

SITE = os.path.dirname(os.path.abspath(__file__))


def table_after(readme, marker):
    """The header row and the body rows of the first markdown table after `marker` in the README."""
    lines = readme[readme.index(marker):].split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("|"))
    rows = []
    while lines[i].startswith("|"):
        rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return rows[0], rows[2:]


def cell(t):
    """A table cell: HTML-escaped, with `code` spans."""
    t = html.escape(t, quote=False)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", t)


def grouped_table(head, rows):
    """The comparison table: one tbody per example, its name spanning the rows, the Rattle rows marked."""
    out = ['<div class="table-wrap"><table class="groups">',
           "<thead><tr>" + "".join(f"<th>{cell(h)}</th>" for h in head) + "</tr></thead>"]
    groups = []
    for r in rows:
        if not groups or groups[-1][0][0] != r[0]:
            groups.append([])
        groups[-1].append(r)
    for g in groups:
        out.append("<tbody>")
        for j, r in enumerate(g):
            cls = ' class="rattle"' if r[1] == "Rattle" else ""
            tds = []
            for k, c in enumerate(r):
                if k == 0:
                    if j == 0:
                        tds.append(f'<td rowspan="{len(g)}" class="group">{cell(c)}</td>')
                    continue
                tds.append(('<td class="num">' if k >= 2 else '<td>') + cell(c) + '</td>')
            out.append(f"<tr{cls}>" + "".join(tds) + "</tr>")
        out.append("</tbody>")
    out.append("</table></div>")
    return "\n".join(out)


def plain_table(head, rows):
    """The kernel benchmark table: every column after the first is numeric."""
    out = ['<div class="table-wrap"><table>',
           "<thead><tr>" + "".join(f"<th>{cell(h)}</th>" for h in head) + "</tr></thead>", "<tbody>"]
    for r in rows:
        out.append("<tr>" + "".join(('<td class="num">' if k else '<td>') + cell(c) + '</td>' for k, c in enumerate(r)) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def block(readme, start, lang):
    """The first fenced code block of language `lang` (any, if empty) after the text `start`, highlighted."""
    s = readme.index("```" + lang, readme.index(start))
    s = readme.index("\n", s) + 1
    e = readme.index("\n```", s)
    return highlight(readme[s:e], lang or "")


def build_index(root):
    """The filled template as one string, for the repository at `root`."""
    readme = open(os.path.join(root, "README.md"), encoding="utf-8").read()
    t1 = grouped_table(*table_after(readme, "| Example | Implementation |"))
    t2 = plain_table(*table_after(readme, "| Benchmark | Rattle CPU |"))
    tpl = open(os.path.join(SITE, "index.tpl.html"), encoding="utf-8").read()
    return (tpl.replace("{{T1}}", t1).replace("{{T2}}", t2)
            .replace("{{GPT}}", block(readme, "After 3,000 steps the GPT", ""))
            .replace("{{QUICK}}", block(readme, "3. Build, test, convert and train", "bash"))
            .replace("{{BIB}}", block(readme, "## Citation", "bibtex"))
            .replace("{{API}}", block(readme, "## A taste of the API", "rust"))
            .replace("{{GH_MARK}}", MARK))
