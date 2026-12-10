"""Render the manuscript: every number in the text is read from results/key_numbers.json.

paper/src/*.tex contain placeholders of the form <<key:format>>, e.g. <<data|n_macro:.0f>>.
`render()` substitutes them and writes paper/main.tex; `compile_pdf()` runs LaTeX if
it is installed. A missing key raises an error, so the text can never silently drift
from the code's output.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess

from . import config as C

SRC = C.ROOT / "paper" / "src"
OUT = C.ROOT / "paper" / "main.tex"
PAT = re.compile(r"<<([^<>]+?)(?::([^<>:]+))?>>")  # <<key[*scale][:format[%abs]]>>


def _sub(text: str, key: dict) -> str:
    def repl(m):
        k, f = m.group(1), m.group(2) or ".1f"
        scale = 1.0
        ms = re.match(r"(.*)\*(\d+(?:\.\d+)?)$", k)  # <<key*100:.0f>> rescales (e.g. to per cent)
        if ms:
            k, scale = ms.group(1), float(ms.group(2))
        if k not in key:
            raise KeyError(f"number '{k}' used in the manuscript is not produced by the code")
        v = key[k]
        if v is None:
            return "--"
        v = v * scale
        if f.endswith("%abs"):
            v, f = abs(v), f[:-4]
        s = format(v, f)
        return s.replace("-", "$-$", 1) if s.startswith("-") else s

    return PAT.sub(repl, text)


def word_count(tex: str) -> int:
    """Approximate word count of the main text (between the WORDCOUNT markers)."""
    a, b = tex.find("%%WORDCOUNT-START"), tex.find("%%WORDCOUNT-END")
    t = tex[a:b]
    for env in ("figure", "table", "equation", "tabular", "threeparttable"):
        t = re.sub(r"\\begin\{" + env + r"\*?\}.*?\\end\{" + env + r"\*?\}", " ", t, flags=re.S)
    t = re.sub(r"(?m)(?<!\\)%.*$", " ", t)  # comments, but not escaped \\%
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\(cite[tp]?|ref|label|eqref)\*?(\[[^\]]*\])*\{[^}]*\}", " X ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = re.sub(r"[{}\[\]~]", " ", t)
    return len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])


def render() -> str:
    key = json.loads((C.RESULTS / "key_numbers.json").read_text())
    order = (SRC / "order.txt").read_text().split()
    body = "\n".join((SRC / f).read_text() for f in order)
    body = body.replace("<<ABSTRACT>>", (SRC / "abstract.tex").read_text().strip())
    body = _sub(body.replace("<<WORDCOUNT>>", "@@WC@@"), key)
    n = word_count(body)
    key["wordcount_main_text"] = n
    (C.RESULTS / "key_numbers.json").write_text(json.dumps(key, indent=1, sort_keys=True))
    OUT.write_text(body.replace("@@WC@@", f"{n:,}"))
    print(f"manuscript rendered: {n} words in the main text")
    return str(OUT)


def compile_pdf() -> bool:
    if not shutil.which("pdflatex"):
        print("pdflatex not found: paper/main.tex written, PDF not compiled")
        return False
    cwd = C.ROOT / "paper"
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("compiled", cwd / "main.pdf")
    return True
