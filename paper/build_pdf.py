# Converts a paper starter's PAPER.md into a two-column ICML 2026 LaTeX paper and compiles it.
# Usage: python3 md2icml.py /abs/paper-folder
# Output: <folder>/PAPER.pdf (the paper, arXiv / ICML preprint format), <folder>/paper-conf/main-icml.tex,
# and <folder>/paper-conf/arxiv-source.tar.gz (tex + style + figures, ready to upload to arXiv).
# The PDF is the paper. There is no HTML paper, no disclaimer line, no one-sentence box, no 'In simple words'.
# Figure 1 (the first figure in the body) is placed full width at the bottom of page 1.
# A small grey line at the top of every page names the repo: "Paper starter · github.com/vukrosic/<repo>".
# The repo name comes from paper-conf/repo-name.txt if it exists, else from the folder name
# (<topic>-starter -> <topic>-conf-starter, with the two renames in REPO_NAMES below).
# Plain-text exponents such as x^0.65, D^-1/2 or e^(0.36u) are typeset as superscripts.
import os, re, shutil, subprocess, sys

folder = os.path.abspath(sys.argv[1])
REPO_NAMES = {"wsd-decay-share-starter": "wsd-decay-conf-starter", "muon-depth-transfer-starter": "muon-depth-conf-starter"}
_name = os.path.basename(folder)
_rn = os.path.join(folder, "paper-conf", "repo-name.txt")
if os.path.exists(_rn):
    REPO = open(_rn).read().strip()
elif _name in REPO_NAMES:
    REPO = REPO_NAMES[_name]
elif _name.endswith("-starter") and not _name.startswith("icml-paper-starter"):
    REPO = _name[:-len("-starter")] + "-conf-starter"
else:
    REPO = ""
HEADER = "Paper starter" + (" \\textperiodcentered{} github.com/vukrosic/" + REPO.replace("_", "\\_") if REPO else "")
FIG1 = []
STY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style")
out = os.path.join(folder, "paper-conf")
os.makedirs(out, exist_ok=True)
for f in ["icml2026.sty", "icml2026.bst", "fancyhdr.sty", "algorithm.sty", "algorithmic.sty"]:
    shutil.copy(os.path.join(STY, f), out)

md = open(os.path.join(folder, "PAPER.md")).read()
md = re.sub(r"<div class=\"top\">.*?</div>", "", md, flags=re.S)
md = re.sub(r"<p class=\"au\">.*?</p>", "", md, flags=re.S)
lines = md.split("\n")

UNI = {"−": "$-$", "×": "$\\times$", "≥": "$\\geq$", "≤": "$\\leq$", "→": "$\\to$", "≈": "$\\approx$",
       "·": "$\\cdot$", "±": "$\\pm$", "√": "$\\surd$", "α": "$\\alpha$", "β": "$\\beta$", "λ": "$\\lambda$",
       "η": "$\\eta$", "σ": "$\\sigma$", "μ": "$\\mu$", "τ": "$\\tau$", "θ": "$\\theta$", "Δ": "$\\Delta$",
       "ε": "$\\epsilon$", "γ": "$\\gamma$", "ρ": "$\\rho$", "∞": "$\\infty$", "≠": "$\\neq$", "’": "'",
       "‘": "`", "–": "--", "—": "---", "…": "\\ldots{}", "é": "\\'e", "ć": "\\'c", "ö": "\\\"o", "ü": "\\\"u",
       "²": "$^2$", "³": "$^3$", "½": "1/2", "✓": "yes", "✗": "no", "°": "$^\\circ$", "∈": "$\\in$", "Σ": "$\\Sigma$", "π": "$\\pi$", "φ": "$\\phi$", "ω": "$\\omega$", "δ": "$\\delta$", "∑": "$\\sum$", "⊙": "$\\odot$", "≫": "$\\gg$", "≪": "$\\ll$", "∝": "$\\propto$", "‖": "$\\Vert$", "ᵀ": "$^T$", "₀": "$_0$", "₁": "$_1$", "₂": "$_2$", "✔": "yes", ">": "\\textgreater{}", "<": "\\textless{}", "|": "\\textbar{}"}

def inline(s):
    s = re.sub(r"<br\s*/?>", " ", s)
    s = re.sub(r"</?(em|i)>", "*", s)
    s = re.sub(r"</?(strong|b)>", "**", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    codes = []
    def keep(m):
        codes.append(m.group(1)); return f"\x00{len(codes)-1}\x00"
    s = re.sub(r"`([^`]+)`", keep, s)
    maths = []
    def keepm(m):
        maths.append(m.group(0)); return f"\x01{len(maths)-1}\x01"
    s = re.sub(r"\$[^$\n]+\$", keepm, s)
    # plain-text exponents -> superscripts: D^-1/2, B^0.41, L^b, L^(0.30 ± 0.04), e^(0.36u), x^−α
    def sup(m):
        e = m.group(1)
        if e.startswith("("): e = e[1:-1]
        e = e.replace("−", "-").replace("±", "\\pm ").replace("·", "\\cdot ").replace("×", "\\times ")
        for g, n in GREEK.items(): e = e.replace(g, "\\" + n + " ")
        maths.append("$^{" + e.strip() + "}$"); return f"\x01{len(maths)-1}\x01"
    s = re.sub(r"\^(\([^()\n]{1,30}\)|[-−]?(?:\d+(?:\.\d+)?(?:/\d+)?|[A-Za-z]|[α-ωΑ-Ω])(?:/\d+)?)", sup, s)
    def sim(m):
        maths.append("$\\sim$"); return f"\x01{len(maths)-1}\x01"
    s = re.sub(r"~(?=\d)", sim, s)
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in [("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("$", "\\$")]:
        s = s.replace(a, b)
    s = s.replace("\\textbackslash\\{\\}", "\\textbackslash{}").replace("\\textasciitilde\\{\\}", "\\textasciitilde{}").replace("\\textasciicircum\\{\\}", "\\textasciicircum{}")
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    for a, b in UNI.items():
        s = s.replace(a, b)
    # combining hat (U+0302), e.g. "π̂" -> $\hat{\pi}$, "x̂" -> $\hat{x}$
    s = re.sub("\\$(\\\\[A-Za-z]+)\\$̂", lambda m: "$\\hat{" + m.group(1) + "}$", s)
    s = re.sub("([A-Za-z])̂", lambda m: "$\\hat{" + m.group(1) + "}$", s)
    s = re.sub(r"(\d)-(\d)", r"\1--\2", s)
    def putc(m):
        c = codes[int(m.group(1))]
        for a, b in [("\\", "\\textbackslash{}"), ("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}")]:
            c = c.replace(a, b) if a != "\\" else c.replace(a, b)
        c = c.replace("/", "/\\allowbreak{}")  # let long paths wrap at slashes
        return "\\texttt{" + c + "}"
    s = re.sub(r"\x00(\d+)\x00", putc, s)
    s = re.sub(r"\x01(\d+)\x01", lambda m: maths[int(m.group(1))], s)
    return s.strip()

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "η": "eta", "θ": "theta", "λ": "lambda",
         "μ": "mu", "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "ω": "omega", "π": "pi", "Δ": "Delta", "Σ": "Sigma"}

def svg_size(p):
    t = open(p).read(2000)
    m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', t)
    return (float(m.group(1)), float(m.group(2))) if m else (460, 300)

def figure(path, cap, n, frac=None):
    src = os.path.join(folder, path)
    base = os.path.splitext(os.path.basename(path))[0]
    if path.endswith(".svg"):
        dst = os.path.join(out, base + ".pdf")
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", dst, src], check=True)
        w, h = svg_size(src)
    else:
        dst = os.path.join(out, os.path.basename(path)); shutil.copy(src, dst)
        from PIL import Image; w, h = Image.open(src).size
    wide = w > 500 or (w >= 450 and w / h > 1.9)
    env = "figure*" if wide else "figure"
    width = "0.85\\textwidth" if wide else "\\columnwidth,height=0.42\\textheight,keepaspectratio"
    if frac:  # optional hint after the image: {width=0.6} = 0.6 of the page width ({width=col} = one column)
        env, width = ("figure", "\\columnwidth") if frac == "col" else ("figure*", frac + "\\textwidth")
    cap = re.sub(r"^(Figure|Fig\.)\s*\d+[.:]\s*", "", cap)
    if n == 1 and section != "app":  # Figure 1: full width at the bottom of page 1 (see \pageonebottomfigure)
        FIG1.extend(["\\centering", f"\\includegraphics[width=0.92\\textwidth,height=0.34\\textheight,keepaspectratio]{{{os.path.basename(dst)}}}",
                     f"\\caption{{{inline(cap)}}}", f"\\label{{fig:{n}}}"])
        return []
    return [f"\\begin{{{env}}}[t]", "\\centering", f"\\includegraphics[width={width}]{{{os.path.basename(dst)}}}",
            f"\\caption{{{inline(cap)}}}", f"\\label{{fig:{n}}}", f"\\end{{{env}}}", ""]

def table(rows, cap):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[2:]]
    ncol = len(head)
    maxlen = [max(len(r[i]) if i < len(r) else 0 for r in cells) for i in range(ncol)]
    total = sum(maxlen)
    wide = ncol > 4 or total > 90
    spec = "".join("X" if m > 18 else "l" for m in maxlen)
    if "X" not in spec:
        spec = spec  # all short
    env = "table*" if wide else "table"
    width = "\\textwidth" if wide else "\\columnwidth"
    o = [f"\\begin{{{env}}}[t]", "\\centering", "\\small" if wide else "\\footnotesize"]
    if cap:
        o.append(f"\\caption{{{inline(cap)}}}")
    o.append(f"\\begin{{tabularx}}{{{width}}}{{{spec}}}" if "X" in spec else f"\\begin{{tabular}}{{{spec}}}")
    o += ["\\toprule", " & ".join("\\textbf{" + inline(c) + "}" for c in head) + " \\\\", "\\midrule"]
    for r in body:
        r = r + [""] * (ncol - len(r))
        o.append(" & ".join(inline(c) for c in r[:ncol]) + " \\\\")
    o += ["\\bottomrule", "\\end{tabularx}" if "X" in spec else "\\end{tabular}", f"\\end{{{env}}}", ""]
    return o

def apptable(rows, cap):
    # appendix tables: one-column page, longtable so long tables break across pages, no floating
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, bod = cells[0], cells[2:]
    ncol = len(head)
    maxlen = [max(len(r[i]) if i < len(r) else 0 for r in cells) for i in range(ncol)]
    size = "\\footnotesize" if ncol <= 6 else ("\\scriptsize" if ncol <= 10 else "\\tiny")
    spec = "".join("p{3.4cm}" if m > 30 else "l" for m in maxlen)
    o = ["{" + size + "\\setlength{\\tabcolsep}{" + ("5pt" if ncol <= 8 else "3pt") + "}",
         f"\\begin{{longtable}}{{{spec}}}"]
    if cap:
        o.append(f"\\caption{{{inline(cap)}}}\\\\")
    o += ["\\toprule", " & ".join("\\textbf{" + inline(c) + "}" for c in head) + " \\\\", "\\midrule", "\\endhead"]
    for r in bod:
        r = r + [""] * (ncol - len(r))
        o.append(" & ".join(inline(c) for c in r[:ncol]) + " \\\\")
    o += ["\\bottomrule", "\\end{longtable}}", ""]
    return o

title = next(l[2:].strip() for l in lines if l.startswith("# "))
SKIP = ("title check", "code")
body, abstract, refs, appendix = [], [], [], []
cur = body
section = None
i = 0
figno = 0
lastpara = ""
in_list = False
para = []

def flush():
    global para, lastpara
    if para and cur is refs:  # paragraph-style references: keep raw text, the bib loop inlines it once
        refs.append(" ".join(para)); para = []; return
    if para:
        txt = inline(" ".join(para))
        lastpara = " ".join(para)
        cur.extend([txt, ""])
        para = []

def endlist():
    global in_list
    if in_list:
        cur.append("\\end{" + in_list + "}"); cur.append(""); in_list = False

DMATH = {}
dm = os.path.join(out, "display-math.txt")
if os.path.exists(dm):
    for row in open(dm).read().split("\n"):
        if "|||" in row:
            a, b = row.split("|||", 1); DMATH[a.strip()] = b.strip()
while i < len(lines):
    l = lines[i]
    s = l.strip()
    if s in DMATH:
        flush(); endlist(); cur.extend(["\\begin{equation*}", DMATH[s], "\\end{equation*}", ""]); i += 1; continue
    hit = next((k for k in DMATH if k and k in s), None)
    if hit:
        pre, post = s.split(hit, 1)
        if pre.strip(): para.append(pre.rstrip().rstrip(":") + ":")
        flush(); endlist(); cur.extend(["\\begin{equation*}", DMATH[hit], "\\end{equation*}", ""])
        if post.strip(".").strip(): para.append(post.strip())
        i += 1; continue
    if s.startswith("```"):
        flush(); endlist()
        code = []; i += 1
        while i < len(lines) and not lines[i].strip().startswith("```"):
            code.append(lines[i]); i += 1
        i += 1
        wmax = max([len(c) for c in code] + [0])
        if section == "app":  # appendix code (e.g. run commands) stays in the text flow, not a floating figure
            sz = "\\small" if wmax <= 85 else "\\footnotesize" if wmax <= 95 else "\\scriptsize"
            cur.extend(["% wide-code" if wmax > 45 else "", "{" + sz, "\\begin{verbatim}"] + code + ["\\end{verbatim}", "}", ""])
            continue
        cur.extend(["\\begin{figure*}[t]", "\\small" if wmax <= 85 else "\\footnotesize" if wmax <= 95 else "\\scriptsize", "\\begin{verbatim}"] + code + ["\\end{verbatim}",
                    "\\vspace{-6pt}\\caption{PyTorch code for the method.}", "\\end{figure*}", ""])
        continue
    if s.startswith("# ") or section is None and not s.startswith("## "):
        i += 1; continue
    if s.startswith("## "):
        flush(); endlist()
        h = re.sub(r"^\d+\.\s*", "", s[3:].strip())
        hl = h.lower()
        if hl == "abstract":
            section = "abstract"; cur = abstract
        elif hl == "references":
            section = "refs"; cur = refs
        elif hl.startswith("appendix") or any(hl.startswith(k) for k in SKIP):
            section = "skip" if any(k in hl for k in SKIP) else "app"
            cur = appendix if section == "app" else []
            if section == "app":
                cur.append("\\section{" + inline(re.sub(r"^Appendix [A-Z]\.\s*", "", h)) + "}")
        else:
            section = "body"; cur = body
            cur.append("\\section{" + inline(re.sub(r"^\d+\.?\s+", "", h)) + "}")
        i += 1; continue
    if s.startswith("### "):
        flush(); endlist(); cur.append("\\subsection{" + inline(re.sub(r"^\d+(\.\d+)*\.?\s+", "", s[4:])) + "}"); i += 1; continue
    m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)(?:\{width=([\d.]+|col)\})?", s)
    if m:
        flush(); endlist()
        alt = m.group(1).strip()
        cap = "" if re.fullmatch(r"(Figure|Fig\.?)\s*\d*", alt) else alt
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and lines[j].strip().startswith("<p class=\"cap\">"):
            cap = re.sub(r"<[^>]+>", "", lines[j].strip()); i = j
        elif j < len(lines) and re.match(r"^[*_](Figure|Fig\.)\s*\d+", lines[j].strip()):
            cap = lines[j].strip().strip("*_").strip(); i = j
        elif j < len(lines) and re.match(r"\*\*(Figure|Fig\.)\s*\d+\.?\*\*", lines[j].strip()):
            capl = []  # a following paragraph that starts with **Figure N.** is the caption
            while j < len(lines) and lines[j].strip():
                capl.append(lines[j].strip()); j += 1
            cap = re.sub(r"^\*\*(Figure|Fig\.)\s*\d+\.?\*\*\s*", "", " ".join(capl)); i = j - 1
        figno += 1
        (body if section != "app" else appendix).extend(figure(m.group(2), cap, figno, m.group(3)))
        i += 1; continue
    if s.startswith("|"):
        flush(); endlist()
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            rows.append(lines[i]); i += 1
        cap = lastpara.strip() if lastpara.strip().endswith(":") and len(lastpara) < 260 else ""
        if re.match(r"\*\*Table\s*\d+\.?\*\*", lastpara.strip()) and len(lastpara) < 400:
            cap = re.sub(r"^\*\*Table\s*\d+\.?\*\*\s*", "", lastpara.strip()).rstrip(".") + ":"
        capafter = False
        j = i
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and lines[j].strip().startswith("<p class=\"cap\">"):
            cap = re.sub(r"<[^>]+>", "", lines[j].strip()); i = j + 1; capafter = True
            cap = re.sub(r"^Table\s*\d+[.:]\s*", "", cap).rstrip(".") + ":"
        if cap and not capafter and cur and cur[-2:] and cur[-2] == inline(lastpara):
            cur.pop(); cur.pop()
        cap = cap.rstrip(":") + "." if cap else ""
        if section == "refs":
            continue
        cur.extend(apptable(rows, cap) if section == "app" else table(rows, cap)); lastpara = ""
        continue
    if re.match(r"^[-*] ", s) or re.match(r"^\d+\. ", s) and section != "refs":
        flush()
        if section == "refs":
            refs.append(s[2:]); i += 1; continue
        kind = "itemize" if s[0] in "-*" else "enumerate"
        if in_list and in_list != kind:
            endlist()
        if not in_list:
            cur.append("\\begin{" + kind + "}"); in_list = kind
        cur.append("\\item " + inline(re.sub(r"^([-*]|\d+\.) ", "", s))); i += 1; continue
    if not s:
        flush(); endlist(); i += 1; continue
    if s.startswith("<p class=\"cap\">"):
        i += 1; continue
    para.append(s); i += 1
flush(); endlist()

short = title.split(":")[0].strip()
rt = os.path.join(out, "running-title.txt")  # optional override of the page-header title
if os.path.exists(rt):
    short = open(rt).read().strip()
elif len(short) > 60:
    short = short[:60].rsplit(" ", 1)[0] + "..."
absl = [x for x in abstract if x and not x.startswith("\\end")]
bib = ["\\begin{thebibliography}{99}\\setlength{\\itemsep}{1pt}"]
for k, r in enumerate(refs):
    au = re.split(r"\.\s", r, 1)[0][:40]; yr = (re.findall(r"(19|20)(\d\d)", r) or [("", "")])[-1]
    bib.append(f"\\bibitem[{inline(au)}({''.join(yr)})]{{r{k}}} {inline(r)}")
bib.append("\\end{thebibliography}")
if not refs: bib = []
tex = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{longtable}
\usepackage{hyperref}
\newcommand{\theHalgorithm}{\arabic{algorithm}}
\usepackage[preprint]{icml2026}
\usepackage{amsmath,amssymb}
\usepackage[capitalize,noabbrev]{cleveref}
\renewcommand{\tabularxcolumn}[1]{>{\raggedright\arraybackslash}p{#1}}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.6}\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}\renewcommand{\dbltopfraction}{0.9}\renewcommand{\dblfloatpagefraction}{0.75}
\setcounter{topnumber}{3}\setcounter{dbltopnumber}{2}\setcounter{totalnumber}{5}
\usepackage{stfloats}
\usepackage{xcolor}
\usepackage{eso-pic}
\AddToShipoutPictureFG{\AtPageUpperLeft{\put(\LenToUnit{0.5\paperwidth},\LenToUnit{-0.42in}){\makebox[0pt][c]{\fontsize{8}{9}\selectfont\color[gray]{0.55}""" + HEADER + r"""}}}}
\fancyhead[C]{}\renewcommand{\headrulewidth}{0pt}
\icmltitlerunning{""" + inline(short) + r"""}
% Put a full-width figure at the bottom of the current (first) page: same mechanics as \twocolumn[...]'s
% top box, but the box goes into stfloats' double-column bottom list.
\makeatletter
\newcommand{\pageonebottomfigure}[1]{%
  \@next\@currbox\@freelist{}{}%
  \global\setbox\@currbox\color@vbox\normalcolor
    \vbox{\hsize\textwidth\@parboxrestore\col@number\@ne\def\@captype{figure}#1}\color@endbox
  \global\count\@currbox\tw@
  \@tempdima-\ht\@currbox\advance\@tempdima-\dbltextfloatsep
  \global\advance\@colht\@tempdima
  \global\@dblbotnum\m@ne
  \@cons\@dblbotlist\@currbox
  \global\vsize\@colht\global\@colroom\@colht}
\makeatother
\begin{document}
\twocolumn[
  \icmltitle{""" + inline(title) + r"""}
  \begin{icmlauthorlist}
    \icmlauthor{Paper starter with environment, code, experiments and direction by Vuk Rosi\'c}{ars}
  \end{icmlauthorlist}
  \icmlaffiliation{ars}{Independent researcher}
  \icmlcorrespondingauthor{Vuk Rosi\'c}{vukrosic1@gmail.com, Discord: jensen404}
  \vskip 0.3in
]
\thispagestyle{empty}
""" + ("\\pageonebottomfigure{" + "\n".join(FIG1) + "}\n" if FIG1 else "") + r"""\printAffiliationsAndNotice{}
\begin{abstract}
""" + " ".join(absl) + r"""
\end{abstract}
""" + "\n".join(body) + "\n" + "\n".join(bib) + "\n\\appendix\n" + ("\\onecolumn\n" if any("begin{figure" in x or "begin{longtable" in x or x == "% wide-code" for x in appendix) else "") + "\n".join(appendix) + "\n\\end{document}\n"
open(os.path.join(out, "main-icml.tex"), "w").write(tex)
r = subprocess.run(["nice", "-n", "20", "latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main-icml.tex"],
                   cwd=out, capture_output=True, text=True)
log = open(os.path.join(out, "main-icml.log")).read() if os.path.exists(os.path.join(out, "main-icml.log")) else ""
errs = [l for l in log.split("\n") if l.startswith("!")]
print("pdf:", os.path.join(out, "main-icml.pdf"), "ok" if r.returncode == 0 else "FAILED", errs[:5])
print("overfull:", len(re.findall(r"Overfull \\hbox \((\d+\.\d+)pt", log)))

if r.returncode == 0:
    import tarfile
    shutil.copy(os.path.join(out, "main-icml.pdf"), os.path.join(folder, "PAPER.pdf"))
    keep = [f for f in sorted(os.listdir(out)) if f.endswith((".tex", ".sty", ".bst", ".png", ".pdf", ".jpg")) and f != "main-icml.pdf"]
    with tarfile.open(os.path.join(out, "arxiv-source.tar.gz"), "w:gz") as t:
        for f in keep:
            t.add(os.path.join(out, f), arcname=f)
    print("paper:", os.path.join(folder, "PAPER.pdf"), "| arxiv source:", len(keep), "files")
