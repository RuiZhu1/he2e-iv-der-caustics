#!/usr/bin/env python3
"""
Deterministic Physical Review Letters (PRL) & Supplemental Material Quality Gate
for Project 4 (Two-Electron DER Quantum-Orbit Caustics).

Checks:
  1. Clean pdflatex + bibtex compilation of paper/main.tex -> paper/main.pdf
     and paper/supplemental.tex -> paper/supplemental.pdf
     (0 LaTeX errors, 0 BibTeX errors, 0 undefined refs/citations, 0 Overfull \\hbox > 1 pt).
  2. Real APS PRL word-equivalent budget <= 3,750 words via texcount + exact
     equation / figure (from actual PDF aspect ratio) / table equivalents.
  3. Strict monotonic citation order:
     - Main Text: Fig. 1 -> 2 -> 3 -> 4, subpanels (a) -> (b) -> (c) -> (d), Table I -> II.
     - Supplemental Material: Fig. S1 -> S2 -> ..., subpanels, Table S1 -> S2 -> ....
  4. Zero forbidden code / CLI / slop / software / Lean / raw-filename tokens.
  5. Zero dangling trailing 'x' / '\\times' / '×' multiplier suffixes.
  6. Exact figure freshness, 0.00 pt panel-letter alignment, zero subplot titles,
     zero legend overhang / clipping, and print-legible font thresholds on actual
     compiled PDF pages.
  7. BibTeX integrity: every cited key exists in paper/refs.bib, matches
     legacy_code/p1_refs.bib where copied, and flags every external / unverified
     key for @prl-referee & FINAL_CHECKLIST.md.
  8. DATA AVAILABILITY & zero GitHub URLs check.
  9. Optional page rendering via pdftoppm for mandatory visual inspection.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/verify_prl_quality.py
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/verify_prl_quality.py --no-compile
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/verify_prl_quality.py --render-dir /path/to/pngs
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
LEGACY = ROOT / "legacy_code"
MAIN_TEX = PAPER / "main.tex"
SM_TEX = PAPER / "supplemental.tex"
BIB_FILE = PAPER / "refs.bib"
P1_BIB_FILE = LEGACY / "p1_refs.bib"
MAIN_PDF = PAPER / "main.pdf"
SM_PDF = PAPER / "supplemental.pdf"
MAIN_LOG = PAPER / "main.log"
SM_LOG = PAPER / "supplemental.log"
MAIN_BLG = PAPER / "main.blg"
SM_BLG = PAPER / "supplemental.blg"
FIG_SCRIPT = PAPER / "scripts" / "make_prl_figures.py"
LEAN_FILE = ROOT / "formal" / "CausticProofs.lean"

PASSED = 0
FAILED = 0
WARNINGS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
        return True
    FAILED += 1
    print(f"  [FAIL] {name}" + (f" -- {detail}" if detail else ""))
    return False


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def compile_latex_doc(stem: str) -> tuple[bool, str]:
    """Run clean pdflatex -> bibtex -> pdflatex -> pdflatex in paper/."""
    env = os.environ.copy()
    cmds = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
        ["bibtex", stem],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
    ]
    for idx, cmd in enumerate(cmds):
        proc = subprocess.run(
            cmd,
            cwd=str(PAPER),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        # bibtex exits 2 if there are no \citation commands (e.g. SM with no bib? unlikely, still check)
        if proc.returncode != 0:
            if cmd[0] == "bibtex" and "I found no \\citation commands" in proc.stdout:
                continue
            tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-15:]
            return False, f"step {idx+1} ({' '.join(cmd)}) exited {proc.returncode}: " + " | ".join(tail)
    return True, "pdflatex+bibtex x3 clean"


def parse_pdf_size_pt(pdf_path: Path) -> tuple[float, float]:
    out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts", out)
    if not m:
        raise RuntimeError(f"Could not parse Page size from pdfinfo for {pdf_path}")
    return float(m.group(1)), float(m.group(2))


def parse_pdf_pages(pdf_path: Path) -> int:
    out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Pages:\s*(\d+)", out)
    return int(m.group(1)) if m else 0


def extract_body(tex: str, is_main: bool) -> str:
    if r"\maketitle" in tex:
        body = tex.split(r"\maketitle", 1)[1]
    elif r"\begin{document}" in tex:
        body = tex.split(r"\begin{document}", 1)[1]
    else:
        body = tex
    # Stop before acknowledgments / data availability / bibliography / end{document}
    if is_main:
        for marker in [r"\begin{acknowledgments}", r"\acknowledgments", r"\bibliography{", r"\end{document}"]:
            if marker in body:
                body = body.split(marker, 1)[0]
                break
    else:
        for marker in [r"\bibliography{", r"\end{document}"]:
            if marker in body:
                body = body.split(marker, 1)[0]
                break
    return body


def strip_floats(body: str) -> str:
    return re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", body, flags=re.S)


def extract_floats(tex: str, kind: str) -> list[dict]:
    """Extract ordered figures or tables with env name, label, and included graphic info."""
    pat = rf"\\begin\{{({kind}\*?)\}}(.*?)\\end\{{\1\}}"
    items = []
    for m in re.finditer(pat, tex, flags=re.S):
        env = m.group(1)
        blk = m.group(2)
        lbl_m = re.search(r"\\label\{([^}]+)\}", blk)
        label = lbl_m.group(1) if lbl_m else ""
        graphics = []
        for gm in re.finditer(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]+)\}", blk):
            opts = gm.group(1) or ""
            gpath = gm.group(2).strip()
            graphics.append({"opts": opts, "path": gpath})
        items.append({"env": env, "label": label, "block": blk, "graphics": graphics})
    return items


def resolve_graphic_path(gpath: str) -> Path:
    p = PAPER / gpath
    if p.exists():
        return p
    if not p.suffix:
        for ext in (".pdf", ".eps", ".png"):
            cand = PAPER / (gpath + ext)
            if cand.exists():
                return cand
    return p


def check_monotonic_labels(prose: str, labels: list[str], kind_name: str) -> tuple[bool, str]:
    if not labels:
        return True, f"no {kind_name}"
    first_pos = []
    missing = []
    for lbl in labels:
        m = re.search(rf"\\ref\{{{re.escape(lbl)}\}}", prose)
        if not m:
            missing.append(lbl)
        else:
            first_pos.append((lbl, m.start()))
    if missing:
        return False, f"uncited {kind_name}: {missing}"
    positions = [p for _, p in first_pos]
    if positions != sorted(positions):
        order_str = " -> ".join(f"{l}@{p}" for l, p in sorted(first_pos, key=lambda x: x[1]))
        return False, f"out-of-order {kind_name}: {order_str}"
    return True, f"{len(labels)} monotonic ({' -> '.join(labels)})"


def extract_subpanel_first_positions(prose: str, label: str) -> dict[str, int]:
    """Find first citation position of each subpanel letter (a)-(f) attached to \\ref{label}."""
    first: dict[str, int] = {}
    # Match \ref{label} followed by optional whitespace/~ and parenthesized subpanel spec
    # Examples: \ref{fig:1}(a), \ref{fig:1}(a)--(c), \ref{fig:1}(a,b), \ref{fig:1}(a) and (b), \ref{fig:1}(a)--(d)
    pat = re.compile(
        rf"\\ref\{{{re.escape(label)}\}}\s*~?\s*\(([^)]+)\)(?:\s*(?:,|and|&|--|–|-)\s*\(([^)]+)\))*"
    )
    for m in pat.finditer(prose):
        full = m.group(0)
        base_pos = m.start()
        after = full.split("}", 1)[1]
        # Handle cross-parenthesis ranges like (a)--(c) or (a)–(d)
        for rm_cross in re.finditer(r"\(([a-f])\)\s*(?:--|–|-)\s*\(([a-f])\)", after):
            c0, c1 = rm_cross.group(1), rm_cross.group(2)
            pos = base_pos + rm_cross.start()
            for code in range(ord(c0), ord(c1) + 1):
                ch = chr(code)
                if ch not in first:
                    first[ch] = pos
        # Also extract all individual/intra-parenthesis groups
        for grp_m in re.finditer(r"\(([^)]+)\)", after):
            grp = grp_m.group(1)
            pos = base_pos + grp_m.start()
            rm = re.search(r"\b([a-f])\s*(?:--|-|–)\s*([a-f])\b", grp)
            if rm:
                c0, c1 = rm.group(1), rm.group(2)
                for code in range(ord(c0), ord(c1) + 1):
                    ch = chr(code)
                    if ch not in first:
                        first[ch] = pos
            else:
                for ch_m in re.finditer(r"\b([a-f])\b", grp):
                    ch = ch_m.group(1)
                    if ch not in first:
                        first[ch] = pos + ch_m.start()
    return first


def detect_pdf_panels(fig_pdf: Path) -> tuple[list[str], dict[str, tuple[float, float, float, float]], tuple[float, float], list[dict]]:
    """Use pdftotext -bbox to detect panel labels (a)-(f), page size, and all word boxes."""
    w_pt, h_pt = parse_pdf_size_pt(fig_pdf)
    out_xml = subprocess.check_output(["pdftotext", "-bbox", str(fig_pdf), "-"], text=True)
    root_xml = ET.fromstring(out_xml)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    all_words = []
    panel_candidates: dict[str, list[tuple[float, float, float, float]]] = {}
    for w in root_xml.findall(".//x:word", ns):
        txt = (w.text or "").strip()
        box = (
            float(w.attrib["xMin"]),
            float(w.attrib["yMin"]),
            float(w.attrib["xMax"]),
            float(w.attrib["yMax"]),
        )
        all_words.append({"text": txt, "box": box})
        if re.fullmatch(r"\([a-f]\)", txt):
            panel_candidates.setdefault(txt, []).append(box)
    # Pick top-most / primary box for each panel label; prefer the bold/larger font height if duplicated
    panel_boxes: dict[str, tuple[float, float, float, float]] = {}
    for lbl, boxes in sorted(panel_candidates.items()):
        # Choose largest bounding-box height (panel letters >= 14pt are larger than caption/legend text)
        best = max(boxes, key=lambda b: (round(b[3] - b[1], 1), -b[1], -b[0]))
        panel_boxes[lbl] = best
    panels = sorted(panel_boxes.keys())
    return panels, panel_boxes, (w_pt, h_pt), all_words


def check_panel_alignment(panels: list[str], panel_boxes: dict[str, tuple[float, float, float, float]]) -> tuple[bool, str]:
    """Check horizontal row alignment and vertical column alignment to <= 0.05 pt (0.00 pt)."""
    if len(panels) <= 1:
        return True, "single-panel"
    coords = {p: (panel_boxes[p][0], panel_boxes[p][1]) for p in panels}
    # Cluster panels into rows (y within 30 pt) and columns (x within 30 pt)
    rows: list[list[str]] = []
    for p in panels:
        y = coords[p][1]
        placed = False
        for r in rows:
            if abs(coords[r[0]][1] - y) < 30.0:
                r.append(p)
                placed = True
                break
        if not placed:
            rows.append([p])
    cols: list[list[str]] = []
    for p in panels:
        x = coords[p][0]
        placed = False
        for c in cols:
            if abs(coords[c[0]][0] - x) < 30.0:
                c.append(p)
                placed = True
                break
        if not placed:
            cols.append([p])

    drifts = []
    details = []
    for r in rows:
        if len(r) >= 2:
            ys = [coords[p][1] for p in r]
            d = max(ys) - min(ys)
            drifts.append(d)
            details.append(f"row{''.join(r)} dy={d:.3f}pt")
    for c in cols:
        if len(c) >= 2:
            xs = [coords[p][0] for p in c]
            d = max(xs) - min(xs)
            drifts.append(d)
            details.append(f"col{''.join(c)} dx={d:.3f}pt")
    if not drifts:
        return True, "no shared row/col"
    max_drift = max(drifts)
    return max_drift <= 0.05, f"max_drift={max_drift:.3f} pt ({', '.join(details)})"


def inspect_figure_fonts(fig_pdf: Path, print_width_in: float) -> dict:
    """Inspect base (non-sub/superscript) font sizes inside fig_pdf using pdftohtml -xml."""
    w_pt, h_pt = parse_pdf_size_pt(fig_pdf)
    fig_width_in = w_pt / 72.0
    scale = print_width_in / fig_width_in if fig_width_in > 0 else 1.0

    out_xml = subprocess.check_output(
        ["pdftohtml", "-xml", "-stdout", "-i", "-nodrm", str(fig_pdf)],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    root_xml = ET.fromstring(out_xml)
    page_el = root_xml.find(".//page")
    html_w = float(page_el.attrib["width"]) if page_el is not None else w_pt
    dpi_factor = html_w / w_pt if w_pt > 0 else 1.5

    font_sizes: dict[str, float] = {}
    for fs in root_xml.findall(".//fontspec"):
        font_sizes[fs.attrib["id"]] = float(fs.attrib["size"]) / dpi_factor

    items = []
    for t in root_xml.findall(".//text"):
        txt = "".join(t.itertext()).strip()
        if not txt:
            continue
        sz = font_sizes.get(t.attrib.get("font", ""), 0.0)
        if sz <= 0:
            continue
        top = float(t.attrib.get("top", "0")) / dpi_factor
        left = float(t.attrib.get("left", "0")) / dpi_factor
        wid = float(t.attrib.get("width", "0")) / dpi_factor
        hei = float(t.attrib.get("height", "0")) / dpi_factor
        items.append({"txt": txt, "sz": sz, "top": top, "left": left, "right": left + wid, "bot": top + hei})

    panel_pt = []
    base_pt = []
    for it in items:
        txt, sz = it["txt"], it["sz"]
        if re.fullmatch(r"\([a-f]\)", txt):
            panel_pt.append(sz)
            continue
        # Filter out TeX/STIX sub- and superscripts (~0.7x of an adjacent larger character on the same formula line)
        is_script = False
        for other in items:
            if other["sz"] >= sz * 1.18:
                dx = min(abs(it["left"] - other["right"]), abs(other["left"] - it["right"]), abs(it["left"] - other["left"]))
                dy = abs((it["top"] + it["bot"]) * 0.5 - (other["top"] + other["bot"]) * 0.5)
                if dx < 14.0 and dy < 11.0:
                    is_script = True
                    break
        if is_script:
            continue
        # Keep genuine base text tokens (words >= 2 chars, legend entries, tick numbers)
        if len(txt) >= 2:
            base_pt.append((sz, txt))

    min_panel_canvas_pt = min(panel_pt, default=0.0)
    min_base_canvas_pt, min_base_txt = min(base_pt, key=lambda x: x[0]) if base_pt else (0.0, "")
    return {
        "fig_w_in": fig_width_in,
        "fig_h_in": h_pt / 72.0,
        "print_w_in": print_width_in,
        "scale": scale,
        "dpi_factor": dpi_factor,
        "min_panel_canvas_pt": min_panel_canvas_pt,
        "min_panel_printed_pt": min_panel_canvas_pt * scale,
        "min_text_canvas_pt": min_base_canvas_pt,
        "min_text_printed_pt": min_base_canvas_pt * scale,
        "min_text_sample": min_base_txt,
    }


def estimate_print_width_in(env: str, opts: str) -> float:
    """Compute physical printed width in inches for APS PRL (reprint, 2-col)."""
    # REVTeX 4.2 aps,prl,reprint & onecolumn: \textwidth = 510 pt (~7.06 in), \columnwidth = 246 pt (~3.42 in)
    col_in = 3.417
    text_in = 7.06
    base = text_in if env.endswith("*") else col_in
    m = re.search(r"width\s*=\s*([0-9.]+)?\s*\\(textwidth|linewidth|columnwidth)", opts)
    if m:
        frac = float(m.group(1)) if m.group(1) else 1.0
        unit = m.group(2)
        if unit == "textwidth":
            return frac * text_in
        if unit == "columnwidth":
            return frac * col_in
        return frac * base
    m_in = re.search(r"width\s*=\s*([0-9.]+)\s*in", opts)
    if m_in:
        return float(m_in.group(1))
    m_cm = re.search(r"width\s*=\s*([0-9.]+)\s*cm", opts)
    if m_cm:
        return float(m_cm.group(1)) / 2.54
    return base


def compute_aps_prl_word_count(main_tex_stripped: str) -> dict:
    """Compute exact APS PRL word-equivalent count (both strict official APS & legacy p2 formula)."""
    main_body = extract_body(main_tex_stripped, is_main=True)
    if not shutil.which("texcount"):
        raise RuntimeError("texcount binary not found in PATH")

    tc_proc = subprocess.run(
        ["texcount", "-sum", "-"],
        input=main_body,
        text=True,
        capture_output=True,
        check=True,
    )
    tc_out = tc_proc.stdout
    w_text = int(re.search(r"Words in text:\s*(\d+)", tc_out).group(1))
    w_hdr = int(re.search(r"Words in headers:\s*(\d+)", tc_out).group(1))
    w_caps = int(re.search(r"Words outside text.*?:\s*(\d+)", tc_out).group(1))
    w_inlines = int(re.search(r"Number of math inlines:\s*(\d+)", tc_out).group(1))

    # Count displayed equation rows (single-column = 16 words/row, widetext = 32 words/row)
    # Mark spans inside \begin{widetext}...\end{widetext}
    wt_spans = [(m.start(), m.end()) for m in re.finditer(r"\\begin\{widetext\}.*?\\end\{widetext\}", main_body, flags=re.S)]

    def in_widetext(pos: int) -> bool:
        return any(a <= pos <= b for a, b in wt_spans)

    eq_pat = re.compile(
        r"\\begin\{(equation\*?|align\*?|multline\*?|gather\*?|eqnarray\*?)\}(.*?)\\end\{\1\}",
        flags=re.S,
    )
    eq_words_aps = 0
    eq_rows_total = 0
    eq_blocks_count = 0
    for em in eq_pat.finditer(main_body):
        eq_blocks_count += 1
        env_name = em.group(1).rstrip("*")
        content = em.group(2).strip()
        if env_name in ("align", "multline", "gather", "eqnarray"):
            # Strip trailing \\ before \end
            cleaned = re.sub(r"\\\\\s*$", "", content)
            n_rows = 1 + len(re.findall(r"\\\\", cleaned))
        else:
            # Handle split/aligned inside equation
            cleaned = re.sub(r"\\\\\s*$", "", content)
            n_rows = 1 + len(re.findall(r"\\\\", cleaned)) if re.search(r"\\begin\{(?:split|aligned)\}", content) else 1
        eq_rows_total += n_rows
        eq_words_aps += n_rows * (32 if in_widetext(em.start()) else 16)
    # Also check \[ ... \]
    for dm in re.finditer(r"\\\[(.*?)\\\]", main_body, flags=re.S):
        eq_blocks_count += 1
        eq_rows_total += 1
        eq_words_aps += 32 if in_widetext(dm.start()) else 16

    # Figures: dynamically compute from actual PDF dimensions
    figs = extract_floats(main_body, "figure")
    fig_words_aps = 0
    fig_words_p2 = 0
    fig_breakdown = []
    for f in figs:
        is_two_col = f["env"].endswith("*")
        for g in f["graphics"]:
            gp = resolve_graphic_path(g["path"])
            if gp.exists():
                w_pt, h_pt = parse_pdf_size_pt(gp)
                aspect = w_pt / h_pt
            else:
                aspect = 1.5
            if is_two_col:
                w_aps = int(round(300.0 / (0.5 * aspect) + 40.0))
                w_p2 = int(round(300.0 / aspect + 40.0))
            else:
                w_aps = int(round(150.0 / aspect + 20.0))
                w_p2 = w_aps
            fig_words_aps += w_aps
            fig_words_p2 += w_p2
            fig_breakdown.append(f"{gp.name}({'2c' if is_two_col else '1c'},ar={aspect:.2f}:aps={w_aps}/p2={w_p2})")

    # Tables: dynamically compute from actual tabular rows + footnotes
    tabs = extract_floats(main_body, "table")
    tab_words_aps = 0
    tab_words_p2 = 0
    tab_lines_total = 0
    for t in tabs:
        is_two_col = t["env"].endswith("*")
        t_blocks = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", t["block"], flags=re.S)
        n_rows = sum(len(re.findall(r"\\\\", tb)) for tb in t_blocks)
        n_fn = len(re.findall(r"\\(?:footnotetext|tablenotetext)", t["block"]))
        n_lines = max(1, n_rows + n_fn)
        tab_lines_total += n_lines
        if is_two_col:
            tab_words_aps += 26 + int(round(13.0 * n_lines))
        else:
            tab_words_aps += 13 + int(round(6.5 * n_lines))
        tab_words_p2 += 13 + int(round(6.5 * n_lines))

    prose_words = w_text + w_hdr + w_inlines
    total_aps = prose_words + w_caps + eq_words_aps + fig_words_aps + tab_words_aps
    total_p2 = (w_text + w_inlines) + w_caps + eq_blocks_count * 16 + fig_words_p2 + tab_words_p2
    return {
        "w_text": w_text,
        "w_hdr": w_hdr,
        "w_caps": w_caps,
        "w_inlines": w_inlines,
        "prose_words": prose_words,
        "eq_blocks": eq_blocks_count,
        "eq_rows": eq_rows_total,
        "eq_words_aps": eq_words_aps,
        "fig_words_aps": fig_words_aps,
        "fig_words_p2": fig_words_p2,
        "fig_breakdown": fig_breakdown,
        "tab_lines": tab_lines_total,
        "tab_words_aps": tab_words_aps,
        "tab_words_p2": tab_words_p2,
        "total_aps": total_aps,
        "total_p2": total_p2,
    }


def collect_forbidden_patterns() -> list[tuple[str, str]]:
    """Build exhaustive list of (label, regex) forbidden code/CLI/slop/Lean/filename tokens."""
    pats: list[tuple[str, str]] = [
        ("prlimit", r"\bprlimit\b"),
        ("flock", r"\bflock\b"),
        ("scipy", r"\bscipy\b"),
        ("brentq", r"\bbrentq\b"),
        ("float64", r"\bfloat64\b"),
        ("complex128", r"\bcomplex128\b"),
        ("PHASE1_HANDOFF", r"PHASE1_HANDOFF"),
        ("dVee_screen", r"dVee_screen|delta_Omega_ee_screen"),
        ("dB", r"\bdB\b"),
        ("audit", r"\baudit\w*\b"),
        ("live spectrogram", r"\blive\s+(?:spectrogram|spectrum|3D|audit)"),
        ("involution", r"\binvolution\w*\b"),
        ("GitHub/GitLab URL", r"github\.com|gitlab\.com"),
        ("unknowns", r"\bunknowns\b"),
        ("MPI/low-level solver tokens", r"\b(?:MPI_Alltoallv|sym_1trans|two_trans|sparse_cheb|CSR|Horner|Gershgorin|qprop2e|tdse2e_1d1d|oom_guard|ru_maxrss|numpy|matplotlib|mpmath)\b"),
        ("raw file extensions", r"\.(?:npz|json|csv|py|cpp|lean|sh|md)\b"),
    ]
    # Add raw filenames from src/, tests/, results/, notes/, formal/
    raw_names = set()
    for sub in ("src", "tests", "results", "notes", "formal"):
        d = ROOT / sub
        if d.exists():
            for f in d.iterdir():
                if f.is_file() and f.name != "__init__.py":
                    raw_names.add(f.stem)
                    raw_names.add(f.name)
    for rn in sorted(raw_names):
        if len(rn) >= 5 and "_" in rn or rn in ("CausticProofs", "PHASE1_HANDOFF"):
            pats.append((f"raw_file:{rn}", rf"\b{re.escape(rn)}\b"))

    # Dynamically extract every Lean identifier from formal/CausticProofs.lean
    if LEAN_FILE.exists():
        lean_txt = LEAN_FILE.read_text()
        for m in re.finditer(r"^(?:theorem|lemma|def)\s+([A-Za-z_][A-Za-z0-9_.]*)", lean_txt, flags=re.M):
            ident = m.group(1)
            # Only identifiers with underscore or >= 8 chars so ordinary words aren't hit
            if "_" in ident or len(ident) >= 8:
                pats.append((f"lean:{ident}", rf"\b{re.escape(ident)}\b"))
    return pats


def sanitize_tex_for_token_scan(tex: str) -> str:
    """Remove non-rendered LaTeX path/key arguments (\\includegraphics, \\bibliography, \\label, \\ref, \\cite)."""
    s = strip_comments(tex)
    s = re.sub(r"\\(?:includegraphics|bibliography|bibliographystyle|label|ref|eqref|pageref|cite[a-z]*|url)\*?(\[[^\]]*\])?\{[^}]*\}", " ", s)
    return s


def parse_bibtex_entries(bib_path: Path) -> tuple[dict[str, dict], list[str]]:
    """Parse BibTeX keys, raw blocks, doi/year/volume/pages, and detect duplicates."""
    txt = bib_path.read_text()
    entries: dict[str, dict] = {}
    duplicates: list[str] = []
    # Match @type{key,
    starts = list(re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", txt))
    for i, m in enumerate(starts):
        etype = m.group(1).lower()
        key = m.group(2).strip()
        if etype in ("comment", "preamble", "string"):
            continue
        start_pos = m.start()
        end_pos = starts[i + 1].start() if i + 1 < len(starts) else len(txt)
        blk = txt[start_pos:end_pos]
        # Look for [VERIFY_REF] in preceding 2 lines or inside block
        pre = txt[max(0, start_pos - 240):start_pos]
        verify_tagged = ("[VERIFY_REF]" in pre) or ("[VERIFY_REF]" in blk)
        if key in entries:
            duplicates.append(key)

        def get_field(fname: str) -> str:
            fm = re.search(rf"\b{fname}\s*=\s*(?:\{{([^{{}}]*(?:\{{[^{{}}]*\}}[^{{}}]*)*)\}}|\"([^\"]*)\"|(\d+))", blk, flags=re.I)
            if not fm:
                return ""
            return (fm.group(1) or fm.group(2) or fm.group(3) or "").strip()

        entries[key] = {
            "type": etype,
            "doi": get_field("doi"),
            "eprint": get_field("eprint"),
            "year": get_field("year"),
            "volume": get_field("volume"),
            "pages": get_field("pages"),
            "journal": get_field("journal"),
            "verify_tagged": verify_tagged,
        }
    return entries, duplicates


def extract_cited_keys(tex: str) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", strip_comments(tex)):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def main():
    parser = argparse.ArgumentParser(description="Deterministic PRL & SM Quality Gate")
    parser.add_argument("--no-compile", action="store_true", help="Skip pdflatex/bibtex compilation and audit existing logs/PDFs")
    parser.add_argument("--render-dir", type=str, default="", help="Render compiled PDF pages via pdftoppm into this directory")
    parser.add_argument("--allow-legacy-wordcount", action="store_true", help="Report official APS wordcount warning without failing if legacy p2 <= 3750")
    args = parser.parse_args()

    print("=== Project 4 (Two-Electron DER Caustics) PRL & Supplemental Material Quality Gate ===")

    # 0. Check required input files exist
    req_inputs = [MAIN_TEX, SM_TEX, BIB_FILE]
    missing_inputs = [str(p.relative_to(ROOT)) for p in req_inputs if not p.exists()]
    if not check("Required LaTeX/BibTeX source files exist", len(missing_inputs) == 0, f"missing={missing_inputs}"):
        print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks PASSED (aborted: source files missing).")
        sys.exit(1)

    # 1. Clean compilation of paper/main.tex and paper/supplemental.tex
    if not args.no_compile:
        ok_m, msg_m = compile_latex_doc("main")
        check("Clean compilation: paper/main.tex -> paper/main.pdf", ok_m, msg_m)
        ok_s, msg_s = compile_latex_doc("supplemental")
        check("Clean compilation: paper/supplemental.tex -> paper/supplemental.pdf", ok_s, msg_s)

    main_tex_raw = MAIN_TEX.read_text()
    sm_tex_raw = SM_TEX.read_text()
    main_tex = strip_comments(main_tex_raw)
    sm_tex = strip_comments(sm_tex_raw)

    # 2. Check compiled logs & .blg files
    for lbl, log_p, blg_p, pdf_p in [
        ("Main Text", MAIN_LOG, MAIN_BLG, MAIN_PDF),
        ("Supplemental Material", SM_LOG, SM_BLG, SM_PDF),
    ]:
        check(f"{lbl} PDF exists and non-empty", pdf_p.exists() and pdf_p.stat().st_size > 5000,
              f"{pdf_p.stat().st_size if pdf_p.exists() else 0} bytes, {parse_pdf_pages(pdf_p) if pdf_p.exists() else 0} pages")
        log_txt = log_p.read_text(errors="replace") if log_p.exists() else ""
        blg_txt = blg_p.read_text(errors="replace") if blg_p.exists() else ""

        fatal_errs = re.findall(r"^! .*", log_txt, flags=re.M)
        check(f"{lbl} log: zero LaTeX errors", len(fatal_errs) == 0, f"errors={fatal_errs[:5]}")

        overfull_all = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\).*", log_txt)
        overfull_gt1 = [float(x) for x in overfull_all if float(x) > 1.0]
        check(
            f"{lbl} log: zero Overfull \\hbox > 1.0 pt",
            len(overfull_gt1) == 0,
            f"gt1pt={len(overfull_gt1)} (max={max(overfull_gt1) if overfull_gt1 else 0.0:.2f} pt; total_overfull={len(overfull_all)})",
        )

        undef_pat = r"(?:^(?:LaTeX|Package \S+|Class \S+)\s+Warning:.*|There were undefined.*)"
        undef = re.findall(undef_pat, log_txt, flags=re.I | re.M)
        check(
            f"{lbl} log: zero LaTeX/Package/Class warnings (incl. nameref/refs/floats/hyperref)",
            len(undef) == 0,
            f"warnings={undef[:5]}",
        )

        underfull_all = re.findall(r"Underfull \\hbox \(badness (\d+)\)", log_txt)
        underfull_10k = [int(b) for b in underfull_all if int(b) >= 10000]
        check(
            f"{lbl} log: zero Underfull \\hbox (badness 10000)",
            len(underfull_10k) == 0,
            f"badness10000={len(underfull_10k)} (total_underfull={len(underfull_all)})",
        )

        bib_errs = re.findall(r"(?:Warning--I didn't find a database entry|error message|Illegal, another)", blg_txt)
        check(f"{lbl} BibTeX (.blg): zero missing keys or errors", len(bib_errs) == 0, f"issues={bib_errs[:5]}")

    # 3. APS PRL Word Count <= 3,750
    wc = compute_aps_prl_word_count(main_tex)
    wc_summary = (
        f"APS={wc['total_aps']}/3750 [text={wc['w_text']}, hdr={wc['w_hdr']}, inlines={wc['w_inlines']}, "
        f"caps={wc['w_caps']}, eq={wc['eq_words_aps']}({wc['eq_rows']}r), fig={wc['fig_words_aps']}, "
        f"tab={wc['tab_words_aps']}({wc['tab_lines']}l)] | legacy_p2={wc['total_p2']}/3750"
    )
    if args.allow_legacy_wordcount:
        check("APS PRL word-equivalent budget (<= 3750)", wc["total_p2"] <= 3750, wc_summary)
    else:
        check("APS PRL official word-equivalent budget (<= 3750)", wc["total_aps"] <= 3750, wc_summary)
    print("    Figures breakdown:", "; ".join(wc["fig_breakdown"]))

    # 4. Forbidden code / CLI / slop / Lean / raw-filename tokens
    forbidden = collect_forbidden_patterns()
    for lbl, raw_t in [("Main Text", main_tex_raw), ("Supplemental Material", sm_tex_raw)]:
        clean_t = sanitize_tex_for_token_scan(raw_t)
        hits = []
        for pname, pat in forbidden:
            m = re.search(pat, clean_t, flags=re.I if pname in ("audit", "live spectrogram", "involution", "GitHub/GitLab URL", "unknowns") else 0)
            if m:
                hits.append(f"{pname}('{m.group(0)}')")
        check(f"{lbl}: zero forbidden code/CLI/slop/Lean/filename tokens", len(hits) == 0, f"hits={hits[:10]}")

    # 5. Zero dangling trailing '×' / '\times' / 'x' multiplier suffixes
    dangling_tex_pat = r"(?:\d|10\^\{?\d+\}?)\s*(?:\\times(?!\s*(?:10|\d|\\mathrm|\\text|[A-Za-z_\\]))|×(?!\s*(?:10|\d|[A-Za-z])))"
    dangling_x_pat = r"(?<!0)(?<![A-Za-z_\\])\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?x\b"
    for lbl, txt in [("Main Text", main_tex), ("Supplemental Material", sm_tex)]:
        clean_t = sanitize_tex_for_token_scan(txt)
        d1 = re.findall(dangling_tex_pat, clean_t)
        d2 = re.findall(dangling_x_pat, clean_t)
        found = d1 + d2
        check(f"{lbl}: zero dangling trailing '×'/'\\times'/'x' suffixes", len(found) == 0, f"found={found[:10]}")

    # 6. Strict monotonic citation order (whole figures, subpanels, tables)
    for lbl, txt, is_main in [("Main Text", main_tex, True), ("Supplemental Material", sm_tex, False)]:
        body = extract_body(txt, is_main=is_main)
        prose = strip_floats(body)
        figs = extract_floats(body, "figure")
        tabs = extract_floats(body, "table")
        fig_labels = [f["label"] for f in figs if f["label"]]
        tab_labels = [t["label"] for t in tabs if t["label"]]

        ok_f, msg_f = check_monotonic_labels(prose, fig_labels, f"{lbl} figures")
        check(f"{lbl}: strict monotonic whole-figure citation order (prose)", ok_f, msg_f)

        ok_fc, msg_fc = check_monotonic_labels(body, fig_labels, f"{lbl} figures (incl. captions)")
        check(f"{lbl}: strict monotonic whole-figure citation order (incl. captions)", ok_fc, msg_fc)

        ok_t, msg_t = check_monotonic_labels(prose, tab_labels, f"{lbl} tables")
        check(f"{lbl}: strict monotonic table citation order (prose)", ok_t, msg_t)

        ok_tc, msg_tc = check_monotonic_labels(body, tab_labels, f"{lbl} tables (incl. captions)")
        check(f"{lbl}: strict monotonic table citation order (incl. captions)", ok_tc, msg_tc)

        # Subpanels for every multipanel figure
        for f in figs:
            flbl = f["label"]
            if not flbl or not f["graphics"]:
                continue
            gp = resolve_graphic_path(f["graphics"][0]["path"])
            if not gp.exists():
                continue
            panels, _, _, _ = detect_pdf_panels(gp)
            if len(panels) <= 1:
                continue
            expected_letters = [p.strip("()") for p in panels]
            pos_map = extract_subpanel_first_positions(prose, flbl)
            missing_sub = [ch for ch in expected_letters if ch not in pos_map]
            if missing_sub:
                check(f"{lbl} {flbl} subpanel order ({'->'.join(expected_letters)})", False, f"uncited subpanels={missing_sub}")
            else:
                seq_pos = [pos_map[ch] for ch in expected_letters]
                is_mono = seq_pos == sorted(seq_pos)
                detail = ", ".join(f"({ch})@{pos_map[ch]}" for ch in expected_letters)
                check(f"{lbl} {flbl} subpanel order ({'->'.join(expected_letters)})", is_mono, detail)

    # 7. Figure freshness, 0.00 pt panel-letter alignment, zero subplot titles, zero overhang, print-legible fonts
    if FIG_SCRIPT.exists():
        fig_src = FIG_SCRIPT.read_text()
        fig_src_no_comments = "\n".join(line.split("#", 1)[0] for line in fig_src.splitlines())
        title_calls = re.findall(r"\.(?:set_title|suptitle)\s*\(|plt\.title\s*\(", fig_src_no_comments)
        check("Figure generator script free of subplot titles (.set_title/title/suptitle)", len(title_calls) == 0, f"calls={title_calls}")
    else:
        check("Figure generator script paper/scripts/make_prl_figures.py exists", False, "missing")

    fig_script_mtime = FIG_SCRIPT.stat().st_mtime if FIG_SCRIPT.exists() else 0.0
    all_included_figs: list[tuple[str, str, str, Path]] = []
    for doc_lbl, txt in [("Main", main_tex), ("SM", sm_tex)]:
        for f in extract_floats(txt, "figure"):
            for g in f["graphics"]:
                gp = resolve_graphic_path(g["path"])
                all_included_figs.append((doc_lbl, f["env"], g["opts"], gp))

    main_fig_cnt = sum(1 for d, _, _, _ in all_included_figs if d == "Main")
    sm_fig_cnt = sum(1 for d, _, _, _ in all_included_figs if d == "SM")
    check("Main Text includes >= 4 vector figures", main_fig_cnt >= 4, f"main_figs={main_fig_cnt}")
    sm_fig_names = [gp.name for d, _, _, gp in all_included_figs if d == "SM"]
    check(
        "Supplemental Material includes >= 4 vector figures (incl. figS4_zerg_deep_controls.pdf)",
        sm_fig_cnt >= 4 and "figS4_zerg_deep_controls.pdf" in sm_fig_names,
        f"sm_figs={sm_fig_cnt} ({sm_fig_names})",
    )
    makefile_path = PAPER / "Makefile"
    if makefile_path.exists():
        mk_txt = makefile_path.read_text()
        missing_mk = [gp.name for _, _, _, gp in all_included_figs if gp.name not in mk_txt]
        check("paper/Makefile FIGURES includes all included vector figures", len(missing_mk) == 0, f"missing={missing_mk}")

    for doc_lbl, env, opts, gp in all_included_figs:
        fname = gp.name
        exists_ok = gp.exists() and gp.stat().st_size > 1000
        if not check(f"Figure exists & non-empty: {fname}", exists_ok, f"{gp.stat().st_size if gp.exists() else 0} bytes"):
            continue
        # Freshness vs generator script and compiled PDF
        target_pdf = MAIN_PDF if doc_lbl == "Main" else SM_PDF
        fresh_vs_script = gp.stat().st_mtime >= fig_script_mtime - 2.0
        fresh_vs_pdf = (not target_pdf.exists()) or (target_pdf.stat().st_mtime >= gp.stat().st_mtime - 2.0)
        check(
            f"Figure freshness: {fname}",
            fresh_vs_script and fresh_vs_pdf,
            f"vs_script={'OK' if fresh_vs_script else 'STALE'}, vs_{target_pdf.name}={'OK' if fresh_vs_pdf else 'STALE'}",
        )

        # Panel alignment & bounding-box clipping / overhang
        panels, panel_boxes, (w_pt, h_pt), all_words = detect_pdf_panels(gp)
        if len(panels) >= 2:
            ok_al, msg_al = check_panel_alignment(panels, panel_boxes)
            check(f"Panel alignment <= 0.05 pt (0.00 pt): {fname}", ok_al, msg_al)

        clipped = [
            (w["text"], w["box"])
            for w in all_words
            if w["box"][0] < -0.5 or w["box"][1] < -0.5 or w["box"][2] > w_pt + 0.5 or w["box"][3] > h_pt + 0.5
        ]
        check(f"Zero text clipping / canvas overhang: {fname}", len(clipped) == 0, f"clipped={clipped[:5]}")

        # Print-legible font thresholds on actual printed width AND standard APS 2-col width (6.69 in)
        print_w_in = estimate_print_width_in(env, opts)
        aps_w_in = min(print_w_in, 6.69) if env.endswith("*") else print_w_in
        finfo = inspect_figure_fonts(gp, print_w_in)
        scale_aps = aps_w_in / finfo["fig_w_in"] if finfo["fig_w_in"] > 0 else 1.0
        panel_aps_pt = finfo["min_panel_canvas_pt"] * scale_aps
        text_aps_pt = finfo["min_text_canvas_pt"] * scale_aps
        # Strict thresholds (TDSE-M5): printed panel letters >= 10.0 pt at print_w_in (>= 9.5 pt @ 6.69 in),
        # printed non-subscript base text (ticks/legends/axis labels) >= 7.5 pt at both print_w_in and 6.69 in.
        panel_ok = (len(panels) == 0) or (finfo["min_panel_printed_pt"] >= 10.0 and panel_aps_pt >= 9.5)
        text_ok = finfo["min_text_printed_pt"] >= 7.5 and text_aps_pt >= 7.5
        check(
            f"Print-legible font sizes ({doc_lbl}, {print_w_in:.2f} / {aps_w_in:.2f} in): {fname}",
            panel_ok and text_ok,
            f"canvas={finfo['fig_w_in']:.2f}x{finfo['fig_h_in']:.2f}in, scale={finfo['scale']:.2f}/{scale_aps:.2f}, "
            f"panel={finfo['min_panel_canvas_pt']:.1f}->{finfo['min_panel_printed_pt']:.1f}/{panel_aps_pt:.1f}pt, "
            f"min_txt={finfo['min_text_canvas_pt']:.1f}->{finfo['min_text_printed_pt']:.2f}/{text_aps_pt:.2f}pt ('{finfo['min_text_sample']}')",
        )

    # 8. BibTeX integrity & legacy_code/p1_refs.bib cross-check
    refs_entries, refs_dups = parse_bibtex_entries(BIB_FILE)
    p1_entries, _ = parse_bibtex_entries(P1_BIB_FILE) if P1_BIB_FILE.exists() else ({}, [])
    check("paper/refs.bib: zero duplicate BibTeX keys", len(refs_dups) == 0, f"dups={refs_dups}")

    cited_main = extract_cited_keys(main_tex_raw)
    cited_sm = extract_cited_keys(sm_tex_raw)
    all_cited = list(dict.fromkeys(cited_main + cited_sm))
    missing_keys = [k for k in all_cited if k not in refs_entries]
    check("All cited keys exist in paper/refs.bib", len(missing_keys) == 0, f"cited={len(all_cited)}, missing={missing_keys}")

    corrupted_p1 = []
    verify_ref_flags = []
    for k in all_cited:
        if k not in refs_entries:
            continue
        ent = refs_entries[k]
        if k in p1_entries:
            p1 = p1_entries[k]
            for fld in ("doi", "year", "volume", "pages"):
                if p1[fld] and ent[fld] != p1[fld]:
                    corrupted_p1.append(f"{k}.{fld}: '{ent[fld]}' != p1 '{p1[fld]}'")
        else:
            reasons = ["NOT_IN_P1_REFS"]
            if not ent["doi"] and not ent["eprint"]:
                reasons.append("NO_DOI_OR_EPRINT")
            if ent["verify_tagged"]:
                reasons.append("TAGGED_VERIFY_REF")
            verify_ref_flags.append((k, ent["year"], ent["doi"] or ent["eprint"] or "NONE", ",".join(reasons)))
    check("All p1_refs.bib-copied entries match verbatim (doi/year/vol/pages)", len(corrupted_p1) == 0, f"diffs={corrupted_p1}")

    print(f"\n  [INFO] BibTeX External / Verification Audit ({len(verify_ref_flags)} cited keys not in legacy_code/p1_refs.bib):")
    for k, yr, ident, rsn in verify_ref_flags:
        print(f"    - {k:28s} | year={yr:4s} | doi/eprint={ident:36s} | {rsn}")

    # 9. DATA AVAILABILITY check (no GitHub URLs, clean standard statement)
    has_da = bool(re.search(r"data\s+(?:that\s+support|availability)", main_tex, flags=re.I))
    check("Main Text contains Data Availability statement", has_da)

    # 10. Optional PDF page rendering for visual inspection
    if args.render_dir:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        for p in rdir.glob("*.png"):
            p.unlink()
        for stem, pdf_p in [("main", MAIN_PDF), ("supplemental", SM_PDF)]:
            if pdf_p.exists():
                subprocess.run(
                    ["pdftoppm", "-png", "-r", "180", str(pdf_p), str(rdir / f"{stem}_page")],
                    check=True,
                )
        rendered = sorted(rdir.glob("*.png"))
        print(f"\n  [INFO] Rendered {len(rendered)} PDF pages to {rdir}:")
        for rp in rendered:
            print(f"    - {rp}")

    print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks PASSED, {FAILED} FAILED.")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
