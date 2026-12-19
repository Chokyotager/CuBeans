#!/usr/bin/env python3
"""
CuBean Pure-Python Evolution Curve Plotter (Zero External Dependencies: stdlib only).

Reads a Tier-1 evolution CSV log (`checkpoints/<run>_history.csv`) and writes:
  1. `<out-prefix>_curve.svg`  — Crisp vector chart (TFLOPS + Speedup vs cuBLAS + Rejected Gates + Milestones)
  2. `<out-prefix>_curve.png`  — High-res 1280x760 raster PNG (stdlib zlib + built-in 5x7 font)
  3. Optional `--ascii`        — Clean terminal ASCII evolution plot & record milestone table

Usage:
  python3 scripts/plot_evolution.py checkpoints/<run>_history.csv --out-prefix plots/<run> [--title "..."] [--ascii]
"""

import argparse
import csv
import html
import math
import os
import struct
import zlib

# =============================================================================
# Minimal Crisp 5x7 Bitmap Font (ASCII 32..126) for Pure-Python PNG Rendering
# =============================================================================
FONT_5X7 = {
    ' ': [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    '!': [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
    '"': [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
    '#': [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
    '%': [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
    '&': [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
    '(': [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
    ')': [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
    '*': [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
    '+': [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
    ',': [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
    '-': [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
    '.': [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
    '/': [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
    '0': [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
    '1': [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
    '2': [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
    '3': [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
    '4': [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
    '5': [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
    '6': [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
    '7': [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
    '8': [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
    '9': [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
    ':': [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
    ';': [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08],
    '<': [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
    '=': [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
    '>': [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
    '?': [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
    'A': [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
    'B': [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
    'C': [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
    'D': [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
    'E': [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
    'F': [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
    'G': [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
    'H': [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
    'I': [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
    'J': [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
    'K': [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
    'L': [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
    'M': [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
    'N': [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
    'O': [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
    'P': [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
    'Q': [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
    'R': [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
    'S': [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
    'T': [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
    'U': [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
    'V': [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
    'W': [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
    'X': [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
    'Y': [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
    'Z': [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
    '[': [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
    ']': [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
    '_': [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
    'a': [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
    'b': [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
    'c': [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
    'd': [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
    'e': [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
    'f': [0x06, 0x08, 0x08, 0x1C, 0x08, 0x08, 0x08],
    'g': [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E],
    'h': [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
    'i': [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
    'j': [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
    'k': [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
    'l': [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
    'm': [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15],
    'n': [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
    'o': [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
    'p': [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
    'q': [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
    'r': [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
    's': [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
    't': [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
    'u': [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F],
    'v': [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
    'w': [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
    'x': [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
    'y': [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
    'z': [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
    '|': [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
}


class Canvas:
    def __init__(self, w, h, bg=(15, 23, 42)):
        self.w = w
        self.h = h
        self.buf = bytearray(bg * (w * h))

    def set_px(self, x, y, col, alpha=1.0):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            if alpha >= 0.999:
                self.buf[i] = col[0]
                self.buf[i + 1] = col[1]
                self.buf[i + 2] = col[2]
            else:
                inv = 1.0 - alpha
                self.buf[i] = int(self.buf[i] * inv + col[0] * alpha)
                self.buf[i + 1] = int(self.buf[i + 1] * inv + col[1] * alpha)
                self.buf[i + 2] = int(self.buf[i + 2] * inv + col[2] * alpha)

    def fill_rect(self, x0, y0, x1, y1, col, alpha=1.0):
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        x1 = min(self.w, int(x1))
        y1 = min(self.h, int(y1))
        for y in range(y0, y1):
            for x in range(x0, x1):
                self.set_px(x, y, col, alpha)

    def draw_rect(self, x0, y0, x1, y1, col):
        self.draw_line(x0, y0, x1, y0, col, 1)
        self.draw_line(x1, y0, x1, y1, col, 1)
        self.draw_line(x1, y1, x0, y1, col, 1)
        self.draw_line(x0, y1, x0, y0, col, 1)

    def draw_line(self, x0, y0, x1, y1, col, thickness=1, dashed=False, alpha=1.0):
        dx = x1 - x0
        dy = y1 - y0
        steps = max(1, int(max(abs(dx), abs(dy))))
        r = max(0, (thickness - 1) // 2)
        for s in range(steps + 1):
            if dashed and (s // 8) % 2 == 1:
                continue
            t = s / steps
            x = int(round(x0 + dx * t))
            y = int(round(y0 + dy * t))
            if r == 0:
                self.set_px(x, y, col, alpha)
            else:
                for oy in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        if ox * ox + oy * oy <= r * r + 1:
                            self.set_px(x + ox, y + oy, col, alpha)

    def draw_circle(self, cx, cy, r, col, alpha=1.0):
        cx, cy = int(round(cx)), int(round(cy))
        r2 = r * r
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                if ox * ox + oy * oy <= r2:
                    self.set_px(cx + ox, cy + oy, col, alpha)

    def draw_text(self, x, y, text, col, scale=1):
        cx = int(x)
        cy = int(y)
        for ch in text:
            glyph = FONT_5X7.get(ch, FONT_5X7.get(ch.upper(), FONT_5X7[' ']))
            for row_i, bits in enumerate(glyph):
                for col_i in range(5):
                    if bits & (1 << (4 - col_i)):
                        for sy in range(scale):
                            for sx in range(scale):
                                self.set_px(cx + col_i * scale + sx, cy + row_i * scale + sy, col)
            cx += 6 * scale

    def save_png(self, path):
        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

        raw = bytearray()
        stride = self.w * 3
        for y in range(self.h):
            raw.append(0)
            raw.extend(self.buf[y * stride:(y + 1) * stride])
        ihdr = struct.pack("!IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        idat = zlib.compress(bytes(raw), level=6)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)


def load_history(csv_path):
    rows = []
    if not os.path.exists(csv_path):
        return rows
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append({
                    "eval_idx": int(r["eval_idx"]),
                    "round": int(r["round"]),
                    "elapsed_s": float(r["elapsed_s"]),
                    "source": r.get("source", "dhmc"),
                    "passed": int(r["passed"]) == 1,
                    "confirmed": int(r.get("confirmed_record", 0)) == 1,
                    "real_ms": float(r["real_ms"]),
                    "real_tf": float(r["real_tf"]),
                    "cublas_ms": float(r["cublas_ms"]),
                    "cublas_tf": float(r["cublas_tf"]),
                    "speedup": float(r["speedup"]),
                    "best_tf": float(r["best_tf"]),
                    "best_speedup": float(r["best_speedup"]),
                    "regs": int(r["regs"]),
                    "spill": int(r["spill"]),
                    "smem": int(r["smem"]),
                    "err_aligned": float(r["err_aligned"]),
                    "err_nondiv": float(r["err_nondiv"]),
                    "fail_reason": r.get("fail_reason", ""),
                    "genome": r.get("genome_summary", ""),
                })
            except Exception:
                continue
    return rows


def nice_ticks(vmin, vmax, count=5):
    span = max(vmax - vmin, 1e-6)
    raw = span / max(count, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = m * mag
        if step >= raw:
            break
    start = math.floor(vmin / step) * step
    ticks = []
    v = start
    while v <= vmax + 1e-9:
        if v >= vmin - 1e-9:
            ticks.append(v)
        v += step
    return ticks


def fmt_time(sec):
    if sec < 60:
        return f"{sec:.0f}s"
    if sec < 3600:
        return f"{sec / 60.0:.1f}m"
    return f"{sec / 3600.0:.2f}h"


def extract_records(rows):
    recs = []
    cur = -1.0
    for r in rows:
        if r["passed"] and r["real_tf"] > cur + 1e-6:
            cur = r["real_tf"]
            recs.append(r)
    return recs


def write_svg(rows, out_path, title):
    W, H = 1280, 780
    passed = [r for r in rows if r["passed"]]
    rejected = [r for r in rows if not r["passed"]]
    records = extract_records(rows)
    max_x = max(1, rows[-1]["eval_idx"]) if rows else 1
    elapsed_tot = rows[-1]["elapsed_s"] if rows else 0.0

    cublas_tfs = [r["cublas_tf"] for r in passed if r["cublas_tf"] > 0]
    cublas_tf = sorted(cublas_tfs)[len(cublas_tfs) // 2] if cublas_tfs else 0.0
    best_row = records[-1] if records else None
    max_tf = max([r["real_tf"] for r in passed] + [cublas_tf * 1.2, 10.0])
    y_max = math.ceil((max_tf * 1.12) / 5.0) * 5.0
    y_min = 0.0

    max_sp = max([r["speedup"] for r in passed] + [2.0])
    sp_max = math.ceil((max_sp * 1.15) * 2.0) / 2.0

    # Layout boxes
    px0, px1 = 92, 1235
    py0, py1 = 95, 445     # Top panel: TFLOPS
    sy0, sy1 = 495, 655    # Bottom panel: Speedup vs cuBLAS

    def tx(x):
        return px0 + (x / max_x) * (px1 - px0)

    def ty_tf(v):
        return py1 - ((v - y_min) / max(y_max - y_min, 1e-6)) * (py1 - py0)

    def ty_sp(v):
        return sy1 - (v / max(sp_max, 1e-6)) * (sy1 - sy0)

    src_colors = {
        "dhmc": "#38bdf8",
        "mut1": "#34d399",
        "mut2": "#a78bfa",
        "xover": "#f472b6",
        "warm": "#facc15",
        "fill": "#94a3b8",
        "rand": "#94a3b8",
    }

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    parts.append("""<style>
      .bg { fill: #0f172a; }
      .panel { fill: #111c33; stroke: #334155; stroke-width: 1.2; }
      .grid { stroke: #1e293b; stroke-width: 1; }
      .title { fill: #f8fafc; font: 700 20px 'DejaVu Sans', 'Segoe UI', sans-serif; }
      .sub { fill: #94a3b8; font: 400 13px 'DejaVu Sans', 'Segoe UI', sans-serif; }
      .lbl { fill: #cbd5e1; font: 600 12px 'DejaVu Sans', 'Segoe UI', sans-serif; }
      .tick { fill: #94a3b8; font: 400 11px 'DejaVu Sans Mono', monospace; }
      .ann { fill: #fde68a; font: 700 11px 'DejaVu Sans Mono', monospace; }
      .foot { fill: #e2e8f0; font: 500 12px 'DejaVu Sans Mono', monospace; }
    </style>""")
    parts.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')

    # Header
    parts.append(f'<text class="title" x="36" y="36">{html.escape(title)}</text>')
    sub = (f"Tier-1 Verified: {len(passed)}/{len(rows)} ({100.0*len(passed)/max(len(rows),1):.1f}%) | "
           f"Elapsed: {fmt_time(elapsed_tot)} | 0B Spill + FP64 Oracle (N=128,137,+193) + L2-Flushed A/B")
    parts.append(f'<text class="sub" x="36" y="58">{html.escape(sub)}</text>')

    # Top panel
    parts.append(f'<rect class="panel" x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" rx="4"/>')
    for yt in nice_ticks(y_min, y_max, 6):
        y = ty_tf(yt)
        parts.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{px0-10}" y="{y+4:.1f}" text-anchor="end">{yt:.0f}</text>')
    parts.append(f'<text class="lbl" x="26" y="{(py0+py1)/2:.1f}" transform="rotate(-90 26 {(py0+py1)/2:.1f})" text-anchor="middle">Verified TFLOPS (FP16 TC)</text>')

    # X ticks (eval_idx at bottom + elapsed time along top)
    xt_vals = nice_ticks(0, max_x, 8)
    for xv in xt_vals:
        x = tx(xv)
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py1}"/>')
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{sy0}" x2="{x:.1f}" y2="{sy1}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{sy1+18}" text-anchor="middle">{int(round(xv))}</text>')
        # Nearest elapsed time for top axis
        if rows:
            idx = min(len(rows) - 1, max(0, int(round(xv)) - 1))
            t_lbl = fmt_time(rows[idx]["elapsed_s"]) if xv > 0 else "0s"
            parts.append(f'<text class="tick" x="{x:.1f}" y="{py0-8}" text-anchor="middle">{t_lbl}</text>')
    parts.append(f'<text class="lbl" x="{(px0+px1)/2:.1f}" y="{sy1+36}" text-anchor="middle">Tier-1 Compiled &amp; Verified Kernel Evaluations (Top Axis: Wall-Clock Time)</text>')

    # cuBLAS baseline reference line
    if cublas_tf > 0:
        yc = ty_tf(cublas_tf)
        parts.append(f'<line x1="{px0}" y1="{yc:.1f}" x2="{px1}" y2="{yc:.1f}" stroke="#ef4444" stroke-width="2" stroke-dasharray="7,5"/>')
        parts.append(f'<text x="{px1-8}" y="{yc-6:.1f}" fill="#fca5a5" font-family="DejaVu Sans Mono, monospace" font-size="11" font-weight="700" text-anchor="end">cuBLAS FP16 TC SDPA Baseline: {cublas_tf:.2f} TFLOPS</text>')

    # Rejected gate ticks along bottom of top panel
    for r in rejected:
        x = tx(r["eval_idx"])
        parts.append(f'<line x1="{x:.1f}" y1="{py1-7}" x2="{x:.1f}" y2="{py1-1}" stroke="#f87171" stroke-opacity="0.45" stroke-width="1.2"/>')

    # Passed scatter dots
    for r in passed:
        x = tx(r["eval_idx"])
        y = ty_tf(r["real_tf"])
        col = src_colors.get(r["source"], "#38bdf8")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}" fill-opacity="0.65"/>')

    # Cumulative highest TFLOPS step curve
    if records:
        pts = []
        for i, rec in enumerate(records):
            x = tx(rec["eval_idx"])
            y = ty_tf(rec["real_tf"])
            if i > 0:
                prev_y = ty_tf(records[i - 1]["real_tf"])
                pts.append(f"{x:.1f},{prev_y:.1f}")
            pts.append(f"{x:.1f},{y:.1f}")
        pts.append(f"{tx(max_x):.1f},{ty_tf(records[-1]['real_tf']):.1f}")
        poly = " ".join(pts)
        # Subtle area fill
        fill_pts = f"{tx(records[0]['eval_idx']):.1f},{py1} " + poly + f" {tx(max_x):.1f},{py1}"
        parts.append(f'<polygon points="{fill_pts}" fill="#f59e0b" fill-opacity="0.10"/>')
        parts.append(f'<polyline points="{poly}" fill="none" stroke="#f59e0b" stroke-width="3"/>')

        # Annotate selected non-overlapping milestones
        last_ann_x = -999.0
        for i, rec in enumerate(records):
            x = tx(rec["eval_idx"])
            y = ty_tf(rec["real_tf"])
            is_last = (i == len(records) - 1)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5.5 if is_last else 4.2}" fill="#fbbf24" stroke="#0f172a" stroke-width="1.5"/>')
            if is_last or (i == 0) or (x - last_ann_x >= 115):
                anchor = "end" if x > px1 - 120 else "start"
                dx_off = -8 if anchor == "end" else 7
                dy_off = -10 if y > py0 + 24 else 16
                lbl = f"{rec['real_tf']:.2f} TF ({rec['speedup']:.2f}x)"
                parts.append(f'<text class="ann" x="{x+dx_off:.1f}" y="{y+dy_off:.1f}" text-anchor="{anchor}">{lbl}</text>')
                last_ann_x = x

    # Legend (top-right inside top panel)
    lx, ly = px0 + 14, py0 + 14
    parts.append(f'<rect x="{lx}" y="{ly}" width="470" height="24" rx="4" fill="#0f172a" fill-opacity="0.82" stroke="#334155"/>')
    legend_items = [
        ("#f59e0b", "Best TFLOPS"),
        ("#38bdf8", "PT-DHMC"),
        ("#34d399", "Mut-1"),
        ("#a78bfa", "Mut-2"),
        ("#f472b6", "Xover"),
        ("#facc15", "Warm"),
        ("#f87171", "Rejected"),
    ]
    cx_l = lx + 12
    for col, name in legend_items:
        parts.append(f'<circle cx="{cx_l}" cy="{ly+12}" r="4" fill="{col}"/>')
        parts.append(f'<text class="tick" x="{cx_l+8}" y="{ly+16}">{name}</text>')
        cx_l += 14 + len(name) * 7 + 8

    # Bottom panel: Speedup vs cuBLAS
    parts.append(f'<rect class="panel" x="{px0}" y="{sy0}" width="{px1-px0}" height="{sy1-sy0}" rx="4"/>')
    for st in nice_ticks(0.0, sp_max, 4):
        y = ty_sp(st)
        parts.append(f'<line class="grid" x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{px0-10}" y="{y+4:.1f}" text-anchor="end">{st:.1f}x</text>')
    y1x = ty_sp(1.0)
    parts.append(f'<line x1="{px0}" y1="{y1x:.1f}" x2="{px1}" y2="{y1x:.1f}" stroke="#ef4444" stroke-width="1.4" stroke-dasharray="5,4"/>')
    parts.append(f'<text class="lbl" x="26" y="{(sy0+sy1)/2:.1f}" transform="rotate(-90 26 {(sy0+sy1)/2:.1f})" text-anchor="middle">Speedup vs cuBLAS</text>')

    for r in passed:
        x = tx(r["eval_idx"])
        y = ty_sp(r["speedup"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="#2dd4bf" fill-opacity="0.50"/>')

    if records:
        spts = []
        best_sp_so_far = 0.0
        for i, rec in enumerate(records):
            x = tx(rec["eval_idx"])
            sp_v = max(best_sp_so_far, rec["speedup"])
            if i > 0:
                spts.append(f"{x:.1f},{ty_sp(best_sp_so_far):.1f}")
            best_sp_so_far = sp_v
            spts.append(f"{x:.1f},{ty_sp(best_sp_so_far):.1f}")
        spts.append(f"{tx(max_x):.1f},{ty_sp(best_sp_so_far):.1f}")
        parts.append(f'<polyline points="{" ".join(spts)}" fill="none" stroke="#10b981" stroke-width="2.6"/>')

    # Footer summary box
    parts.append(f'<rect x="36" y="704" width="{W-72}" height="60" rx="6" fill="#111c33" stroke="#334155"/>')
    if best_row:
        line1 = (f"PEAK CONFIRMED: {best_row['real_tf']:.2f} TFLOPS ({best_row['real_ms']:.3f} ms) | "
                 f"{best_row['speedup']:.2f}x cuBLAS ({best_row['cublas_tf']:.2f} TF) | "
                 f"regs={best_row['regs']} | spill=0B | err={best_row['err_aligned']:.1e}/{best_row['err_nondiv']:.1e} | "
                 f"found @ eval #{best_row['eval_idx']} ({fmt_time(best_row['elapsed_s'])})")
        line2 = f"BEST GENOME: {best_row['genome']}"
    else:
        line1 = "No verified Tier-1 candidate recorded yet."
        line2 = ""
    parts.append(f'<text class="foot" x="52" y="728">{html.escape(line1)}</text>')
    parts.append(f'<text class="tick" x="52" y="750">{html.escape(line2)}</text>')
    parts.append('</svg>')

    with open(out_path, "w") as f:
        f.write("\n".join(parts))


def write_png(rows, out_path, title):
    W, H = 1280, 760
    cv = Canvas(W, H, bg=(15, 23, 42))
    passed = [r for r in rows if r["passed"]]
    rejected = [r for r in rows if not r["passed"]]
    records = extract_records(rows)
    max_x = max(1, rows[-1]["eval_idx"]) if rows else 1
    elapsed_tot = rows[-1]["elapsed_s"] if rows else 0.0

    cublas_tfs = [r["cublas_tf"] for r in passed if r["cublas_tf"] > 0]
    cublas_tf = sorted(cublas_tfs)[len(cublas_tfs) // 2] if cublas_tfs else 0.0
    best_row = records[-1] if records else None
    max_tf = max([r["real_tf"] for r in passed] + [cublas_tf * 1.2, 10.0])
    y_max = math.ceil((max_tf * 1.12) / 5.0) * 5.0
    max_sp = max([r["speedup"] for r in passed] + [2.0])
    sp_max = math.ceil((max_sp * 1.15) * 2.0) / 2.0

    px0, px1 = 92, 1235
    py0, py1 = 90, 440
    sy0, sy1 = 488, 642

    def tx(x):
        return px0 + (x / max_x) * (px1 - px0)

    def ty_tf(v):
        return py1 - (v / max(y_max, 1e-6)) * (py1 - py0)

    def ty_sp(v):
        return sy1 - (v / max(sp_max, 1e-6)) * (sy1 - sy0)

    # Title
    cv.draw_text(36, 20, title[:95], (248, 250, 252), scale=2)
    sub = (f"Verified: {len(passed)}/{len(rows)} ({100.0*len(passed)/max(len(rows),1):.1f}%) | "
           f"Elapsed: {fmt_time(elapsed_tot)} | 0B Spill + FP64 Oracle + L2-Flushed A/B")
    cv.draw_text(36, 46, sub[:120], (148, 163, 184), scale=1)

    # Panel backgrounds
    cv.fill_rect(px0, py0, px1, py1, (17, 28, 51))
    cv.draw_rect(px0, py0, px1, py1, (51, 65, 85))
    cv.fill_rect(px0, sy0, px1, sy1, (17, 28, 51))
    cv.draw_rect(px0, sy0, px1, sy1, (51, 65, 85))

    # Grid + Y ticks
    for yt in nice_ticks(0.0, y_max, 6):
        y = int(round(ty_tf(yt)))
        cv.draw_line(px0, y, px1, y, (30, 41, 59), 1)
        lbl = f"{yt:4.0f}"
        cv.draw_text(px0 - 34, y - 3, lbl, (148, 163, 184), scale=1)
    cv.draw_text(14, py0 + 8, "TFLOPS", (203, 213, 225), scale=1)

    for st in nice_ticks(0.0, sp_max, 4):
        y = int(round(ty_sp(st)))
        cv.draw_line(px0, y, px1, y, (30, 41, 59), 1)
        lbl = f"{st:4.1f}x"
        cv.draw_text(px0 - 40, y - 3, lbl, (148, 163, 184), scale=1)
    cv.draw_text(14, sy0 + 8, "SPEEDUP", (203, 213, 225), scale=1)

    # X ticks + top elapsed time ticks
    for xv in nice_ticks(0, max_x, 8):
        x = int(round(tx(xv)))
        cv.draw_line(x, py0, x, py1, (30, 41, 59), 1)
        cv.draw_line(x, sy0, x, sy1, (30, 41, 59), 1)
        cv.draw_text(x - 10, sy1 + 8, str(int(round(xv))), (148, 163, 184), scale=1)
        if rows:
            idx = min(len(rows) - 1, max(0, int(round(xv)) - 1))
            t_lbl = fmt_time(rows[idx]["elapsed_s"]) if xv > 0 else "0s"
            cv.draw_text(x - 12, py0 - 14, t_lbl, (148, 163, 184), scale=1)
    cv.draw_text(420, sy1 + 24, "Tier-1 Verified Kernel Evaluations (Top Axis: Wall-Clock Time)", (203, 213, 225), scale=1)

    # cuBLAS baseline
    if cublas_tf > 0:
        yc = int(round(ty_tf(cublas_tf)))
        cv.draw_line(px0, yc, px1, yc, (239, 68, 68), 2, dashed=True)
        cv.draw_text(px1 - 245, yc - 12, f"cuBLAS FP16 TC Baseline: {cublas_tf:.2f} TF", (252, 165, 165), scale=1)
    y1x = int(round(ty_sp(1.0)))
    cv.draw_line(px0, y1x, px1, y1x, (239, 68, 68), 1, dashed=True)

    # Rejected markers
    for r in rejected:
        x = int(round(tx(r["eval_idx"])))
        cv.draw_line(x, py1 - 6, x, py1 - 1, (248, 113, 113), 1, alpha=0.55)

    # Passed scatter
    src_rgb = {
        "dhmc": (56, 189, 248),
        "mut1": (52, 211, 153),
        "mut2": (167, 139, 250),
        "xover": (244, 114, 182),
        "warm": (250, 204, 21),
    }
    for r in passed:
        x = tx(r["eval_idx"])
        cv.draw_circle(x, ty_tf(r["real_tf"]), 3, src_rgb.get(r["source"], (56, 189, 248)), alpha=0.72)
        cv.draw_circle(x, ty_sp(r["speedup"]), 2, (45, 212, 191), alpha=0.55)

    # Best step curve (TFLOPS + Speedup)
    if records:
        prev_x, prev_y = None, None
        prev_sy = None
        best_sp = 0.0
        last_ann_x = -999
        for i, rec in enumerate(records):
            x = tx(rec["eval_idx"])
            y = ty_tf(rec["real_tf"])
            best_sp = max(best_sp, rec["speedup"])
            sy = ty_sp(best_sp)
            if prev_x is not None:
                cv.draw_line(prev_x, prev_y, x, prev_y, (245, 158, 11), 3)
                cv.draw_line(x, prev_y, x, y, (245, 158, 11), 3)
                cv.draw_line(prev_x, prev_sy, x, prev_sy, (16, 185, 129), 3)
                cv.draw_line(x, prev_sy, x, sy, (16, 185, 129), 3)
            prev_x, prev_y, prev_sy = x, y, sy
        cv.draw_line(prev_x, prev_y, tx(max_x), prev_y, (245, 158, 11), 3)
        cv.draw_line(prev_x, prev_sy, tx(max_x), prev_sy, (16, 185, 129), 3)

        for i, rec in enumerate(records):
            x = tx(rec["eval_idx"])
            y = ty_tf(rec["real_tf"])
            is_last = (i == len(records) - 1)
            cv.draw_circle(x, y, 5 if is_last else 4, (251, 191, 36))
            if is_last or i == 0 or (x - last_ann_x >= 135):
                lbl = f"{rec['real_tf']:.2f} TF ({rec['speedup']:.2f}x)"
                tx_pos = int(x - len(lbl) * 6 - 6) if x > px1 - 150 else int(x + 8)
                ty_pos = int(y - 12) if y > py0 + 22 else int(y + 10)
                cv.draw_text(tx_pos, ty_pos, lbl, (253, 230, 138), scale=1)
                last_ann_x = x

    # Footer box
    cv.fill_rect(36, 686, W - 36, 744, (17, 28, 51))
    cv.draw_rect(36, 686, W - 36, 744, (51, 65, 85))
    if best_row:
        l1 = (f"PEAK: {best_row['real_tf']:.2f} TFLOPS ({best_row['real_ms']:.3f} ms) | "
              f"{best_row['speedup']:.2f}x cuBLAS ({best_row['cublas_tf']:.2f} TF) | "
              f"regs={best_row['regs']} spill=0B err={best_row['err_aligned']:.1e}/{best_row['err_nondiv']:.1e} "
              f"@ eval #{best_row['eval_idx']} ({fmt_time(best_row['elapsed_s'])})")
        l2 = f"GENOME: {best_row['genome']}"
        cv.draw_text(48, 698, l1[:195], (226, 232, 240), scale=1)
        cv.draw_text(48, 720, l2[:195], (148, 163, 184), scale=1)
    else:
        cv.draw_text(48, 708, "No verified Tier-1 candidate recorded yet.", (226, 232, 240), scale=1)

    cv.save_png(out_path)


def print_ascii(rows, title):
    passed = [r for r in rows if r["passed"]]
    records = extract_records(rows)
    if not rows:
        print("No data yet.")
        return
    W, H = 72, 16
    max_x = max(1, rows[-1]["eval_idx"])
    cublas_tfs = [r["cublas_tf"] for r in passed if r["cublas_tf"] > 0]
    cublas_tf = sorted(cublas_tfs)[len(cublas_tfs) // 2] if cublas_tfs else 0.0
    max_tf = max([r["real_tf"] for r in passed] + [cublas_tf * 1.1, 10.0]) * 1.05
    grid = [[' ' for _ in range(W)] for _ in range(H)]

    def gx(x):
        return min(W - 1, max(0, int(round((x / max_x) * (W - 1)))))

    def gy(v):
        return min(H - 1, max(0, H - 1 - int(round((v / max(max_tf, 1e-6)) * (H - 1)))))

    if cublas_tf > 0:
        cy = gy(cublas_tf)
        for x in range(W):
            grid[cy][x] = '-'
    for r in passed:
        grid[gy(r["real_tf"])][gx(r["eval_idx"])] = '.'
    if records:
        cur_best = 0.0
        rec_idx = 0
        for col in range(W):
            ev = (col / max(W - 1, 1)) * max_x
            while rec_idx < len(records) and records[rec_idx]["eval_idx"] <= ev + 1e-6:
                cur_best = records[rec_idx]["real_tf"]
                rec_idx += 1
            if cur_best > 0:
                grid[gy(cur_best)][col] = '#'
        for rec in records:
            grid[gy(rec["real_tf"])][gx(rec["eval_idx"])] = '*'

    print(f"\n=== {title} ===")
    print(f"Verified: {len(passed)}/{len(rows)} | Elapsed: {fmt_time(rows[-1]['elapsed_s'])} | cuBLAS: {cublas_tf:.2f} TF")
    for i, row in enumerate(grid):
        val = max_tf * (1.0 - i / (H - 1))
        print(f"{val:5.1f} TF |{''.join(row)}|")
    print("         +" + "-" * W + "+")
    print(f"          1{' ' * (W - 12)}eval #{max_x:<6d}")
    print("  Legend: # = best TFLOPS curve, * = new record, . = verified eval, - = cuBLAS baseline")
    if records:
        print("\nRecord Progression Milestones:")
        for rec in records:
            print(f"  eval #{rec['eval_idx']:4d} ({fmt_time(rec['elapsed_s']):>6s}) [{rec['source']:5s}] "
                  f"{rec['real_tf']:6.2f} TF ({rec['real_ms']:.3f} ms, {rec['speedup']:.2f}x cuBLAS) "
                  f"regs={rec['regs']:3d} | {rec['genome']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--out-prefix", default="plots/evolution")
    ap.add_argument("--title", default="CuBean PT-DHMC Volta FlashAttention-2 Evolution")
    ap.add_argument("--ascii", action="store_true")
    args = ap.parse_args()

    rows = load_history(args.csv_path)
    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if rows:
        write_svg(rows, args.out_prefix + "_curve.svg", args.title)
        write_png(rows, args.out_prefix + "_curve.png", args.title)
    if args.ascii:
        print_ascii(rows, args.title)


if __name__ == "__main__":
    main()
