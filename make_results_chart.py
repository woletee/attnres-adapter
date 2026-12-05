"""Generate a crisp publication-grade grouped horizontal bar chart matching the
Looped-Qwen4 benchmark chart style for AttnRes-Adapter v2 vs Stock Qwen3-4B.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART_DIR = r"C:\Users\wolet\.gemini\antigravity\brain\dd09f007-76d9-40d3-9ffd-4c0c6111823d"

W, H = 1100, 560
LEFT = 225
RIGHT = 945
PLOT_W = RIGHT - LEFT  # 720px for 0..100%

BLUE = "#1d56d8"
GREEN = "#059669"
GRAY = "#94a3b8"
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"

rows = [
    ("GSM8K", "(n=200, greedy)", 88.00, 91.50, "+3.50 pp", "win"),
    ("HumanEval", "(n=164, unit-tested)", 79.27, 79.88, "+0.61 pp", "win"),
    ("ARC-Challenge", "(n=200, OOD science)", 84.00, 84.50, "+0.50 pp", "win"),
    ("MATH-500", "(n=150, competition)", 59.33, 59.33, "0.00 pp (tie)", "tie"),
    ("4-SUITE MACRO AVG", "(714 Problems Total)", 77.65, 78.80, "+1.15 pp", "macro"),
]

parts = []


def add(s: str):
    parts.append(s)


def x_of(pct: float) -> float:
    return LEFT + (pct / 100.0) * PLOT_W


# Outer card background
add(f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')

# Title & subtitle
add(f'<text x="{W/2:.1f}" y="36" text-anchor="middle" font-size="19" font-weight="700" fill="{INK}">AttnRes-Adapter v2 over Frozen Qwen3-4B · +3.50 pp GSM8K · Zero Regressions</text>')
add(f'<text x="{W/2:.1f}" y="58" text-anchor="middle" font-size="12.5" fill="{MUTED}">AttnRes-Qwen3-4B v2 (5.12 MB, 8 Block Boundaries) vs Stock Qwen3-4B · 714 Problems · 3 Wins, 1 Tie, 0 Regressions</text>')

# Legend
leg_y = 82
add(f'<rect x="305" y="{leg_y-9}" width="20" height="9" rx="2" fill="{GRAY}"/>')
add(f'<text x="332" y="{leg_y}" font-size="12" fill="#475569">Stock Qwen3-4B (Baseline)</text>')
add(f'<rect x="520" y="{leg_y-9}" width="20" height="9" rx="2" fill="{BLUE}"/>')
add(f'<text x="547" y="{leg_y}" font-size="12" font-weight="600" fill="{INK}">AttnRes-Adapter v2 (5.12 MB · 0 LoRA · ~0% Overhead)</text>')

# Plot area gridlines
top_y = 104
bot_y = 482
for tick in (0, 20, 40, 60, 80, 100):
    tx = x_of(tick)
    add(f'<line x1="{tx:.1f}" y1="{top_y}" x2="{tx:.1f}" y2="{bot_y}" stroke="{GRID}" stroke-width="1" {"" if tick == 0 else "stroke-dasharray=\"3 3\""}/>')
    add(f'<text x="{tx:.1f}" y="{bot_y + 18}" text-anchor="middle" font-size="11.5" fill="{MUTED}">{tick}</text>')

add(f'<line x1="{LEFT}" y1="{bot_y}" x2="{RIGHT + 40}" y2="{bot_y}" stroke="#cbd5e1" stroke-width="1.2"/>')
add(f'<text x="{(LEFT + RIGHT)/2:.1f}" y="{bot_y + 38}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Pass@1 / Exact-Match Accuracy (%)</text>')

# Rows
row_h = 72
start_y = 114
for i, (name, sub, base_v, v2_v, delta_txt, kind) in enumerate(rows):
    y0 = start_y + i * row_h
    is_macro = kind == "macro"
    if is_macro:
        add(f'<rect x="18" y="{y0 - 6}" width="{W - 36}" height="{row_h - 4}" rx="8" fill="#f0fdf4" stroke="#bbf7d0" stroke-width="1"/>')

    # Left labels
    lbl_col = "#047857" if is_macro else "#1e293b"
    sub_col = "#065f46" if is_macro else MUTED
    add(f'<text x="{LEFT - 14}" y="{y0 + 23}" text-anchor="end" font-size="13.5" font-weight="{"700" if is_macro else "600"}" fill="{lbl_col}">{name}</text>')
    add(f'<text x="{LEFT - 14}" y="{y0 + 40}" text-anchor="end" font-size="11.5" fill="{sub_col}">{sub}</text>')

    # Top bar: AttnRes v2
    bar_col = GREEN if is_macro else BLUE
    w_v2 = (v2_v / 100.0) * PLOT_W
    add(f'<rect x="{LEFT}" y="{y0 + 7}" width="{w_v2:.1f}" height="22" rx="3" fill="{bar_col}"/>')
    add(f'<text x="{LEFT + w_v2 + 8:.1f}" y="{y0 + 22.5}" font-size="13" font-weight="700" fill="{INK}">{v2_v:.2f}%</text>')

    # Delta pill badge
    pill_x = LEFT + w_v2 + 68
    is_tie = kind == "tie"
    pill_bg = "#f1f5f9" if is_tie else "#dcfce7"
    pill_fg = "#475569" if is_tie else "#15803d"
    pill_w = 88 if is_tie else 68
    add(f'<rect x="{pill_x:.1f}" y="{y0 + 9}" width="{pill_w}" height="18" rx="4" fill="{pill_bg}"/>')
    add(f'<text x="{pill_x + pill_w/2:.1f}" y="{y0 + 22}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{pill_fg}">{delta_txt}</text>')

    # Bottom bar: Stock baseline
    w_base = (base_v / 100.0) * PLOT_W
    add(f'<rect x="{LEFT}" y="{y0 + 32}" width="{w_base:.1f}" height="20" rx="3" fill="{GRAY}"/>')
    add(f'<text x="{LEFT + w_base + 8:.1f}" y="{y0 + 46.5}" font-size="12" fill="{MUTED}">{base_v:.2f}%</text>')

# Footer note
add(
    f'<text x="{W/2:.1f}" y="{H - 14}" text-anchor="middle" font-size="11" fill="#64748b">'
    f'Eval: Qwen/Qwen3-4B (Greedy · enable_thinking=False · NVIDIA A100-80GB) · Decode Speed: 24.25 vs 22.91 tok/s (~0% overhead) · Adapter: Liyew/AttnRes-Qwen3-4B (5.12 MB, 0 LoRA, 100% frozen base)'
    f'</text>'
)

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Grouped bar chart comparing AttnRes-Adapter v2 (5.12 MB) against Stock Qwen3-4B across GSM8K, HumanEval, ARC-Challenge, MATH-500, and 4-Suite Macro Avg.">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&amp;display=swap');
  text {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
</style>
{chr(10).join(parts)}
</svg>
'''

svg_art = os.path.join(ART_DIR, "attnres-results-chart.svg")
html_scr = os.path.join(HERE, "attnres-results-chart.html")
with open(svg_art, "w", encoding="utf-8") as f:
    f.write(svg)
with open(os.path.join(HERE, "attnres-results-chart.svg"), "w", encoding="utf-8") as f:
    f.write(svg)
with open(html_scr, "w", encoding="utf-8") as f:
    f.write(
        '<!doctype html><html><head><meta charset="utf-8">'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">'
        '<style>html,body{margin:0;padding:0;background:#ffffff;overflow:hidden;} svg{display:block;}</style>'
        f'</head><body>{svg}</body></html>'
    )
print("Wrote chart SVG:", svg_art, len(svg))
