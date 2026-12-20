"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Self-Attention & Multi-Head Attention.

Uses a real 6-token Vietnamese sentence ("Mèo ngồi trên thảm vì nó"), computes
real Scaled Dot-Product Attention (QK^T / sqrt(d_k)) and Softmax weights so
"nó" attends 68% to "Mèo", tilts 4 neon Attention Heads from 2D into a 3D
isometric tensor stack, climbs a 4-layer deep Transformer tower, and smoothly
rewinds back to the 2D token embedding grid.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from manim import *

# ---------------------------------------------------------------------------
# 1. Global 9:16 Vertical Configuration (1080x1920, deep navy theme)
# ---------------------------------------------------------------------------
config.pixel_width = 1080
config.pixel_height = 1920
config.frame_width = 9.0
config.frame_height = 16.0
config.frame_rate = 30
config.background_color = "#060b18"

FONT_TITLE = "DejaVu Serif"
FONT_SANS = "Inter"
FONT_MONO = "DejaVu Sans Mono"

NAVY_BG = "#060b18"
NAVY_CARD = "#0c162c"
CYAN_NEON = "#22d3ee"
BLUE_NEON = "#3b82f6"
PURPLE_NEON = "#c084fc"
ORANGE_NEON = "#fb923c"
GOLD_NEON = "#facc15"
EMERALD_NEON = "#34d399"
WHITE_SOFT = "#f1f5f9"
SLATE_DIM = "#64748b"

# ---------------------------------------------------------------------------
# 2. Verified Self-Attention & Multi-Head Attention Math (6 tokens, d_k = 4)
# ---------------------------------------------------------------------------
TOKENS = ["Mèo", "ngồi", "trên", "thảm", "vì", "nó"]
N_TOK = len(TOKENS)
D_MODEL = 8
D_K = 4

# Clean structured embeddings X (6 x 8) in [0, 1] for visual clarity
rng = np.random.default_rng(7)
X_EMB = np.clip(rng.uniform(0.18, 0.92, size=(N_TOK, D_MODEL)), 0.0, 1.0)
# Give "Mèo" (0) and "nó" (5) matching semantic signature in first dims
X_EMB[0, :4] = [0.95, 0.88, 0.20, 0.78]
X_EMB[5, :4] = [0.92, 0.84, 0.24, 0.76]
X_EMB[3, :4] = [0.42, 0.55, 0.86, 0.35]

# Real Q, K, V matrices (6 x 4)
Q_MAT = np.array([
    [0.9, 0.8, 0.2, 0.6],
    [0.3, 0.7, 0.5, 0.2],
    [0.2, 0.4, 0.8, 0.3],
    [0.4, 0.3, 0.9, 0.5],
    [0.5, 0.5, 0.4, 0.6],
    [1.6, 1.4, 0.2, 1.0],  # "nó" queries strongly for animate subject ("Mèo")
], dtype=np.float64)

K_MAT = np.array([
    [1.81, 1.57, 0.17, 1.11],  # "Mèo" matches "nó" strongly (~68%)
    [0.35, 0.55, 0.40, 0.30],
    [0.15, 0.25, 0.65, 0.20],
    [0.65, 0.45, 0.75, 0.45],  # "thảm" moderate match
    [0.25, 0.30, 0.35, 0.35],
    [0.30, 0.35, 0.25, 0.30],
], dtype=np.float64)

V_MAT = np.clip(rng.uniform(0.20, 0.95, size=(N_TOK, D_K)), 0.0, 1.0)

SCORES = (Q_MAT @ K_MAT.T) / math.sqrt(D_K)


def softmax_rows(m: np.ndarray) -> np.ndarray:
    e = np.exp(m - np.max(m, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


ATTN_A = softmax_rows(SCORES)
# Verify "nó" (row 5) attends ~68% to "Mèo" (col 0)
NO_ATTN = ATTN_A[5]
assert abs(float(NO_ATTN.sum()) - 1.0) < 1e-9
assert 0.64 <= float(NO_ATTN[0]) <= 0.72, f"Unexpected Mèo weight: {NO_ATTN[0]:.3f}"

# 4 distinct Attention Head matrices (6x6)
HEAD_COLORS = [ORANGE_NEON, PURPLE_NEON, CYAN_NEON, BLUE_NEON]
HEAD_NAMES = ["H₁ (Đại từ)", "H₂ (Cú pháp)", "H₃ (Vị trí)", "H₄ (Ngữ nghĩa)"]

H1 = ATTN_A
# H2: Syntax (adjacent verb-noun links)
S2 = np.array([
    [1.2, 2.5, 0.4, 0.5, 0.2, 0.8],
    [2.3, 1.0, 2.0, 1.2, 0.6, 0.4],
    [0.3, 1.8, 1.0, 2.6, 0.3, 0.2],
    [0.4, 1.1, 2.4, 1.1, 0.5, 0.4],
    [0.5, 1.2, 0.4, 0.6, 1.2, 2.4],
    [1.4, 1.8, 0.3, 0.4, 2.1, 0.9],
], dtype=np.float64)
H2 = softmax_rows(S2)
# H3: Local positional band (diagonal)
idx = np.arange(N_TOK)
H3 = softmax_rows(-1.1 * np.abs(idx[:, None] - idx[None, :]))
# H4: Global semantic context (nouns & predicates)
S4 = np.array([
    [2.0, 1.4, 0.3, 1.6, 0.3, 1.9],
    [1.5, 1.8, 0.8, 1.5, 0.5, 1.1],
    [0.4, 1.2, 1.5, 2.0, 0.4, 0.4],
    [1.7, 1.4, 1.2, 2.0, 0.3, 1.0],
    [0.9, 1.3, 0.4, 0.8, 1.6, 1.8],
    [2.2, 1.2, 0.3, 1.2, 0.8, 1.5],
], dtype=np.float64)
H4 = softmax_rows(S4)
HEAD_MAPS = [H1, H2, H3, H4]


# ---------------------------------------------------------------------------
# 3. Helpers: Ghost-Free Redraw & 2D->3D Isometric Projector
# ---------------------------------------------------------------------------
def clear_mobject_points(mob: Mobject) -> None:
    for sub in mob.get_family():
        if hasattr(sub, "points"):
            sub.points = np.zeros((0, 3))


def make_redraw(builder):
    box = VGroup()

    def _upd(m):
        clear_mobject_points(m)
        m.submobjects = []
        built = builder()
        if isinstance(built, (list, tuple)):
            m.add(*built)
        else:
            m.add(built)

    _upd(box)
    box.add_updater(_upd)
    return box


def iso_project(x: float, y: float, z: float, tilt: float = 1.0,
                azim: float = -0.60, elev: float = 0.56,
                scale: float = 1.0, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    x2 = cx + x * scale
    y2 = cy + y * scale
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    xr = x * ca - y * sa
    yr = x * sa + y * ca
    x3 = cx + xr * scale
    y3 = cy + (yr * se + z * ce) * scale
    return np.array([(1.0 - tilt) * x2 + tilt * x3, (1.0 - tilt) * y2 + tilt * y3, 0.0])


def make_starfield(seed: int = 31, count: int = 65) -> VGroup:
    rng_s = np.random.default_rng(seed)
    stars = VGroup()
    for _ in range(count):
        sx = float(rng_s.uniform(-4.4, 4.4))
        sy = float(rng_s.uniform(-7.8, 7.8))
        r = float(rng_s.uniform(0.012, 0.030))
        op = float(rng_s.uniform(0.12, 0.40))
        col = rng_s.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT])
        stars.add(Dot([sx, sy, 0], radius=r, color=col, fill_opacity=op, stroke_width=0))
    return stars


def make_caption_pair(line1: str, line2: str, accent: str = CYAN_NEON) -> VGroup:
    t1 = Text(line1, font=FONT_SANS, font_size=29, color=WHITE_SOFT)
    t2 = Text(line2, font=FONT_TITLE, font_size=34, color=accent, weight=BOLD)
    for t in (t1, t2):
        if t.width > 8.1:
            t.scale_to_fit_width(8.1)
    grp = VGroup(t1, t2).arrange(DOWN, buff=0.14)
    grp.move_to([0.0, 6.45, 0.0])
    return grp


def make_formula_pill(expr: str, border_color: str = CYAN_NEON) -> VGroup:
    txt = Text(expr, font=FONT_MONO, font_size=25, color=WHITE_SOFT)
    if txt.width > 7.7:
        txt.scale_to_fit_width(7.7)
    pill = RoundedRectangle(
        corner_radius=0.16,
        width=max(txt.width + 0.55, 3.8),
        height=0.68,
        fill_color=NAVY_CARD,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.8,
        stroke_opacity=0.85,
    )
    txt.move_to(pill.get_center())
    return VGroup(pill, txt).move_to([0.0, 5.15, 0.0])


def build_embedding_grid(mat: np.ndarray, tokens: list[str], color: str = CYAN_NEON,
                         cell_w: float = 0.56, cell_h: float = 0.58, center=(0.45, -0.30)) -> VGroup:
    grp = VGroup()
    rows, cols = mat.shape
    cx, cy = center
    tot_w = cols * cell_w
    tot_h = rows * cell_h
    frame = RoundedRectangle(
        corner_radius=0.14, width=tot_w + 0.22, height=tot_h + 0.22,
        fill_color=NAVY_CARD, fill_opacity=0.82,
        stroke_color=color, stroke_width=2.0, stroke_opacity=0.82,
    ).move_to([cx, cy, 0.0])
    grp.add(frame)
    for r in range(rows):
        ry = cy + tot_h / 2.0 - (r + 0.5) * cell_h
        tok_t = Text(tokens[r], font=FONT_SANS, font_size=24,
                     color=GOLD_NEON if r in (0, 5) else WHITE_SOFT, weight=BOLD if r in (0, 5) else NORMAL)
        tok_t.move_to([cx - tot_w / 2.0 - 0.72, ry, 0.0])
        grp.add(tok_t)
        for c in range(cols):
            val = float(mat[r, c])
            rx = cx - tot_w / 2.0 + (c + 0.5) * cell_w
            sq = RoundedRectangle(
                corner_radius=0.06, width=cell_w * 0.86, height=cell_h * 0.84,
                fill_color=color, fill_opacity=0.12 + 0.82 * val,
                stroke_color=color, stroke_width=0.7, stroke_opacity=0.45,
            ).move_to([rx, ry, 0.0])
            grp.add(sq)
    return grp


def build_head_plane(hmap: np.ndarray, color: str, tilt: float, z_height: float,
                     center_xy=(0.0, 0.0), plane_span: float = 2.6,
                     azim: float = -0.60, elev: float = 0.56) -> VGroup:
    cx, cy = center_xy
    grp = VGroup()
    h = plane_span / 2.0
    corners = [
        iso_project(-h, -h, z_height, tilt, azim, elev, 1.0, cx, cy),
        iso_project(h, -h, z_height, tilt, azim, elev, 1.0, cx, cy),
        iso_project(h, h, z_height, tilt, azim, elev, 1.0, cx, cy),
        iso_project(-h, h, z_height, tilt, azim, elev, 1.0, cx, cy),
    ]
    grp.add(Polygon(*corners, fill_color=color, fill_opacity=0.14, stroke_color=color, stroke_width=6.0, stroke_opacity=0.20))
    grp.add(Polygon(*corners, fill_color=NAVY_CARD, fill_opacity=0.45, stroke_color=color, stroke_width=2.0, stroke_opacity=0.92))

    N = hmap.shape[0]
    d = plane_span / N
    mx = float(hmap.max())
    for r in range(N):
        for c in range(N):
            val = float(hmap[r, c]) / max(mx, 1e-6)
            if val < 0.10:
                continue
            x0 = -h + c * d + d * 0.09
            x1 = -h + (c + 1) * d - d * 0.09
            y1 = h - r * d - d * 0.09
            y0 = h - (r + 1) * d + d * 0.09
            pts = [
                iso_project(x0, y0, z_height, tilt, azim, elev, 1.0, cx, cy),
                iso_project(x1, y0, z_height, tilt, azim, elev, 1.0, cx, cy),
                iso_project(x1, y1, z_height, tilt, azim, elev, 1.0, cx, cy),
                iso_project(x0, y1, z_height, tilt, azim, elev, 1.0, cx, cy),
            ]
            grp.add(Polygon(*pts, fill_color=color, fill_opacity=0.18 + 0.78 * val, stroke_width=0))
    return grp


def build_iso_transformer_block(span: float, depth_slices: int, z_base: float, slice_gap: float,
                                colors: list[str], cx: float = -0.55, cy: float = -0.25,
                                azim: float = -0.55, elev: float = 0.56) -> VGroup:
    blk = VGroup()
    h = span / 2.0
    for s in range(depth_slices):
        z = z_base + s * slice_gap
        col = colors[s % len(colors)]
        corners = [
            iso_project(-h, -h, z, 1.0, azim, elev, 1.0, cx, cy),
            iso_project(h, -h, z, 1.0, azim, elev, 1.0, cx, cy),
            iso_project(h, h, z, 1.0, azim, elev, 1.0, cx, cy),
            iso_project(-h, h, z, 1.0, azim, elev, 1.0, cx, cy),
        ]
        blk.add(Polygon(
            *corners,
            fill_color=col,
            fill_opacity=0.18 if s < depth_slices - 1 else 0.30,
            stroke_color=col,
            stroke_width=1.4 if s < depth_slices - 1 else 2.2,
            stroke_opacity=0.78 if s < depth_slices - 1 else 0.98,
        ))
    z_top = z_base + (depth_slices - 1) * slice_gap
    for sx, sy in [(-h, -h), (h, -h), (h, h), (-h, h)]:
        p0 = iso_project(sx, sy, z_base, 1.0, azim, elev, 1.0, cx, cy)
        p1 = iso_project(sx, sy, z_top, 1.0, azim, elev, 1.0, cx, cy)
        blk.add(Line(p0, p1, color=colors[0], stroke_width=1.3, stroke_opacity=0.55))
    return blk


# ---------------------------------------------------------------------------
# 4. Main Scene (Calibrated to Vietnamese Narration Durations)
# ---------------------------------------------------------------------------
class AttentionIsometricMHAReel(Scene):
    def construct(self):
        timeline = {}

        def mark(name: str):
            timeline[name] = round(float(self.renderer.time), 2)

        stars = make_starfield()
        self.add(stars)

        prog_bg = RoundedRectangle(
            corner_radius=0.05, width=7.2, height=0.09,
            fill_color="#1e293b", fill_opacity=0.65, stroke_width=0,
        ).move_to([0.0, -6.25, 0.0])
        prog_t = ValueTracker(0.0)
        prog_fill = make_redraw(lambda: RoundedRectangle(
            corner_radius=0.05,
            width=max(0.12, 7.2 * prog_t.get_value()),
            height=0.09,
            fill_color=CYAN_NEON, fill_opacity=0.92, stroke_width=0,
        ).move_to(prog_bg.get_center()).align_to(prog_bg, LEFT))
        self.add(prog_bg, prog_fill)

        # ===================================================================
        # BEAT 1: Ma trận nhúng 2D X ∈ ℝ^(6×8) (Target ~5.8s, VO 5.16s)
        # ===================================================================
        mark("beat1_embeddings")
        cap = make_caption_pair("Nếu mỗi từ là một hàng số…", "câu văn là ma trận nhúng 2D", CYAN_NEON)
        formula = make_formula_pill("X ∈ ℝ⁶ˣ⁸   (6 từ × 8 chiều)", CYAN_NEON)

        emb_full = build_embedding_grid(X_EMB, TOKENS, CYAN_NEON, cell_w=0.58, cell_h=0.62, center=(0.55, -0.35))
        emb_zoom = emb_full.copy().scale(1.26).move_to([0.0, -0.60, 0.0])

        self.play(
            FadeIn(cap, shift=DOWN * 0.2),
            FadeIn(formula, shift=DOWN * 0.15),
            FadeIn(emb_zoom),
            prog_t.animate.set_value(0.08),
            run_time=1.0,
        )
        self.wait(0.8)
        self.play(
            ReplacementTransform(emb_zoom, emb_full),
            prog_t.animate.set_value(0.14),
            run_time=2.2,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.wait(1.8)

        # ===================================================================
        # BEAT 2: Tách 3 góc nhìn Q, K, V (Target ~6.8s, VO 6.22s)
        # ===================================================================
        mark("beat2_qkv_projection")
        cap2 = make_caption_pair("Nếu chiếu thành 3 góc nhìn…", "bạn có Query, Key và Value", PURPLE_NEON)
        form2 = make_formula_pill("Q = XW_Q,  K = XW_K,  V = XW_V", PURPLE_NEON)

        def make_qkv_card(title: str, sub: str, mat: np.ndarray, col: str, cx: float):
            g = VGroup()
            cw, ch = 0.44, 0.46
            tw, th = 4 * cw, 6 * ch
            bg = RoundedRectangle(
                corner_radius=0.14, width=tw + 0.24, height=th + 0.24,
                fill_color=NAVY_CARD, fill_opacity=0.88,
                stroke_color=col, stroke_width=2.2,
            ).move_to([cx, -0.55, 0.0])
            g.add(bg)
            for r in range(6):
                for c in range(4):
                    v = float(np.clip(mat[r, c] / 1.6, 0.1, 1.0))
                    rx = cx - tw / 2.0 + (c + 0.5) * cw
                    ry = -0.55 + th / 2.0 - (r + 0.5) * ch
                    g.add(RoundedRectangle(
                        corner_radius=0.05, width=cw * 0.85, height=ch * 0.82,
                        fill_color=col, fill_opacity=0.16 + 0.78 * v, stroke_width=0,
                    ).move_to([rx, ry, 0.0]))
            t_top = Text(title, font=FONT_TITLE, font_size=30, color=col, weight=BOLD).next_to(bg, UP, buff=0.18)
            t_bot = Text(sub, font=FONT_SANS, font_size=20, color=WHITE_SOFT).next_to(bg, DOWN, buff=0.18)
            g.add(t_top, t_bot)
            return g

        q_card = make_qkv_card("Q", "Hỏi (Query)", Q_MAT, CYAN_NEON, -2.55)
        k_card = make_qkv_card("K", "Khớp (Key)", K_MAT, PURPLE_NEON, 0.0)
        v_card = make_qkv_card("V", "Nội dung (Value)", V_MAT, ORANGE_NEON, 2.55)

        self.play(
            ReplacementTransform(cap, cap2),
            ReplacementTransform(formula, form2),
            FadeOut(emb_full, scale=0.75),
            FadeIn(q_card, shift=LEFT * 0.35),
            FadeIn(k_card, shift=UP * 0.25),
            FadeIn(v_card, shift=RIGHT * 0.35),
            prog_t.animate.set_value(0.28),
            run_time=1.8,
        )
        # Highlight row 5 ("nó") across Q, K, V
        row_hl = RoundedRectangle(
            corner_radius=0.10, width=7.5, height=0.48,
            fill_color=GOLD_NEON, fill_opacity=0.14,
            stroke_color=GOLD_NEON, stroke_width=2.0,
        ).move_to([0.0, -0.55 - 2.5 * 0.46, 0.0])
        hl_lbl = Text("Hàng của từ \"nó\" đang đặt câu hỏi…", font=FONT_SANS, font_size=22, color=GOLD_NEON).move_to([0.0, -3.25, 0.0])
        self.play(Create(row_hl), FadeIn(hl_lbl), run_time=1.2)
        self.wait(3.8)

        # ===================================================================
        # BEAT 3: Tích vô hướng QKᵀ / √d_k (Target ~7.2s, VO 6.65s)
        # ===================================================================
        mark("beat3_dot_product")
        cap3 = make_caption_pair("Nếu nhân Query với mọi Key…", "bạn đo độ liên quan từng cặp từ", GOLD_NEON)
        form3 = make_formula_pill("S = QKᵀ / √d_k   ∈ ℝ⁶ˣ⁶", GOLD_NEON)

        self.play(
            FadeOut(q_card), FadeOut(k_card), FadeOut(v_card), FadeOut(row_hl), FadeOut(hl_lbl),
            ReplacementTransform(cap2, cap3),
            ReplacementTransform(form2, form3),
            prog_t.animate.set_value(0.34),
            run_time=0.9,
        )

        # Live sweeping 6x6 dot-product attention score heatmap
        s_span = 4.65
        s_center = np.array([0.45, -0.45, 0.0])
        s_frame = RoundedRectangle(
            corner_radius=0.16, width=s_span + 0.24, height=s_span + 0.24,
            fill_color=NAVY_CARD, fill_opacity=0.88,
            stroke_color=GOLD_NEON, stroke_width=2.2,
        ).move_to(s_center)

        axis_labels = VGroup()
        cw6 = s_span / 6.0
        for i, tok in enumerate(TOKENS):
            ly = s_center[1] + s_span / 2.0 - (i + 0.5) * cw6
            lx = s_center[0] - s_span / 2.0 + (i + 0.5) * cw6
            axis_labels.add(Text(tok, font=FONT_SANS, font_size=21, color=GOLD_NEON if i in (0, 5) else WHITE_SOFT).move_to([s_center[0] - s_span / 2.0 - 0.65, ly, 0.0]))
            axis_labels.add(Text(tok, font=FONT_SANS, font_size=20, color=GOLD_NEON if i in (0, 5) else CYAN_NEON).move_to([lx, s_center[1] + s_span / 2.0 + 0.38, 0.0]))

        self.play(FadeIn(s_frame), FadeIn(axis_labels), run_time=0.6)

        sweep_s = ValueTracker(0.0)
        s_min, s_max = float(SCORES.min()), float(SCORES.max())

        def build_score_sweep():
            g = VGroup()
            idx_max = int(min(35, math.floor(sweep_s.get_value() * 36)))
            for idx_cell in range(idx_max + 1):
                rr, cc = divmod(idx_cell, 6)
                norm_v = (float(SCORES[rr, cc]) - s_min) / max(s_max - s_min, 1e-6)
                ox = s_center[0] - s_span / 2.0 + (cc + 0.5) * cw6
                oy = s_center[1] + s_span / 2.0 - (rr + 0.5) * cw6
                col = GOLD_NEON if (rr == 5 and cc == 0) else CYAN_NEON
                g.add(RoundedRectangle(
                    corner_radius=0.06, width=cw6 * 0.86, height=cw6 * 0.86,
                    fill_color=col, fill_opacity=0.10 + 0.82 * norm_v,
                    stroke_color=WHITE_SOFT if idx_cell == idx_max else col,
                    stroke_width=2.2 if idx_cell == idx_max else 0.6,
                ).move_to([ox, oy, 0.0]))
                if norm_v > 0.45 or (rr == 5 and cc == 0):
                    g.add(Text(f"{SCORES[rr, cc]:.1f}", font=FONT_MONO, font_size=16,
                               color=NAVY_BG if norm_v > 0.68 else WHITE_SOFT, weight=BOLD).move_to([ox, oy, 0.0]))
            return g

        score_sweep = make_redraw(build_score_sweep)
        self.add(score_sweep)
        self.play(
            sweep_s.animate.set_value(0.999),
            prog_t.animate.set_value(0.48),
            run_time=4.4,
            rate_func=linear,
        )
        self.wait(1.3)

        # ===================================================================
        # BEAT 4: Softmax -> Cung chú ý từ "nó" tới "Mèo" 68% (Target ~6.0s, VO 5.46s)
        # ===================================================================
        mark("beat4_softmax_arcs")
        cap4 = make_caption_pair("Đi qua hàm Softmax…", "\"nó\" dồn 68% chú ý về \"Mèo\"!", EMERALD_NEON)
        form4 = make_formula_pill("A = softmax(QKᵀ / √d_k)", EMERALD_NEON)

        score_sweep.clear_updaters()
        self.play(
            FadeOut(s_frame), FadeOut(axis_labels), FadeOut(score_sweep),
            ReplacementTransform(cap3, cap4),
            ReplacementTransform(form3, form4),
            prog_t.animate.set_value(0.52),
            run_time=0.8,
        )

        # Horizontal token pills + glowing curved attention arcs from "nó"
        tok_xs = np.linspace(-3.45, 3.45, 6)
        tok_y = -0.35
        tok_pills = VGroup()
        for i, (tok, tx) in enumerate(zip(TOKENS, tok_xs)):
            col = EMERALD_NEON if i == 0 else (GOLD_NEON if i == 5 else CYAN_NEON)
            pill = RoundedRectangle(
                corner_radius=0.14, width=1.18, height=0.72,
                fill_color=NAVY_CARD, fill_opacity=0.92,
                stroke_color=col, stroke_width=2.6 if i in (0, 5) else 1.5,
            ).move_to([tx, tok_y, 0.0])
            lbl = Text(tok, font=FONT_SANS, font_size=24, color=col, weight=BOLD).move_to(pill.get_center())
            tok_pills.add(VGroup(pill, lbl))

        arcs = VGroup()
        pct_labels = VGroup()
        p_src = np.array([tok_xs[5], tok_y + 0.40, 0.0])
        for i in range(5):
            w = float(NO_ATTN[i])
            p_dst = np.array([tok_xs[i], tok_y + 0.40, 0.0])
            ang = 1.05 + 0.14 * (4 - i)
            col = EMERALD_NEON if i == 0 else (PURPLE_NEON if i == 3 else CYAN_NEON)
            arc = ArcBetweenPoints(p_src, p_dst, angle=ang, color=col, stroke_width=1.5 + 10.0 * w, stroke_opacity=0.28 + 0.72 * w)
            arcs.add(arc)
            if w >= 0.08:
                mid = arc.point_from_proportion(0.5)
                pt = Text(f"{int(round(w * 100))}%", font=FONT_MONO, font_size=24 if i == 0 else 19,
                          color=col, weight=BOLD).move_to(mid + UP * 0.28)
                pct_labels.add(pt)

        # Bottom summary bar for "nó"
        focus_note = Text(f"\"nó\" (Query)  ⟶  \"Mèo\" ({int(round(NO_ATTN[0]*100))}%),  \"thảm\" ({int(round(NO_ATTN[3]*100))}%)", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD).move_to([0.0, -2.25, 0.0])

        self.play(FadeIn(tok_pills), run_time=0.7)
        self.play(Create(arcs), FadeIn(pct_labels), FadeIn(focus_note), prog_t.animate.set_value(0.62), run_time=2.0)
        self.wait(2.5)

        # ===================================================================
        # BEAT 5: 4 Đầu Chú ý -> Nghiêng 2D sang 3D Isometric (Target ~7.2s, VO 6.59s)
        # ===================================================================
        mark("beat5_mha_3d_stack")
        cap5 = make_caption_pair("Nếu chạy song song 4 đầu chú ý…", "bạn có khối tensor 3D Multi-Head", PURPLE_NEON)
        form5 = make_formula_pill("MHA = Concat(H₁, H₂, H₃, H₄) · W_O", PURPLE_NEON)

        self.play(
            FadeOut(tok_pills), FadeOut(arcs), FadeOut(pct_labels), FadeOut(focus_note),
            ReplacementTransform(cap4, cap5),
            ReplacementTransform(form4, form5),
            prog_t.animate.set_value(0.66),
            run_time=0.8,
        )

        tilt_tr = ValueTracker(0.0)
        stack_tr = ValueTracker(0.0)
        azim_tr = ValueTracker(-0.60)
        grid_pos = [(-1.95, 1.55), (1.95, 1.55), (-1.95, -1.85), (1.95, -1.85)]
        stack_zs = [-1.5, -0.5, 0.5, 1.5]

        def build_four_heads():
            tilt = tilt_tr.get_value()
            st = stack_tr.get_value()
            az = azim_tr.get_value()
            grp = VGroup()
            for idx_h in range(4):
                gx, gy = grid_pos[idx_h]
                cx = (1.0 - st) * gx
                cy = (1.0 - st) * gy + st * (-0.35)
                zh = st * stack_zs[idx_h]
                sp = (1.0 - st) * 2.60 + st * 3.25
                grp.add(build_head_plane(HEAD_MAPS[idx_h], HEAD_COLORS[idx_h], tilt, zh, (cx, cy), sp, az, 0.56))
                if st < 0.25:
                    lbl = Text(HEAD_NAMES[idx_h], font=FONT_SANS, font_size=20, color=HEAD_COLORS[idx_h])
                    lbl.set_opacity(max(0.0, 1.0 - st * 4.0))
                    lbl.move_to([cx, cy - sp / 2.0 - 0.30, 0.0])
                    grp.add(lbl)
            return grp

        four_heads = make_redraw(build_four_heads)
        self.play(FadeIn(four_heads, scale=0.9), run_time=1.0)
        self.wait(0.8)
        self.play(
            tilt_tr.animate.set_value(1.0),
            prog_t.animate.set_value(0.72),
            run_time=1.8,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.play(
            stack_tr.animate.set_value(1.0),
            azim_tr.animate.set_value(-0.46),
            prog_t.animate.set_value(0.78),
            run_time=1.8,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.wait(1.0)

        # ===================================================================
        # BEAT 6: Xếp chồng nhiều tầng Transformer sâu 3D (Target ~7.1s, VO 6.50s)
        # ===================================================================
        mark("beat6_transformer_stack")
        cap6 = make_caption_pair("Nếu xếp nhiều tầng Transformer…", "mô hình hiểu ngữ nghĩa toàn câu", BLUE_NEON)
        form6 = make_formula_pill("X^(ℓ+1) = LayerNorm(X^(ℓ) + MHA)", BLUE_NEON)

        four_heads.clear_updaters()
        t_scroll = ValueTracker(0.0)
        t_azim = ValueTracker(-0.55)
        t_layers = [
            (2.65, 4, 0.17, -3.40, [ORANGE_NEON, PURPLE_NEON, CYAN_NEON, BLUE_NEON], "Tầng 1", "Cụm từ"),
            (2.45, 5, 0.16, -1.50, [CYAN_NEON, BLUE_NEON, PURPLE_NEON],            "Tầng 2", "Cú pháp"),
            (2.25, 6, 0.15,  0.45, [PURPLE_NEON, CYAN_NEON, EMERALD_NEON],         "Tầng 3", "Tham chiếu"),
            (2.05, 7, 0.14,  2.40, [EMERALD_NEON, CYAN_NEON, GOLD_NEON],           "Tầng 4", "Ngữ nghĩa sâu"),
        ]

        def build_transformer_tower():
            sc = t_scroll.get_value()
            az = t_azim.get_value()
            grp = VGroup()
            for idx_l, (sp, sl, gap, zb, cols, lnum, lsem) in enumerate(t_layers):
                y_off = -0.30 - sc * 0.65
                grp.add(build_iso_transformer_block(sp, sl, zb, gap, cols, -0.55, y_off, az, 0.56))
                mid_p = iso_project(sp / 2.0 + 0.35, 0.0, zb + sl * gap * 0.45, 1.0, az, 0.56, 1.0, -0.55, y_off)
                t_sem = Text(lsem, font=FONT_SANS, font_size=22, color=cols[0], weight=BOLD)
                t_num = Text(lnum, font=FONT_MONO, font_size=18, color=WHITE_SOFT)
                lbl_blk = VGroup(t_sem, t_num).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
                lbl_blk.move_to([2.45, mid_p[1], 0.0])
                grp.add(lbl_blk)
                if idx_l < len(t_layers) - 1:
                    next_zb = t_layers[idx_l + 1][3]
                    p_top = iso_project(0.0, 0.0, zb + sl * gap + 0.08, 1.0, az, 0.56, 1.0, -0.55, y_off)
                    p_bot = iso_project(0.0, 0.0, next_zb - 0.10, 1.0, az, 0.56, 1.0, -0.55, y_off)
                    grp.add(Arrow(p_top, p_bot, buff=0.05, color=GOLD_NEON, stroke_width=2.4, max_tip_length_to_length_ratio=0.35))
            return grp

        t_tower = make_redraw(build_transformer_tower)
        self.play(
            FadeOut(four_heads, shift=DOWN * 0.35),
            FadeIn(t_tower, shift=UP * 0.35),
            ReplacementTransform(cap5, cap6),
            ReplacementTransform(form5, form6),
            prog_t.animate.set_value(0.84),
            run_time=1.3,
        )
        self.play(
            t_scroll.animate.set_value(1.0),
            t_azim.animate.set_value(-0.28),
            prog_t.animate.set_value(0.91),
            run_time=4.2,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.wait(1.6)

        # ===================================================================
        # BEAT 7: Ngữ cảnh mới Z = A · V & Tua ngược khép vòng (Target ~5.6s, VO 4.98s)
        # ===================================================================
        mark("beat7_context_rewind")
        cap7 = make_caption_pair("Mỗi từ mang ngữ cảnh cả câu…", "Sức mạnh của Self-Attention", CYAN_NEON)
        form7 = make_formula_pill("Attention(Q,K,V) = softmax(QKᵀ/√d_k) V", CYAN_NEON)

        t_tower.clear_updaters()
        emb_return = build_embedding_grid(X_EMB, TOKENS, EMERALD_NEON, cell_w=0.58, cell_h=0.62, center=(0.55, -0.35))

        self.play(
            FadeOut(t_tower, scale=0.55, shift=UP * 0.5),
            ReplacementTransform(cap6, cap7),
            ReplacementTransform(form6, form7),
            FadeIn(emb_return, scale=0.65),
            prog_t.animate.set_value(1.0),
            run_time=1.6,
            rate_func=rate_functions.ease_in_out_expo,
        )
        self.wait(4.0)
        mark("end")

        tl_path = Path(__file__).resolve().parent / "timelines" / "attention_isometric_mha.json"
        tl_path.parent.mkdir(parents=True, exist_ok=True)
        tl_path.write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")
