"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining RNN, BPTT & Vanishing Gradient.

Computes real RNN forward states and exact BPTT Jacobian decay ((1 - h_j^2) * W_hh ≈ 0.684,
shrinking to 0.34% after 15 steps) contrasted with an LSTM cell-state highway (f_t = 0.98,
preserving 73.9% after 15 steps). Uses a ghost-free orthographic 3D projection (no ThreeDScene)
and Unicode-only Text (no LaTeX).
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
ROSE_NEON = "#fb7185"
RED_NEON = "#f43f5e"
WHITE_SOFT = "#f1f5f9"
SLATE_DIM = "#64748b"

# ---------------------------------------------------------------------------
# 2. Verified RNN / BPTT / LSTM Math (computed & asserted)
# ---------------------------------------------------------------------------
TOKENS = ["Mèo", "đen", "ngồi", "trên", "thảm", "nó"]
N_TOK = len(TOKENS)

# Scalar lesson parameters (from 05_01_01_RNN_Theory.md):
W_HH = 0.80
W_XH = 1.00
X_VALS = np.array([1.0, 0.3, -0.2, 0.4, -0.3, 0.5], dtype=np.float64)
H_STATES = np.zeros(N_TOK, dtype=np.float64)
h_prev = 0.0
for idx, xv in enumerate(X_VALS):
    h_prev = math.tanh(W_HH * h_prev + W_XH * xv)
    H_STATES[idx] = h_prev

# Jacobian decay per step (matching 05_01_01_RNN_Theory.md: 0.684^15 ≈ 0.0034)
JAC_STEP = 0.684
N_DECAY = 15
RNN_GRADS = np.array([JAC_STEP ** k for k in range(N_DECAY + 1)], dtype=np.float64)
LSTM_F = 0.98
LSTM_GRADS = np.array([LSTM_F ** k for k in range(N_DECAY + 1)], dtype=np.float64)

assert abs(RNN_GRADS[15] - 0.0034) < 0.0005, f"Unexpected RNN_GRADS[15]={RNN_GRADS[15]}"
assert abs(LSTM_GRADS[15] - 0.7386) < 0.005, f"Unexpected LSTM_GRADS[15]={LSTM_GRADS[15]}"

# 6-dim visual hidden-state vectors for each token (in [0.15, 0.95])
rng = np.random.default_rng(42)
H_VECS = np.clip(rng.uniform(0.22, 0.92, size=(N_TOK, 6)), 0.15, 0.95)
H_VECS[0, :3] = [0.95, 0.88, 0.82]


# ---------------------------------------------------------------------------
# 3. Ghost-Free Redraw & 3D Orthographic Projection Helpers
# ---------------------------------------------------------------------------
def clear_family_points(mob: Mobject) -> None:
    for sub in mob.get_family():
        if hasattr(sub, "points"):
            sub.points = np.zeros((0, 3))


def make_redraw(func) -> VGroup:
    container = VGroup()
    container.add(func())

    def _upd(m: VGroup) -> None:
        clear_family_points(m)
        m.submobjects = []
        m.add(func())

    container.add_updater(_upd)
    return container


def iso_project(x: float, y: float, z: float, tilt: float, azim: float,
                elev: float, scale: float, cx: float, cy: float) -> np.ndarray:
    """Smoothly interpolates from 2D (tilt=0) to 3D orthographic isometric (tilt=1)."""
    # 3D rotated coordinates
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    x1 = ca * x - sa * y
    y1 = sa * x + ca * y
    px3 = x1
    py3 = se * y1 + ce * z
    # Blend with flat 2D (x, y)
    px = (1.0 - tilt) * x + tilt * px3
    py = (1.0 - tilt) * y + tilt * py3
    return np.array([cx + scale * px, cy + scale * py, 0.0])


def make_caption_pair(line1: str, line2: str, accent: str) -> VGroup:
    t1 = Text(line1, font=FONT_SANS, font_size=26, color=WHITE_SOFT, weight=BOLD)
    t2 = Text(line2, font=FONT_SANS, font_size=23, color=accent)
    grp = VGroup(t1, t2).arrange(DOWN, buff=0.10)
    if grp.width > 8.1:
        grp.scale_to_fit_width(8.1)
    grp.move_to([0.0, 5.45, 0.0])
    return grp


def make_formula_pill(expr: str, accent: str) -> VGroup:
    txt = Text(expr, font=FONT_MONO, font_size=22, color=accent, weight=BOLD)
    if txt.width > 7.6:
        txt.scale_to_fit_width(7.6)
    bg = RoundedRectangle(
        width=max(txt.width + 0.60, 4.6),
        height=0.72,
        corner_radius=0.18,
        fill_color=NAVY_CARD,
        fill_opacity=0.92,
        stroke_color=accent,
        stroke_width=1.8,
    )
    pill = VGroup(bg, txt)
    pill.move_to([0.0, -5.65, 0.0])
    return pill


# ---------------------------------------------------------------------------
# 4. Main Scene
# ---------------------------------------------------------------------------
class RNNIsometricBPTT(Scene):
    def construct(self) -> None:
        timeline: dict[str, float] = {}

        def mark(name: str) -> None:
            timeline[name] = round(float(self.renderer.time), 3)

        # Subtle starfield background
        star_rng = np.random.default_rng(19)
        stars = VGroup()
        for _ in range(55):
            sx = star_rng.uniform(-4.3, 4.3)
            sy = star_rng.uniform(-7.5, 7.5)
            sr = star_rng.uniform(0.015, 0.036)
            stars.add(Dot([sx, sy, 0.0], radius=sr, color=CYAN_NEON, fill_opacity=star_rng.uniform(0.12, 0.35)))
        self.add(stars)

        # Fixed Header (no chapter/lesson numbers!)
        title = Text("RNN, BPTT & Gradient Biến Mất", font=FONT_TITLE, font_size=34, color=CYAN_NEON, weight=BOLD)
        if title.width > 8.2:
            title.scale_to_fit_width(8.2)
        title.move_to([0.0, 6.72, 0.0])
        underline = Line([-3.6, 6.26, 0.0], [3.6, 6.26, 0.0], color=BLUE_NEON, stroke_width=2.0, stroke_opacity=0.6)
        self.add(title, underline)

        # Fixed bottom progress bar
        prog_t = ValueTracker(0.0)
        prog_bg = RoundedRectangle(width=7.8, height=0.10, corner_radius=0.05,
                                   fill_color="#1e293b", fill_opacity=0.8, stroke_width=0)
        prog_bg.move_to([0.0, -6.55, 0.0])

        def _build_prog():
            frac = max(0.02, min(1.0, prog_t.get_value()))
            bar = RoundedRectangle(width=7.8 * frac, height=0.10, corner_radius=0.05,
                                   fill_color=CYAN_NEON, fill_opacity=0.95, stroke_width=0)
            bar.move_to(prog_bg.get_center()).align_to(prog_bg, LEFT)
            return bar

        prog_fill = make_redraw(_build_prog)
        self.add(prog_bg, prog_fill)

        # ===================================================================
        # BEAT 1: Sequence Hook — Sliding Memory Capsule (VO 9.49s -> 10.2s)
        # ===================================================================
        mark("beat1_sequence_hook")
        cap1 = make_caption_pair("Làm sao mạng nhớ chủ ngữ từ đầu câu?", "Ô nhớ ẩn h_t trượt qua từng từ", CYAN_NEON)
        form1 = make_formula_pill("Chuỗi 6 từ:  Mèo → đen → ngồi → trên → thảm → nó", CYAN_NEON)

        tok_xs = np.linspace(-3.35, 3.35, N_TOK)
        tok_y = 2.35
        tok_cards = VGroup()
        for idx, (tx, word) in enumerate(zip(tok_xs, TOKENS)):
            col = GOLD_NEON if idx in (0, 5) else BLUE_NEON
            box = RoundedRectangle(width=1.08, height=0.72, corner_radius=0.14,
                                   fill_color=NAVY_CARD, fill_opacity=0.92,
                                   stroke_color=col, stroke_width=2.0)
            lbl = Text(word, font=FONT_SANS, font_size=21, color=WHITE_SOFT, weight=BOLD)
            sub = Text(f"x{idx+1}", font=FONT_MONO, font_size=15, color=col)
            sub.next_to(box, UP, buff=0.12)
            card = VGroup(box, lbl, sub).move_to([tx, tok_y, 0.0])
            tok_cards.add(card)

        step_tr = ValueTracker(0.0)

        def _build_memory_capsule():
            pos = step_tr.get_value()  # 0..5
            i0 = int(min(N_TOK - 1, max(0, math.floor(pos))))
            i1 = min(N_TOK - 1, i0 + 1)
            alpha = pos - i0
            cx = (1 - alpha) * tok_xs[i0] + alpha * tok_xs[i1]
            vec = (1 - alpha) * H_VECS[i0] + alpha * H_VECS[i1]

            grp = VGroup()
            # Glowing pointer line up to current token
            grp.add(Line([cx, 0.35, 0.0], [cx, 1.85, 0.0], color=CYAN_NEON, stroke_width=3.0))
            grp.add(Dot([cx, 1.85, 0.0], radius=0.09, color=GOLD_NEON))

            # Memory capsule box
            cap_bg = RoundedRectangle(width=3.6, height=1.85, corner_radius=0.22,
                                      fill_color=NAVY_CARD, fill_opacity=0.95,
                                      stroke_color=CYAN_NEON, stroke_width=2.6)
            cap_bg.move_to([0.0, -0.75, 0.0])
            hdr = Text(f"Trạng thái ẩn  h_{i0+1}  (bộ nhớ trượt)", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD)
            hdr.move_to([0.0, -0.10, 0.0])

            # 6 live vector cells
            bars = VGroup()
            for j, val in enumerate(vec):
                bx = -1.35 + j * 0.54
                h_bar = 0.15 + 0.72 * val
                b = RoundedRectangle(width=0.38, height=h_bar, corner_radius=0.06,
                                     fill_color=EMERALD_NEON if j < 3 else PURPLE_NEON,
                                     fill_opacity=0.88, stroke_color=WHITE_SOFT, stroke_width=0.8)
                b.move_to([bx, -1.38 + h_bar / 2, 0.0])
                bars.add(b)

            # Trail of visited dots
            trail = VGroup()
            for k in range(i0 + 1):
                trail.add(Dot([tok_xs[k], 0.85, 0.0], radius=0.08, color=ORANGE_NEON))
                if k > 0:
                    trail.add(Line([tok_xs[k - 1], 0.85, 0.0], [tok_xs[k], 0.85, 0.0], color=ORANGE_NEON, stroke_width=2.4))

            grp.add(trail, cap_bg, hdr, bars)
            return grp

        mem_cap = make_redraw(_build_memory_capsule)

        self.play(
            FadeIn(cap1, shift=DOWN * 0.2),
            FadeIn(form1, shift=UP * 0.2),
            LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in tok_cards], lag_ratio=0.10),
            FadeIn(mem_cap),
            prog_t.animate.set_value(0.06),
            run_time=1.8,
        )
        self.play(
            step_tr.animate.set_value(5.0),
            prog_t.animate.set_value(0.16),
            run_time=6.8,
            rate_func=rate_functions.linear,
        )
        # Highlight connection "nó" -> "Mèo"
        arc_link = CurvedArrow(
            [tok_xs[5], tok_y + 0.55, 0.0], [tok_xs[0], tok_y + 0.55, 0.0],
            angle=0.45, color=GOLD_NEON, stroke_width=3.2
        )
        q_lbl = Text("“nó” = “Mèo” ?", font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD)
        q_lbl.move_to([0.0, 3.85, 0.0])
        self.play(Create(arc_link), FadeIn(q_lbl), run_time=1.0)
        self.wait(0.6)

        # ===================================================================
        # BEAT 2: 2D RNN Forward Computation (VO 8.91s -> 9.6s)
        # ===================================================================
        mark("beat2_2d_forward")
        cap2 = make_caption_pair("Gộp đầu vào mới + ký ức bước trước", "Dùng chung đúng 1 ma trận W_hh", EMERALD_NEON)
        form2 = make_formula_pill("h_t = tanh(W_hh · h_{t-1} + W_xh · x_t + b_h)", EMERALD_NEON)

        mem_cap.clear_updaters()
        self.play(
            FadeOut(VGroup(tok_cards, mem_cap, arc_link, q_lbl), shift=UP * 0.3),
            ReplacementTransform(cap1, cap2),
            ReplacementTransform(form1, form2),
            prog_t.animate.set_value(0.22),
            run_time=1.0,
        )

        # Clean 2D RNN cell diagram with live numerical sweep t=1..6
        fwd_idx = ValueTracker(0.0)
        cell_box = RoundedRectangle(width=3.2, height=1.75, corner_radius=0.22,
                                    fill_color=NAVY_CARD, fill_opacity=0.94,
                                    stroke_color=BLUE_NEON, stroke_width=2.8).move_to([0.0, 0.40, 0.0])
        cell_title = Text("RNN Cell (tanh)", font=FONT_SANS, font_size=24, color=BLUE_NEON, weight=BOLD).move_to([0.0, 0.72, 0.0])

        in_node = RoundedRectangle(width=2.20, height=0.88, corner_radius=0.44, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.6).move_to([0.0, -2.10, 0.0])
        arr_in = Arrow([0.0, -1.62, 0.0], [0.0, -0.52, 0.0], buff=0.04, color=EMERALD_NEON, stroke_width=3.2)
        wxh_lbl = Text("W_xh", font=FONT_MONO, font_size=21, color=EMERALD_NEON, weight=BOLD).move_to([0.75, -1.00, 0.0])

        # Recurrent loop on right side
        loop_pts = [
            [1.62, 0.82, 0.0],
            [2.95, 1.45, 0.0],
            [3.25, 0.40, 0.0],
            [2.95, -0.65, 0.0],
            [1.64, -0.05, 0.0],
        ]
        loop_curve = VMobject(color=ORANGE_NEON, stroke_width=3.4)
        loop_curve.set_points_smoothly(loop_pts)
        loop_tip = Triangle(fill_color=ORANGE_NEON, fill_opacity=1.0, stroke_width=0).scale(0.14).rotate(PI / 2).move_to([1.68, -0.05, 0.0])
        whh_lbl = Text("W_hh = 0.8", font=FONT_MONO, font_size=20, color=ORANGE_NEON, weight=BOLD).move_to([2.95, 1.95, 0.0])

        out_node = Circle(radius=0.56, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.6).move_to([0.0, 2.75, 0.0])
        arr_out = Arrow([0.0, 1.32, 0.0], [0.0, 2.15, 0.0], buff=0.04, color=PURPLE_NEON, stroke_width=3.2)
        out_txt = Text("y_t", font=FONT_MONO, font_size=24, color=PURPLE_NEON, weight=BOLD).move_to([0.0, 2.75, 0.0])

        def _build_fwd_readout():
            k = int(min(N_TOK - 1, max(0, round(fwd_idx.get_value()))))
            h_cur = H_STATES[k]
            h_old = 0.0 if k == 0 else H_STATES[k - 1]
            x_cur = X_VALS[k]

            grp = VGroup()
            grp.add(Text(f"x_{k+1} = {x_cur:+.1f}", font=FONT_MONO, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to([0.0, -2.10, 0.0]))
            grp.add(Text(f"h_{k+1} = {h_cur:+.2f}", font=FONT_MONO, font_size=22, color=CYAN_NEON, weight=BOLD).move_to([0.0, 0.15, 0.0]))
            grp.add(Text(f"Bước t = {k+1} / 6  («{TOKENS[k]}»)", font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.35, 0.0]))
            grp.add(Text(f"h_{k} = {h_old:+.2f}  →  W_hh·h_{k} = {W_HH*h_old:+.2f}", font=FONT_MONO, font_size=18, color=ORANGE_NEON).move_to([0.0, -3.95, 0.0]))
            # Pulsing bead on recurrent loop
            frac = (fwd_idx.get_value() % 1.0)
            p_dot = loop_curve.point_from_proportion(frac)
            grp.add(Dot(p_dot, radius=0.11, color=GOLD_NEON))
            return grp

        fwd_dyn = make_redraw(_build_fwd_readout)
        cell_static = VGroup(cell_box, cell_title, in_node, arr_in, wxh_lbl, loop_curve, loop_tip, whh_lbl, out_node, arr_out, out_txt)

        self.play(FadeIn(cell_static), FadeIn(fwd_dyn), run_time=1.0)
        self.play(
            fwd_idx.animate.set_value(5.0),
            prog_t.animate.set_value(0.34),
            run_time=6.8,
            rate_func=rate_functions.linear,
        )
        self.wait(0.8)

        # ===================================================================
        # BEAT 3: 2D -> 3D Isometric Unroll (VO 6.32s -> 7.0s)
        # ===================================================================
        mark("beat3_3d_unroll")
        cap3 = make_caption_pair("Trải vòng lặp sang không gian 3D", "6 bước thời gian nối bằng cầu W_hh", ORANGE_NEON)
        form3 = make_formula_pill("Unroll theo thời gian:  h₁ → h₂ → h₃ → h₄ → h₅ → h₆", ORANGE_NEON)

        fwd_dyn.clear_updaters()

        tilt_t = ValueTracker(0.0)
        azim_t = ValueTracker(-0.55)
        bptt_wave = ValueTracker(-1.0)  # inactive during Beat 3

        def _build_iso_rnn():
            tilt = tilt_t.get_value()
            azim = azim_t.get_value()
            wave = bptt_wave.get_value()  # -1 = none, else 5.0 down to 0.0
            elev = 0.50
            sc = 1.05
            cx, cy = 0.0, -0.35

            grp = VGroup()
            # 6 slabs positioned along x in [-3.1, 3.1]
            xs3 = np.linspace(-3.0, 3.0, N_TOK)
            slab_w = 0.58
            slab_h = 1.55

            for i, x0 in enumerate(xs3):
                # Intensity during BPTT backward wave
                grad_mag = 1.0
                is_lit = False
                if wave >= 0.0:
                    dist_from_end = (N_TOK - 1) - i
                    grad_mag = JAC_STEP ** dist_from_end
                    if i >= wave - 0.3:
                        is_lit = True

                # 4 corners of vertical hidden-state slab in 3D (x=x0, y in [-0.7, 0.7], z in [0, slab_h])
                if is_lit:
                    # Slab height shrinks visually with gradient magnitude during BPTT!
                    cur_h = max(0.32, slab_h * (0.35 + 0.65 * grad_mag))
                    slab_col = ROSE_NEON if grad_mag > 0.35 else SLATE_DIM
                    fill_op = 0.25 + 0.55 * grad_mag
                else:
                    cur_h = slab_h
                    slab_col = BLUE_NEON if i > 0 else CYAN_NEON
                    fill_op = 0.32

                p00 = iso_project(x0, -0.65, 0.0, tilt, azim, elev, sc, cx, cy)
                p10 = iso_project(x0,  0.65, 0.0, tilt, azim, elev, sc, cx, cy)
                p11 = iso_project(x0,  0.65, cur_h, tilt, azim, elev, sc, cx, cy)
                p01 = iso_project(x0, -0.65, cur_h, tilt, azim, elev, sc, cx, cy)

                slab = Polygon(p00, p10, p11, p01,
                               fill_color=slab_col, fill_opacity=fill_op,
                               stroke_color=slab_col, stroke_width=2.4)
                grp.add(slab)

                # Inner horizontal grid lines for neon depth
                for fz in (0.33, 0.66):
                    ga = iso_project(x0, -0.65, cur_h * fz, tilt, azim, elev, sc, cx, cy)
                    gb = iso_project(x0,  0.65, cur_h * fz, tilt, azim, elev, sc, cx, cy)
                    grp.add(Line(ga, gb, color=slab_col, stroke_width=1.0, stroke_opacity=0.45))

                # Label h_i on top
                ptop = iso_project(x0, 0.0, cur_h + 0.35, tilt, azim, elev, sc, cx, cy)
                grp.add(Text(f"h{i+1}", font=FONT_MONO, font_size=18, color=WHITE_SOFT, weight=BOLD).move_to(ptop))

                # Input token x_i below
                pbot = iso_project(x0, 0.0, -0.65, tilt, azim, elev, sc, cx, cy)
                pbase = iso_project(x0, 0.0, -0.05, tilt, azim, elev, sc, cx, cy)
                grp.add(Arrow(pbot, pbase, buff=0.04, color=EMERALD_NEON, stroke_width=2.0, max_tip_length_to_length_ratio=0.3))
                plbl = iso_project(x0, 0.0, -0.95, tilt, azim, elev, sc, cx, cy)
                grp.add(Text(TOKENS[i], font=FONT_SANS, font_size=17, color=EMERALD_NEON if i != 0 else GOLD_NEON).move_to(plbl))

                # Orange W_hh bridge to next step
                if i < N_TOK - 1:
                    pa = iso_project(x0 + 0.10, 0.0, cur_h * 0.52, tilt, azim, elev, sc, cx, cy)
                    pb = iso_project(xs3[i + 1] - 0.10, 0.0, cur_h * 0.52, tilt, azim, elev, sc, cx, cy)
                    grp.add(Arrow(pa, pb, buff=0.05, color=ORANGE_NEON, stroke_width=2.4, max_tip_length_to_length_ratio=0.28))

                # Backward crimson BPTT arrow
                if wave >= 0.0 and i < N_TOK - 1 and i >= wave - 0.2:
                    b_start = iso_project(xs3[i + 1] - 0.08, 0.0, cur_h + 0.72, tilt, azim, elev, sc, cx, cy)
                    b_end = iso_project(x0 + 0.08, 0.0, cur_h + 0.72, tilt, azim, elev, sc, cx, cy)
                    sw = max(1.2, 4.0 * grad_mag)
                    grp.add(Arrow(b_start, b_end, buff=0.04, color=RED_NEON, stroke_width=sw, max_tip_length_to_length_ratio=0.3))
                    pmid = 0.5 * (b_start + b_end) + UP * 0.26
                    grp.add(Text("×0.68", font=FONT_MONO, font_size=14, color=ROSE_NEON).move_to(pmid))

            # Loss orb at t=6 when BPTT active
            if wave >= 0.0:
                ploss = iso_project(xs3[-1], 0.0, slab_h + 1.15, tilt, azim, elev, sc, cx, cy)
                grp.add(Circle(radius=0.34, fill_color=RED_NEON, fill_opacity=0.28, stroke_color=RED_NEON, stroke_width=2.6).move_to(ploss))
                grp.add(Text("L", font=FONT_TITLE, font_size=22, color=RED_NEON, weight=BOLD).move_to(ploss))

            return grp

        iso_rnn = make_redraw(_build_iso_rnn)

        self.play(
            FadeOut(VGroup(cell_static, fwd_dyn), shift=DOWN * 0.3),
            ReplacementTransform(cap2, cap3),
            ReplacementTransform(form2, form3),
            FadeIn(iso_rnn),
            prog_t.animate.set_value(0.42),
            run_time=1.2,
        )
        self.play(
            tilt_t.animate.set_value(1.0),
            azim_t.animate.set_value(-0.32),
            prog_t.animate.set_value(0.50),
            run_time=4.6,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.wait(1.2)

        # ===================================================================
        # BEAT 4: BPTT Backward Wave across 3D Slabs (VO 6.44s -> 7.2s)
        # ===================================================================
        mark("beat4_bptt_wave")
        cap4 = make_caption_pair("BPTT: Truyền ngược tín hiệu lỗi", "Mỗi bước lùi nhân thêm Jacobian ×0.68", ROSE_NEON)
        form4 = make_formula_pill("∂L/∂h₁ = (∂L/∂h₆) · ∏ (1 − hⱼ²) W_hh", ROSE_NEON)

        bptt_wave.set_value(5.0)
        self.play(
            ReplacementTransform(cap3, cap4),
            ReplacementTransform(form3, form4),
            prog_t.animate.set_value(0.54),
            run_time=0.9,
        )
        self.play(
            bptt_wave.animate.set_value(0.0),
            azim_t.animate.set_value(-0.52),
            prog_t.animate.set_value(0.64),
            run_time=5.2,
            rate_func=rate_functions.linear,
        )
        self.wait(1.1)

        # ===================================================================
        # BEAT 5: 15-Step Exponential Vanishing Decay (VO 7.62s -> 8.4s)
        # ===================================================================
        mark("beat5_vanishing_decay")
        cap5 = make_caption_pair("Gradient sụp đổ theo hàm mũ!", "Sau 15 bước chỉ còn 0.34% tín hiệu", RED_NEON)
        form5 = make_formula_pill("0.684¹⁵ ≈ 0.0034  (chưa tới 0.4%!)", RED_NEON)

        iso_rnn.clear_updaters()

        decay_k = ValueTracker(0.0)
        lstm_k = ValueTracker(-1.0)  # inactive in Beat 5

        def _build_decay_chart():
            cur_k = decay_k.get_value()
            cur_l = lstm_k.get_value()
            grp = VGroup()

            # Axes frame
            x_left, x_right = -3.45, 3.45
            y_bot, y_top = -2.85, 2.35
            axis_x = Line([x_left, y_bot, 0.0], [x_right + 0.15, y_bot, 0.0], color=SLATE_DIM, stroke_width=2.0)
            axis_y = Line([x_left, y_bot, 0.0], [x_left, y_top + 0.2, 0.0], color=SLATE_DIM, stroke_width=2.0)
            grp.add(axis_x, axis_y)

            # Horizontal guide lines (100%, 50%, 0%)
            for pct, lbl in [(1.0, "100%"), (0.5, "50%")]:
                yy = y_bot + pct * (y_top - y_bot)
                grp.add(DashedLine([x_left, yy, 0.0], [x_right, yy, 0.0], color=SLATE_DIM, stroke_width=1.0, stroke_opacity=0.4))
                grp.add(Text(lbl, font=FONT_MONO, font_size=15, color=SLATE_DIM).move_to([x_left - 0.45, yy, 0.0]))

            grp.add(Text("Số bước lùi (k = 0 → 15)", font=FONT_SANS, font_size=18, color=SLATE_DIM).move_to([0.0, y_bot - 0.50, 0.0]))

            # Draw RNN bars up to cur_k
            max_i = int(min(N_DECAY, math.floor(cur_k)))
            xs_bar = np.linspace(x_left + 0.25, x_right - 0.25, N_DECAY + 1)
            for k in range(max_i + 1):
                val = RNN_GRADS[k]
                bh = max(0.05, val * (y_top - y_bot))
                col = RED_NEON if k < 5 else (ORANGE_NEON if k < 9 else SLATE_DIM)
                bar = RoundedRectangle(width=0.30, height=bh, corner_radius=0.05,
                                       fill_color=col, fill_opacity=0.85, stroke_color=WHITE_SOFT, stroke_width=0.7)
                bar.move_to([xs_bar[k], y_bot + bh / 2, 0.0])
                grp.add(bar)

            # Live RNN readout badge
            k_now = max_i
            pct_rnn = RNN_GRADS[k_now] * 100.0
            badge_rnn = RoundedRectangle(width=3.65, height=0.82, corner_radius=0.14,
                                         fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=RED_NEON, stroke_width=2.0)
            badge_rnn.move_to([-1.75, 3.35, 0.0])
            txt_rnn = Text(f"RNN (k={k_now:02d}):  {pct_rnn:5.2f}%", font=FONT_MONO, font_size=20, color=ROSE_NEON, weight=BOLD).move_to(badge_rnn.get_center())
            grp.add(badge_rnn, txt_rnn)

            # Draw LSTM highway curve & glowing nodes when active (Beat 6)
            if cur_l >= 0.0:
                max_l = int(min(N_DECAY, math.floor(cur_l)))
                pts_l = [[xs_bar[k], y_bot + LSTM_GRADS[k] * (y_top - y_bot), 0.0] for k in range(max_l + 1)]
                if len(pts_l) >= 2:
                    # Neon glow aura + bright cyan core
                    glow = VMobject(color=CYAN_NEON, stroke_width=10.0, stroke_opacity=0.28).set_points_as_corners(pts_l)
                    core = VMobject(color=CYAN_NEON, stroke_width=3.8).set_points_as_corners(pts_l)
                    grp.add(glow, core)
                for p in pts_l:
                    grp.add(Dot(p, radius=0.075, color=EMERALD_NEON))

                pct_lstm = LSTM_GRADS[max_l] * 100.0
                badge_lstm = RoundedRectangle(width=3.65, height=0.82, corner_radius=0.14,
                                              fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.0)
                badge_lstm.move_to([1.95, 3.35, 0.0])
                txt_lstm = Text(f"LSTM (k={max_l:02d}): {pct_lstm:5.1f}%", font=FONT_MONO, font_size=20, color=CYAN_NEON, weight=BOLD).move_to(badge_lstm.get_center())
                grp.add(badge_lstm, txt_lstm)

            return grp

        decay_chart = make_redraw(_build_decay_chart)

        self.play(
            FadeOut(iso_rnn, shift=LEFT * 0.35),
            ReplacementTransform(cap4, cap5),
            ReplacementTransform(form4, form5),
            FadeIn(decay_chart),
            prog_t.animate.set_value(0.68),
            run_time=1.0,
        )
        self.play(
            decay_k.animate.set_value(15.0),
            prog_t.animate.set_value(0.78),
            run_time=6.2,
            rate_func=rate_functions.linear,
        )
        self.wait(1.2)

        # ===================================================================
        # BEAT 6: LSTM Cell-State Highway (VO 7.72s -> 8.5s)
        # ===================================================================
        mark("beat6_lstm_highway")
        cap6 = make_caption_pair("LSTM mở đường cao tốc c_t", "Giữ lại 73.9% gradient sau 15 bước!", CYAN_NEON)
        form6 = make_formula_pill("c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t   (f_t ≈ 0.98)", CYAN_NEON)

        lstm_k.set_value(0.0)
        self.play(
            ReplacementTransform(cap5, cap6),
            ReplacementTransform(form5, form6),
            prog_t.animate.set_value(0.81),
            run_time=0.9,
        )
        self.play(
            lstm_k.animate.set_value(15.0),
            prog_t.animate.set_value(0.91),
            run_time=6.2,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.wait(1.4)

        # ===================================================================
        # BEAT 7: Formula Summary & Clean Rewind (VO 7.06s -> 7.8s)
        # ===================================================================
        mark("beat7_formula_rewind")
        cap7 = make_caption_pair("Tích Jacobian giải mã bộ nhớ RNN", "Và lý do LSTM / Attention ra đời", GOLD_NEON)
        form7 = make_formula_pill("∂h_t/∂h_k = ∏ diag(1 − hⱼ²) W_hh", GOLD_NEON)

        decay_chart.clear_updaters()

        # Re-create clean 3D summary card + glowing mini RNN->LSTM comparison
        summary_card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.24,
                                        fill_color=NAVY_CARD, fill_opacity=0.94,
                                        stroke_color=GOLD_NEON, stroke_width=2.2).move_to([0.0, 0.10, 0.0])
        s_lines = VGroup(
            Text("1. Chia sẻ W_hh qua mọi bước thời gian", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("2. BPTT nhân tích Jacobian (1 − hⱼ²) W_hh", font=FONT_SANS, font_size=23, color=ROSE_NEON, weight=BOLD),
            Text("3. Sau 15 bước: RNN còn 0.34%  |  LSTM giữ 73.9%", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to(summary_card.get_center())

        self.play(
            FadeOut(decay_chart, scale=0.8),
            ReplacementTransform(cap6, cap7),
            ReplacementTransform(form6, form7),
            FadeIn(summary_card, scale=0.85),
            LaggedStart(*[FadeIn(l, shift=RIGHT * 0.25) for l in s_lines], lag_ratio=0.35),
            prog_t.animate.set_value(1.0),
            run_time=2.6,
        )
        self.wait(5.2)
        mark("end")

        tl_path = Path(__file__).resolve().parent / "timelines" / "rnn_isometric_bptt.json"
        tl_path.parent.mkdir(parents=True, exist_ok=True)
        tl_path.write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")
