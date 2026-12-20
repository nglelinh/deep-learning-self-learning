"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining BatchNorm vs LayerNorm.

Shows real activation standardization ([-4, 2, 8, 14] -> mu=5.0, sigma=6.71 ->
[-1.34, -0.45, +0.45, +1.34]), then slices a 3D isometric (N=4, C=4, L=3) activation
tensor along the Batch axis (BatchNorm) vs Feature axis (LayerNorm).
Ghost-free redraws and Unicode-only Text (no LaTeX).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from manim import *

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

# Exact standardization math
RAW_X = np.array([-4.0, 2.0, 8.0, 14.0], dtype=np.float64)
MU = float(np.mean(RAW_X))          # 5.0
SIGMA = float(np.std(RAW_X))        # 6.7082039...
NORM_X = (RAW_X - MU) / SIGMA       # [-1.3416, -0.4472, +0.4472, +1.3416]

assert abs(MU - 5.0) < 1e-9
assert abs(SIGMA - math.sqrt(45.0)) < 1e-9
assert abs(float(np.mean(NORM_X))) < 1e-9
assert abs(float(np.std(NORM_X)) - 1.0) < 1e-9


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


def iso_project(x: float, y: float, z: float, azim: float, elev: float,
                scale: float, cx: float, cy: float) -> np.ndarray:
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    x1 = ca * x - sa * y
    y1 = sa * x + ca * y
    px = x1
    py = se * y1 + ce * z
    return np.array([cx + scale * px, cy + scale * py, 0.0])


def draw_iso_voxel(x0: float, y0: float, z0: float, dx: float, dy: float, dz: float,
                   azim: float, elev: float, scale: float, cx: float, cy: float,
                   fill_hex: str, stroke_hex: str, opacity: float) -> VGroup:
    """Draw 3 visible faces of a 3D isometric voxel."""
    def P(x, y, z):
        return iso_project(x, y, z, azim, elev, scale, cx, cy)

    # Top face (z = z0 + dz)
    top = Polygon(P(x0, y0, z0 + dz), P(x0 + dx, y0, z0 + dz), P(x0 + dx, y0 + dy, z0 + dz), P(x0, y0 + dy, z0 + dz),
                  fill_color=fill_hex, fill_opacity=min(1.0, opacity * 1.05), stroke_color=stroke_hex, stroke_width=1.1)
    # Front-left face (y = y0)
    fl = Polygon(P(x0, y0, z0), P(x0 + dx, y0, z0), P(x0 + dx, y0, z0 + dz), P(x0, y0, z0 + dz),
                 fill_color=fill_hex, fill_opacity=opacity * 0.80, stroke_color=stroke_hex, stroke_width=1.0)
    # Front-right face (x = x0 + dx)
    fr = Polygon(P(x0 + dx, y0, z0), P(x0 + dx, y0 + dy, z0), P(x0 + dx, y0 + dy, z0 + dz), P(x0 + dx, y0, z0 + dz),
                 fill_color=fill_hex, fill_opacity=opacity * 0.62, stroke_color=stroke_hex, stroke_width=1.0)
    return VGroup(fl, fr, top)


def make_caption_pair(line1: str, line2: str, accent: str) -> VGroup:
    t1 = Text(line1, font=FONT_SANS, font_size=26, color=WHITE_SOFT, weight=BOLD)
    t2 = Text(line2, font=FONT_SANS, font_size=23, color=accent)
    grp = VGroup(t1, t2).arrange(DOWN, buff=0.10)
    if grp.width > 8.1:
        grp.scale_to_fit_width(8.1)
    grp.move_to([0.0, 5.45, 0.0])
    return grp


def make_formula_pill(expr: str, accent: str) -> VGroup:
    txt = Text(expr, font=FONT_MONO, font_size=21, color=accent, weight=BOLD)
    if txt.width > 7.6:
        txt.scale_to_fit_width(7.6)
    bg = RoundedRectangle(
        width=max(txt.width + 0.56, 4.6),
        height=0.72,
        corner_radius=0.18,
        fill_color=NAVY_CARD,
        fill_opacity=0.92,
        stroke_color=accent,
        stroke_width=1.8,
    )
    grp = VGroup(bg, txt)
    grp.move_to([0.0, -5.85, 0.0])
    return grp


class NormIsometricBNLN(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_clock = [0.0]

        def mark(key: str):
            tl[key] = round(t_clock[0], 3)

        def play_t(*anims, run_time: float = 1.0, rate_func=smooth):
            self.play(*anims, run_time=run_time, rate_func=rate_func)
            t_clock[0] += run_time

        def wait_t(dt: float):
            if dt > 0:
                self.wait(dt)
                t_clock[0] += dt

        rng = np.random.default_rng(19)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=BLUE_NEON, fill_opacity=rng.uniform(0.10, 0.25)))
        self.add(bg_dots)

        header = Text("BatchNorm vs LayerNorm", font=FONT_TITLE, font_size=34, color=CYAN_NEON, weight=BOLD)
        header.move_to([0.0, 6.95, 0.0])
        h_line = Line([-3.9, 6.42, 0.0], [3.9, 6.42, 0.0], stroke_color=BLUE_NEON, stroke_width=1.5, stroke_opacity=0.6)

        prog_track = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], stroke_color=SLATE_DIM, stroke_width=4.0, stroke_opacity=0.35)
        prog_val = ValueTracker(0.0)
        prog_fill = make_redraw(lambda: Line(
            [-3.8, -6.95, 0.0],
            [-3.8 + 7.6 * max(0.005, min(1.0, prog_val.get_value())), -6.95, 0.0],
            stroke_color=CYAN_NEON,
            stroke_width=5.0,
        ))
        self.add(header, h_line, prog_track, prog_fill)

        # ===================================================================
        # BEAT 1: Hook — Drifting distributions across deep layers (10.6s)
        # ===================================================================
        mark("beat1_hook")
        cap = make_caption_pair("Kích hoạt lệch pha khi mạng sâu dần!", "Không chuẩn hóa → phân phối trôi & bùng nổ", RED_NEON)
        form = make_formula_pill("Vấn đề: phân phối kích hoạt trôi qua từng tầng", ROSE_NEON)

        drift_t = ValueTracker(0.0)  # 0..1

        def _build_drift():
            d = drift_t.get_value()
            grp = VGroup()
            layer_ys = [2.2, 0.4, -1.4, -3.2]
            means = [0.0, 0.85 * d, -1.35 * d, 1.85 * d]
            stds = [0.55, 0.80 + 0.35 * d, 0.42, 1.35 * (0.4 + 0.6 * d)]
            cols = [CYAN_NEON, BLUE_NEON, ORANGE_NEON, RED_NEON]

            for idx, (ly, mu, sd, col) in enumerate(zip(layer_ys, means, stds, cols)):
                grp.add(Line([-3.4, ly, 0.0], [3.4, ly, 0.0], stroke_color=SLATE_DIM, stroke_width=1.4, stroke_opacity=0.5))
                xs = np.linspace(-3.3, 3.3, 60)
                pts = []
                for xv in xs:
                    gv = 1.05 * math.exp(-0.5 * ((xv - mu) / max(0.25, sd)) ** 2)
                    pts.append([xv, ly + gv, 0.0])
                curve = VMobject(stroke_color=col, stroke_width=3.2)
                curve.set_points_smoothly(pts)
                grp.add(curve)
                lbl = Text(f"Tầng {idx + 1}", font=FONT_SANS, font_size=18, color=col, weight=BOLD).move_to([-3.75, ly + 0.35, 0.0])
                grp.add(lbl)
            grp.add(DashedLine([0.0, -3.5, 0.0], [0.0, 3.6, 0.0], color=WHITE_SOFT, stroke_opacity=0.3, stroke_width=1.4))
            grp.add(Text("0", font=FONT_MONO, font_size=18, color=SLATE_DIM).move_to([0.0, -3.75, 0.0]))
            return grp

        drift_mob = make_redraw(_build_drift)
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(drift_mob), run_time=1.3)
        play_t(drift_t.animate.set_value(1.0), prog_val.animate.set_value(0.18), run_time=8.1, rate_func=smooth)
        wait_t(1.2)

        # ===================================================================
        # BEAT 2: Core Standardization + Affine Morph (12.2s)
        # ===================================================================
        mark("beat2_standardize")
        cap2 = make_caption_pair("Chuẩn hóa về μ = 0, σ = 1 rồi co giãn", "Trừ trung bình, chia độ lệch chuẩn, nhân γ + β", EMERALD_NEON)
        form2 = make_formula_pill("y = γ · (x − μ) / √(σ² + ε)  +  β", EMERALD_NEON)

        morph_t = ValueTracker(0.0)  # 0..1

        def _build_norm_bars():
            m = morph_t.get_value()
            grp = VGroup()
            cur_vals = (1.0 - m) * RAW_X + m * NORM_X
            cur_mu = (1.0 - m) * MU + m * 0.0
            cur_sd = (1.0 - m) * SIGMA + m * 1.0

            # Axis at y = -0.3
            ay = -0.35
            grp.add(Line([-3.5, ay, 0.0], [3.5, ay, 0.0], stroke_color=WHITE_SOFT, stroke_width=2.0, stroke_opacity=0.6))
            xs_bar = [-2.25, -0.75, 0.75, 2.25]
            scale_y = 2.05 / max(1.0, float(np.max(np.abs(cur_vals))))

            for i, (bx, val) in enumerate(zip(xs_bar, cur_vals)):
                bh = val * scale_y
                col = interpolate_color(ManimColor(ORANGE_NEON), ManimColor(EMERALD_NEON), m)
                rect_h = max(0.08, abs(bh))
                rect = Rectangle(width=0.92, height=rect_h, fill_color=col, fill_opacity=0.82, stroke_color=WHITE_SOFT, stroke_width=1.4)
                rect.move_to([bx, ay + (rect_h * 0.5 if bh >= 0 else -rect_h * 0.5), 0.0])
                grp.add(rect)
                vtxt = Text(f"{val:+.2f}" if m > 0.3 else f"{val:+.1f}", font=FONT_MONO, font_size=19, color=WHITE_SOFT, weight=BOLD)
                vtxt.move_to([bx, ay + bh + (0.32 if bh >= 0 else -0.32), 0.0])
                grp.add(vtxt)

            # Stats badges
            b1 = RoundedRectangle(width=3.5, height=0.82, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.0).move_to([-1.85, 3.35, 0.0])
            t1 = Text(f"μ = {cur_mu:5.2f}", font=FONT_MONO, font_size=22, color=CYAN_NEON, weight=BOLD).move_to(b1.get_center())
            b2 = RoundedRectangle(width=3.5, height=0.82, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.0).move_to([1.85, 3.35, 0.0])
            t2 = Text(f"σ = {cur_sd:5.2f}", font=FONT_MONO, font_size=22, color=GOLD_NEON, weight=BOLD).move_to(b2.get_center())
            grp.add(b1, t1, b2, t2)

            note = Text("Đưa về chuẩn (0, 1) → học lại thang đo qua γ, β", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD)
            note.move_to([0.0, -3.55, 0.0])
            grp.add(note)
            return grp

        bars_mob = make_redraw(_build_norm_bars)
        play_t(
            FadeOut(drift_mob),
            ReplacementTransform(cap, cap2),
            ReplacementTransform(form, form2),
            FadeIn(bars_mob),
            run_time=1.0,
        )
        cap, form = cap2, form2
        play_t(morph_t.animate.set_value(1.0), prog_val.animate.set_value(0.39), run_time=9.8, rate_func=smooth)
        wait_t(1.4)

        # ===================================================================
        # BEAT 3 & 4: 3D Isometric (N=4, C=4, L=3) Tensor Slicing
        # ===================================================================
        # Helper to render 3D (N, C, L) tensor highlighting either BatchNorm (fixed c) or LayerNorm (fixed n)
        N_DIM, C_DIM, L_DIM = 4, 4, 3

        def _build_tensor(mode: str, active_idx: float, az_shift: float):
            grp = VGroup()
            az = -0.68 + az_shift
            el = 0.54
            sc = 1.18
            cx, cy = -0.25, -0.55
            gap = 0.16
            sz = 0.72
            step = sz + gap
            a_i = int(min(3, max(0, round(active_idx))))

            # Painter's order: back to front (y descending, x ascending, z ascending)
            # With az ≈ -0.68, smaller x and larger y are further back
            for yi in range(L_DIM - 1, -1, -1):
                for xi in range(C_DIM):
                    for zi in range(N_DIM):
                        # x = Feature/Channel C (0..3), y = Spatial/Token L (0..2), z = Batch N (0..3)
                        if mode == "bn":
                            is_hi = (xi == a_i)
                            hi_col = ORANGE_NEON
                        else:
                            is_hi = (zi == a_i)
                            hi_col = CYAN_NEON
                        fcol = hi_col if is_hi else NAVY_CARD
                        scol = GOLD_NEON if is_hi else BLUE_NEON
                        op = 0.92 if is_hi else 0.24
                        vox = draw_iso_voxel(
                            (xi - 1.5) * step, (yi - 1.0) * step, (zi - 1.5) * step,
                            sz, sz, sz, az, el, sc, cx, cy, fcol, scol, op
                        )
                        grp.add(vox)

            # Axis labels
            pC = iso_project(2.35 * step, -1.3 * step, -1.75 * step, az, el, sc, cx, cy)
            pN = iso_project(-2.05 * step, -1.2 * step, 2.25 * step, az, el, sc, cx, cy)
            pL = iso_project(2.25 * step, 1.85 * step, -1.65 * step, az, el, sc, cx, cy)
            grp.add(Text("Trục Đặc trưng C", font=FONT_SANS, font_size=19, color=CYAN_NEON, weight=BOLD).move_to(pC))
            grp.add(Text("Trục Batch N", font=FONT_SANS, font_size=19, color=ORANGE_NEON, weight=BOLD).move_to(pN))
            grp.add(Text("Không gian L", font=FONT_SANS, font_size=18, color=PURPLE_NEON, weight=BOLD).move_to(pL))

            # Active slice badge
            if mode == "bn":
                b_lbl = f"BatchNorm: chuẩn hóa kênh c = {a_i + 1} qua cả {N_DIM} mẫu"
                b_col = ORANGE_NEON
            else:
                b_lbl = f"LayerNorm: chuẩn hóa mẫu n = {a_i + 1} qua cả {C_DIM} kênh"
                b_col = CYAN_NEON
            bd = RoundedRectangle(width=7.4, height=0.76, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=b_col, stroke_width=2.0).move_to([0.0, 3.65, 0.0])
            bt = Text(b_lbl, font=FONT_SANS, font_size=21, color=b_col, weight=BOLD)
            if bt.width > 7.0:
                bt.scale_to_fit_width(7.0)
            bt.move_to(bd.get_center())
            grp.add(bd, bt)
            return grp

        # BEAT 3: BatchNorm 3D Slice (12.3s)
        mark("beat3_batchnorm")
        cap3 = make_caption_pair("BatchNorm: cắt dọc theo trục Batch N", "Gom 1 kênh đặc trưng trên toàn bộ lô mẫu (CNN)", ORANGE_NEON)
        form3 = make_formula_pill("μ_c, σ_c tính theo (N, H, W)  —  phụ thuộc batch", ORANGE_NEON)

        bn_idx = ValueTracker(0.0)
        bn_mob = make_redraw(lambda: _build_tensor("bn", bn_idx.get_value(), 0.05 * bn_idx.get_value()))
        play_t(
            FadeOut(bars_mob),
            ReplacementTransform(cap, cap3),
            ReplacementTransform(form, form3),
            FadeIn(bn_mob),
            run_time=1.0,
        )
        cap, form = cap3, form3
        play_t(bn_idx.animate.set_value(3.0), prog_val.animate.set_value(0.60), run_time=10.1, rate_func=linear)
        wait_t(1.2)

        # BEAT 4: LayerNorm 3D Slice (11.7s)
        mark("beat4_layernorm")
        cap4 = make_caption_pair("LayerNorm: cắt ngang trong từng mẫu n", "Độc lập hoàn toàn kích thước batch (Transformer / LLM)", CYAN_NEON)
        form4 = make_formula_pill("μ_n, σ_n tính theo (C)  —  chạy mượt cả khi N = 1", CYAN_NEON)

        ln_idx = ValueTracker(0.0)
        ln_mob = make_redraw(lambda: _build_tensor("ln", ln_idx.get_value(), 0.15 - 0.05 * ln_idx.get_value()))
        play_t(
            FadeOut(bn_mob),
            ReplacementTransform(cap, cap4),
            ReplacementTransform(form, form4),
            FadeIn(ln_mob),
            run_time=1.0,
        )
        cap, form = cap4, form4
        play_t(ln_idx.animate.set_value(3.0), prog_val.animate.set_value(0.80), run_time=9.5, rate_func=linear)
        wait_t(1.2)

        # ===================================================================
        # BEAT 5: Comparison & Selection Rule (11.5s)
        # ===================================================================
        mark("beat5_summary")
        cap5 = make_caption_pair("Quy tắc chọn nhanh trong thực tế", "Chọn đúng chiều chuẩn hóa giúp hội tụ gấp bội", GOLD_NEON)
        form5 = make_formula_pill("CNN → BatchNorm   |   Transformer / LLM → LayerNorm", GOLD_NEON)

        c_bn = RoundedRectangle(width=7.8, height=2.15, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ORANGE_NEON, stroke_width=2.2).move_to([0.0, 1.45, 0.0])
        t_bn = VGroup(
            Text("BatchNorm (cắt trục Batch N)", font=FONT_SANS, font_size=24, color=ORANGE_NEON, weight=BOLD),
            Text("• Mạnh nhất cho ảnh & CNN với batch lớn", font=FONT_SANS, font_size=21, color=WHITE_SOFT),
            Text("• Yếu khi batch quá nhỏ (N = 1–2) hoặc chuỗi dài ngắn", font=FONT_SANS, font_size=20, color=SLATE_DIM),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(c_bn.get_center())
        if t_bn.width > 7.2:
            t_bn.scale_to_fit_width(7.2)

        c_ln = RoundedRectangle(width=7.8, height=2.15, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, -1.25, 0.0])
        t_ln = VGroup(
            Text("LayerNorm / RMSNorm (cắt trục Feature C)", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD),
            Text("• Độc lập từng token, không phụ thuộc batch size", font=FONT_SANS, font_size=21, color=WHITE_SOFT),
            Text("• Chuẩn mặc định của Transformer, GPT, Gemini", font=FONT_SANS, font_size=20, color=EMERALD_NEON),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(c_ln.get_center())
        if t_ln.width > 7.2:
            t_ln.scale_to_fit_width(7.2)

        play_t(
            FadeOut(ln_mob),
            ReplacementTransform(cap, cap5),
            ReplacementTransform(form, form5),
            FadeIn(c_bn, shift=RIGHT * 0.2), FadeIn(t_bn, shift=RIGHT * 0.2),
            FadeIn(c_ln, shift=LEFT * 0.2), FadeIn(t_ln, shift=LEFT * 0.2),
            prog_val.animate.set_value(1.0),
            run_time=2.5,
        )
        wait_t(9.0)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/norm_isometric_bn_ln.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
