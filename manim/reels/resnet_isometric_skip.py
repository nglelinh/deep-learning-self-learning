"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining ResNet Skip Connections.

Shows the 56-layer vs 20-layer degradation paradox, exponential gradient decay
(0.65^20 ≈ 0.00018) in plain deep stacks, the residual block y = F(x) + x,
and a 3D isometric neon gradient highway where the '+1' identity term delivers
undiminished gradient straight back to Layer 1.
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

PLAIN_DECAY = 0.65 ** 20  # 0.000181...
assert PLAIN_DECAY < 0.0002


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


class ResNetIsometricSkip(Scene):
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

        rng = np.random.default_rng(83)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=EMERALD_NEON, fill_opacity=rng.uniform(0.10, 0.24)))
        self.add(bg_dots)

        header = Text("ResNet & Skip Connection", font=FONT_TITLE, font_size=33, color=CYAN_NEON, weight=BOLD)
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

        # BEAT 1: 56-layer vs 20-layer Degradation Paradox (9.2s)
        mark("beat1_degradation")
        cap = make_caption_pair("Nghịch lý mạng sâu: 56 tầng thua 20 tầng!", "Sai số huấn luyện tăng ngược dù nhiều tham số hơn", RED_NEON)
        form = make_formula_pill("Vấn đề suy thoái (Degradation Problem) ở mạng sâu", ROSE_NEON)

        p1 = ValueTracker(0.0)

        def _build_degrad():
            s = p1.get_value()
            grp = VGroup()
            ox, oy = -3.1, -2.2
            w, h = 6.2, 4.6
            grp.add(Line([ox, oy, 0.0], [ox + w, oy, 0.0], stroke_color=WHITE_SOFT, stroke_width=2.0, stroke_opacity=0.6))
            grp.add(Line([ox, oy, 0.0], [ox, oy + h, 0.0], stroke_color=WHITE_SOFT, stroke_width=2.0, stroke_opacity=0.6))
            grp.add(Text("Epoch huấn luyện →", font=FONT_SANS, font_size=18, color=SLATE_DIM).move_to([0.0, oy - 0.45, 0.0]))
            grp.add(Text("Train Error", font=FONT_SANS, font_size=18, color=SLATE_DIM).move_to([ox + 0.85, oy + h + 0.25, 0.0]))

            n_pts = max(2, int(round(2 + 40 * s)))
            xs = np.linspace(0.0, 1.0, 42)[:n_pts]
            # 20-layer curve drops lower (0.9 -> 0.14)
            pts20 = [[ox + x * w, oy + h * (0.14 + 0.74 * math.exp(-3.4 * x)), 0.0] for x in xs]
            # 56-layer plain curve plateaus higher (0.95 -> 0.34)
            pts56 = [[ox + x * w, oy + h * (0.35 + 0.58 * math.exp(-2.6 * x)), 0.0] for x in xs]

            c20 = VMobject(stroke_color=CYAN_NEON, stroke_width=3.6)
            c20.set_points_smoothly(pts20)
            c56 = VMobject(stroke_color=RED_NEON, stroke_width=3.6)
            c56.set_points_smoothly(pts56)
            grp.add(c20, c56)

            grp.add(Text("Mạng thường 56 tầng (lỗi cao hơn!)", font=FONT_SANS, font_size=20, color=ROSE_NEON, weight=BOLD).move_to([0.85, oy + h * 0.50, 0.0]))
            grp.add(Text("Mạng thường 20 tầng", font=FONT_SANS, font_size=20, color=CYAN_NEON, weight=BOLD).move_to([1.35, oy + h * 0.22, 0.0]))
            return grp

        m1 = make_redraw(_build_degrad)
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(m1), run_time=1.2)
        play_t(p1.animate.set_value(1.0), prog_val.animate.set_value(0.18), run_time=6.8, rate_func=smooth)
        wait_t(1.2)

        # BEAT 2: Plain Stack Gradient Decay (10.5s)
        mark("beat2_vanishing")
        cap2 = make_caption_pair("Xếp chồng tuyến tính: Gradient tắt lịm dần!", "Đi qua 20 tầng phi tuyến → tín hiệu còn chưa tới 0.02%", ORANGE_NEON)
        form2 = make_formula_pill("Mạng thường:  0.65²⁰ ≈ 0.00018  (tắt lịm!)", RED_NEON)

        p2 = ValueTracker(0.0)

        def _build_plain_decay():
            s = p2.get_value()
            grp = VGroup()
            n_lay = 7
            ys = np.linspace(2.6, -2.6, n_lay)
            wave_idx = (n_lay - 1) * (1.0 - s)  # travels from bottom/end (6) up to start (0)
            for i in range(n_lay):
                # i=0 is top (Layer 1), i=6 is bottom (Layer 20 / Loss)
                steps_back = (n_lay - 1) - i
                mag = 0.60 ** steps_back
                reached = (i >= wave_idx - 0.1)
                col = interpolate_color(ManimColor(SLATE_DIM), ManimColor(RED_NEON), mag if reached else 0.0)
                bx = RoundedRectangle(width=4.4, height=0.58, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=2.4).move_to([-0.55, ys[i], 0.0])
                lbl = f"Tầng {1 + i * 3}  (Conv + ReLU)"
                tx = Text(lbl, font=FONT_SANS, font_size=19, color=WHITE_SOFT if reached else SLATE_DIM, weight=BOLD).move_to(bx.get_center())
                grp.add(bx, tx)
                if reached:
                    pct = f"{mag * 100:5.1f}%" if mag >= 0.01 else "<0.1%"
                    grp.add(Text(pct, font=FONT_MONO, font_size=19, color=col, weight=BOLD).move_to([2.65, ys[i], 0.0]))
                if i < n_lay - 1:
                    grp.add(Arrow([-0.55, ys[i + 1] + 0.30, 0.0], [-0.55, ys[i] - 0.30, 0.0], buff=0.02, color=col if reached else SLATE_DIM, stroke_width=2.6, max_tip_length_to_length_ratio=0.35))
            grp.add(Text("← Tín hiệu Loss ở tầng cuối", font=FONT_SANS, font_size=19, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.45, 0.0]))
            return grp

        m2 = make_redraw(_build_plain_decay)
        play_t(FadeOut(m1), ReplacementTransform(cap, cap2), ReplacementTransform(form, form2), FadeIn(m2), run_time=1.0)
        cap, form = cap2, form2
        play_t(p2.animate.set_value(1.0), prog_val.animate.set_value(0.38), run_time=8.3, rate_func=linear)
        wait_t(1.2)

        # BEAT 3: Residual Block y = F(x) + x (11.9s)
        mark("beat3_skip_block")
        cap3 = make_caption_pair("Ý tưởng ResNet: chỉ học phần dư F(x) + x", "Đường nối tắt cộng thẳng đầu vào x vào đầu ra", EMERALD_NEON)
        form3 = make_formula_pill("y  =  F(x)  +  x    (Identity Shortcut)", EMERALD_NEON)

        p3 = ValueTracker(0.0)

        def _build_resblock():
            s = p3.get_value()
            grp = VGroup()
            # Input x at bottom
            in_b = RoundedRectangle(width=2.1, height=0.72, corner_radius=0.36, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.6).move_to([0.0, -3.15, 0.0])
            in_t = Text("Đầu vào x", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD).move_to(in_b.get_center())
            # Two conv blocks in middle-left
            c1 = RoundedRectangle(width=3.2, height=0.88, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=BLUE_NEON, stroke_width=2.4).move_to([-0.85, -1.25, 0.0])
            t1 = Text("Conv + BN + ReLU", font=FONT_SANS, font_size=20, color=WHITE_SOFT, weight=BOLD).move_to(c1.get_center())
            c2 = RoundedRectangle(width=3.2, height=0.88, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.4).move_to([-0.85, 0.55, 0.0])
            t2 = Text("Conv + BN  → F(x)", font=FONT_SANS, font_size=20, color=PURPLE_NEON, weight=BOLD).move_to(c2.get_center())
            # Add circle at top
            add_c = Circle(radius=0.45, fill_color=NAVY_CARD, fill_opacity=0.96, stroke_color=GOLD_NEON, stroke_width=3.0).move_to([0.0, 2.35, 0.0])
            add_t = Text("+", font=FONT_MONO, font_size=34, color=GOLD_NEON, weight=BOLD).move_to(add_c.get_center())
            out_t = Text("y = F(x) + x", font=FONT_MONO, font_size=23, color=EMERALD_NEON, weight=BOLD).move_to([0.0, 3.45, 0.0])

            grp.add(in_b, in_t, c1, t1, c2, t2, add_c, add_t, out_t)
            grp.add(Arrow([0.0, -2.75, 0.0], [-0.85, -1.72, 0.0], buff=0.04, color=BLUE_NEON, stroke_width=2.8))
            grp.add(Arrow([-0.85, -0.78, 0.0], [-0.85, 0.08, 0.0], buff=0.04, color=PURPLE_NEON, stroke_width=2.8))
            grp.add(Arrow([-0.85, 1.02, 0.0], [-0.25, 1.95, 0.0], buff=0.04, color=PURPLE_NEON, stroke_width=2.8))
            grp.add(Arrow([0.0, 2.82, 0.0], [0.0, 3.22, 0.0], buff=0.02, color=EMERALD_NEON, stroke_width=3.0))

            # Glowing Skip Connection curve on the right
            skip_pts = [[0.95, -3.15, 0.0], [2.65, -2.1, 0.0], [2.85, -0.35, 0.0], [2.65, 1.4, 0.0], [0.48, 2.35, 0.0]]
            skip_c = VMobject(stroke_color=EMERALD_NEON, stroke_width=4.6)
            skip_c.set_points_smoothly(skip_pts)
            grp.add(skip_c)
            grp.add(Text("Đường nối tắt (x)", font=FONT_SANS, font_size=20, color=EMERALD_NEON, weight=BOLD).move_to([2.65, -0.35, 0.0]).shift(RIGHT * 0.25))

            # Animated glowing pulse traveling along skip highway
            p_dot = skip_c.point_from_proportion(s % 1.0)
            grp.add(Dot(p_dot, radius=0.14, color=GOLD_NEON))
            return grp

        m3 = make_redraw(_build_resblock)
        play_t(FadeOut(m2), ReplacementTransform(cap, cap3), ReplacementTransform(form, form3), FadeIn(m3), run_time=1.0)
        cap, form = cap3, form3
        play_t(p3.animate.set_value(2.0), prog_val.animate.set_value(0.60), run_time=9.7, rate_func=linear)
        wait_t(1.2)

        # BEAT 4: 3D Isometric Gradient Highway (+1 term) (11.3s)
        mark("beat4_3d_highway")
        cap4 = make_caption_pair("Đường cao tốc Gradient 3D Isometric (+1)", "Tín hiệu đạo hàm chạy thẳng từ Loss về tận Tầng 1!", CYAN_NEON)
        form4 = make_formula_pill("∂L/∂x_l  =  ∂L/∂x_L · ( 1  +  ∂ΣF/∂x_l )", GOLD_NEON)

        p4 = ValueTracker(0.0)

        def _build_3d_highway():
            s = p4.get_value()
            grp = VGroup()
            az = -0.62 + 0.16 * s
            el = 0.50
            sc = 1.05
            cx, cy = 0.0, -0.25
            n_blk = 6
            xs3 = np.linspace(-2.8, 2.8, n_blk)

            # Highway rail above slabs (z = 1.65)
            p_h0 = iso_project(xs3[-1], 0.0, 1.75, az, el, sc, cx, cy)
            p_h1 = iso_project(xs3[0], 0.0, 1.75, az, el, sc, cx, cy)
            grp.add(Line(p_h0, p_h1, stroke_color=EMERALD_NEON, stroke_width=5.0, stroke_opacity=0.85))
            grp.add(Text("Đường cao tốc +1 (Gradient giữ nguyên 100%!)", font=FONT_SANS, font_size=20, color=EMERALD_NEON, weight=BOLD).move_to([0.0, 3.65, 0.0]))

            # 6 isometric conv slabs
            for i, x0 in enumerate(xs3):
                c1 = iso_project(x0, -0.65, 0.0, az, el, sc, cx, cy)
                c2 = iso_project(x0, 0.65, 0.0, az, el, sc, cx, cy)
                c3 = iso_project(x0, 0.65, 1.25, az, el, sc, cx, cy)
                c4 = iso_project(x0, -0.65, 1.25, az, el, sc, cx, cy)
                slab = Polygon(c1, c2, c3, c4, fill_color=BLUE_NEON, fill_opacity=0.42, stroke_color=CYAN_NEON, stroke_width=2.0)
                grp.add(slab)
                pt_lbl = iso_project(x0, 0.0, -0.45, az, el, sc, cx, cy)
                grp.add(Text(f"B{i + 1}", font=FONT_MONO, font_size=18, color=WHITE_SOFT, weight=BOLD).move_to(pt_lbl))

                # Vertical tap from highway to slab
                p_top = iso_project(x0, 0.0, 1.25, az, el, sc, cx, cy)
                p_rail = iso_project(x0, 0.0, 1.75, az, el, sc, cx, cy)
                grp.add(Line(p_rail, p_top, stroke_color=GOLD_NEON, stroke_width=2.0, stroke_opacity=0.75))

            # Animated bright golden gradient beam shooting backward from B6 -> B1
            x_beam = xs3[-1] * (1.0 - s) + xs3[0] * s
            p_beam = iso_project(x_beam, 0.0, 1.75, az, el, sc, cx, cy)
            grp.add(Dot(p_beam, radius=0.17, color=GOLD_NEON))
            grp.add(Circle(radius=0.28, stroke_color=EMERALD_NEON, stroke_width=2.4).move_to(p_beam))
            grp.add(Text("← ∂L/∂x", font=FONT_MONO, font_size=21, color=GOLD_NEON, weight=BOLD).next_to(p_beam, UP, buff=0.16))
            return grp

        m4 = make_redraw(_build_3d_highway)
        play_t(FadeOut(m3), ReplacementTransform(cap, cap4), ReplacementTransform(form, form4), FadeIn(m4), run_time=1.0)
        cap, form = cap4, form4
        play_t(p4.animate.set_value(1.0), prog_val.animate.set_value(0.82), run_time=9.1, rate_func=linear)
        wait_t(1.2)

        # BEAT 5: Summary (10.4s)
        mark("beat5_summary")
        cap5 = make_caption_pair("Xương sống của mọi kiến trúc học sâu hiện đại", "Từ ResNet 152 tầng cho tới mọi khối Transformer", GOLD_NEON)
        form5 = make_formula_pill("y = F(x) + x   →   Mạng siêu sâu vẫn học mượt!", CYAN_NEON)

        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.24, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        bullets = VGroup(
            Text("1. Mạng thường quá sâu → gradient suy giảm về 0", font=FONT_SANS, font_size=24, color=ROSE_NEON, weight=BOLD),
            Text("2. ResNet học phần dư F(x) rồi cộng thẳng x", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD),
            Text("3. Đạo hàm có số +1 → cao tốc gradient không tắt", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD),
            Text("4. Nền tảng của ResNet, U-Net, ViT & mọi LLM", font=FONT_SANS, font_size=24, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.40)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_t(
            FadeOut(m4),
            ReplacementTransform(cap, cap5),
            ReplacementTransform(form, form5),
            FadeIn(card),
            LaggedStart(*[FadeIn(b, shift=RIGHT * 0.25) for b in bullets], lag_ratio=0.35),
            prog_val.animate.set_value(1.0),
            run_time=2.6,
        )
        wait_t(7.8)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/resnet_isometric_skip.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
