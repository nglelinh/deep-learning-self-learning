"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Activation Functions & Vanishing Gradients.

Visualizes why linear stacking collapses, Sigmoid derivative saturation (max 0.25 -> 0.25^10),
ReLU unit-slope gradient highway, and a 3D isometric smooth GELU/SwiGLU surface vs sharp ReLU.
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
WHITE_SOFT = "#f1f5f9"
SLATE_DIM = "#64748b"

# Exact math verification: max Sigmoid'(0) = 0.25; 0.25^10 = 9.5367e-7
assert abs(0.25 ** 10 - 9.5367431640625e-7) < 1e-12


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
    return np.array([cx + scale * x1, cy + scale * (se * y1 + ce * z), 0.0])


def make_caption_pair(line1: str, line2: str, accent: str) -> VGroup:
    t1 = Text(line1, font=FONT_SANS, font_size=26, color=WHITE_SOFT, weight=BOLD)
    t2 = Text(line2, font=FONT_SANS, font_size=22, color=accent)
    grp = VGroup(t1, t2).arrange(DOWN, buff=0.10)
    if grp.width > 8.1:
        grp.scale_to_fit_width(8.1)
    grp.move_to([0.0, 5.45, 0.0])
    return grp


def make_pill(text: str, accent: str, y: float = -5.75, width: float = 7.9,
              height: float = 0.78, font: str = FONT_MONO, font_size: int = 21) -> VGroup:
    box = RoundedRectangle(
        width=width, height=height, corner_radius=0.18,
        fill_color=NAVY_CARD, fill_opacity=0.95,
        stroke_color=accent, stroke_width=2.0,
    )
    lbl = Text(text, font=font, font_size=font_size, color=accent)
    if lbl.width > width - 0.55:
        lbl.scale_to_fit_width(width - 0.55)
    lbl.move_to(box.get_center())
    return VGroup(box, lbl).move_to([0.0, y, 0.0])


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


class ActivationIsometricReLU(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 66.0

        # Starfield background
        rng = np.random.default_rng(23)
        stars = VGroup()
        for _ in range(42):
            dot = Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            )
            stars.add(dot)
        self.add(stars)

        # Persistent header + progress bar
        header = Text("Hàm Kích Hoạt & Gradient", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD)
        if header.width > 8.2:
            header.scale_to_fit_width(8.2)
        header.move_to([0.0, 6.78, 0.0])
        self.add(header)

        prog_t = ValueTracker(0.0)
        prog_track = Line([-3.8, -7.0, 0.0], [3.8, -7.0, 0.0], color=SLATE_DIM, stroke_width=3.0, stroke_opacity=0.35)
        prog_bar = make_redraw(lambda: Line(
            [-3.8, -7.0, 0.0],
            [-3.8 + 7.6 * min(1.0, max(0.001, prog_t.get_value())), -7.0, 0.0],
            color=CYAN_NEON, stroke_width=4.5,
        ))
        self.add(prog_track, prog_bar)

        def advance(dt: float):
            nonlocal t_cur
            t_cur += dt
            self.play(prog_t.animate.set_value(min(1.0, t_cur / total_dur)), run_time=dt, rate_func=linear)

        # =====================================================================
        # BEAT 1: Why non-linearity matters (0.0 -> 13.5s)
        # =====================================================================
        tl["beat1_linearity"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Thiếu hàm phi tuyến: 100 tầng cũng gộp thành 1!",
            "Phép nhân ma trận nối tiếp chỉ tạo ranh giới đường thẳng",
            ROSE_NEON,
        )
        pill1 = make_pill("W_3 · (W_2 · (W_1 · x))  =  W_eff · x   (Chỉ là đường thẳng!)", ROSE_NEON)

        # Concentric ring dataset (non-linearly separable)
        ring_grp = VGroup()
        cx, cy = 0.0, 0.45
        for k in range(16):
            ang = 2 * math.pi * k / 16
            ring_grp.add(Dot([cx + 0.85 * math.cos(ang), cy + 0.85 * math.sin(ang), 0.0], radius=0.09, color=CYAN_NEON))
            ring_grp.add(Dot([cx + 2.05 * math.cos(ang + 0.2), cy + 2.05 * math.sin(ang + 0.2), 0.0], radius=0.09, color=ROSE_NEON))
        bad_line = DashedLine([cx - 2.6, cy - 1.4, 0.0], [cx + 2.6, cy + 1.4, 0.0], color=GOLD_NEON, stroke_width=3.5)
        bad_lbl = Text("Tuyến tính: Bó tay!", font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([cx + 1.4, cy - 2.55, 0.0])
        good_circle = Circle(radius=1.45, color=EMERALD_NEON, stroke_width=4.0).move_to([cx, cy, 0.0])
        good_lbl = Text("Phi tuyến: Tách trọn!", font=FONT_SANS, font_size=22, color=EMERALD_NEON, weight=BOLD).move_to([cx, cy - 2.55, 0.0])

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(ring_grp), run_time=1.0)
        t_cur += 1.0
        prog_t.set_value(t_cur / total_dur)
        self.play(Create(bad_line), FadeIn(bad_lbl), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(4.2)
        self.play(FadeOut(bad_line), FadeOut(bad_lbl), Create(good_circle), FadeIn(good_lbl), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(5.2)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(ring_grp), FadeOut(good_circle), FadeOut(good_lbl), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: Sigmoid saturation & vanishing gradient (13.5 -> 28.8s)
        # =====================================================================
        tl["beat2_sigmoid_vanish"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Sigmoid bão hòa: Đạo hàm cực đại chỉ bằng 0.25",
            "Nhân qua 10 tầng: 0.25¹⁰ ≈ 0.000001 → Tầng đầu tê liệt!",
            ORANGE_NEON,
        )
        pill2 = make_pill("σ'(z) ≤ 0.25   →   (0.25)^10 ≈ 9.5 × 10⁻⁷  (Gradient tắt lịm)", ORANGE_NEON)

        # Sigmoid curve + derivative curve
        ax_orig = np.array([0.0, 1.45, 0.0])
        x_ax = Line(ax_orig + [-3.4, 0, 0], ax_orig + [3.4, 0, 0], color=SLATE_DIM, stroke_width=2.0)
        y_ax = Line(ax_orig + [0, -0.4, 0], ax_orig + [0, 2.3, 0], color=SLATE_DIM, stroke_width=2.0)
        xs = np.linspace(-5.5, 5.5, 90)
        sig_pts = [ax_orig + [x * 0.58, (1.0 / (1.0 + math.exp(-x))) * 2.0, 0.0] for x in xs]
        dsig_pts = [ax_orig + [x * 0.58, ((1.0 / (1.0 + math.exp(-x))) * (1.0 - 1.0 / (1.0 + math.exp(-x)))) * 2.0, 0.0] for x in xs]
        sig_curve = VMobject(color=BLUE_NEON, stroke_width=4.0).set_points_as_corners(sig_pts)
        dsig_curve = VMobject(color=ROSE_NEON, stroke_width=4.0).set_points_as_corners(dsig_pts)
        sig_lbl = Text("σ(z)", font=FONT_MONO, font_size=21, color=BLUE_NEON).move_to(ax_orig + [2.6, 2.22, 0.0])
        dsig_lbl = Text("σ'(z) ≤ 0.25", font=FONT_MONO, font_size=21, color=ROSE_NEON).move_to(ax_orig + [1.85, 0.85, 0.0])

        # 6-layer decay bars below
        bars = VGroup()
        bar_lbls = VGroup()
        vals = [1.0, 0.25, 0.063, 0.016, 0.004, 0.001]
        for idx, v in enumerate(vals):
            bx = -3.0 + idx * 1.2
            h = max(0.08, v * 2.0)
            bar = Rectangle(width=0.72, height=h, fill_color=ORANGE_NEON if idx < 2 else ROSE_NEON, fill_opacity=0.85, stroke_width=0)
            bar.move_to([bx, -3.1 + h / 2.0, 0.0])
            lb = Text(f"L{6 - idx}", font=FONT_MONO, font_size=18, color=WHITE_SOFT).move_to([bx, -3.45, 0.0])
            bars.add(bar)
            bar_lbls.add(lb)
        decay_title = Text("Biên độ Gradient truyền ngược qua từng tầng", font=FONT_SANS, font_size=21, color=ORANGE_NEON).move_to([0.0, -0.65, 0.0])

        self.play(FadeIn(cap2), FadeIn(pill2), Create(x_ax), Create(y_ax), run_time=0.9)
        t_cur += 0.9
        self.play(Create(sig_curve), FadeIn(sig_lbl), Create(dsig_curve), FadeIn(dsig_lbl), run_time=1.6)
        t_cur += 1.6
        self.play(FadeIn(decay_title), LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars], lag_ratio=0.15), FadeIn(bar_lbls), run_time=2.0)
        t_cur += 2.0
        prog_t.set_value(t_cur / total_dur)
        advance(10.2)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(x_ax), FadeOut(y_ax), FadeOut(sig_curve), FadeOut(dsig_curve),
                  FadeOut(sig_lbl), FadeOut(dsig_lbl), FadeOut(decay_title), FadeOut(bars), FadeOut(bar_lbls), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: ReLU gradient highway (28.8 -> 43.7s)
        # =====================================================================
        tl["beat3_relu_flow"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "ReLU(z) = max(0, z): Cao tốc Gradient không suy hao!",
            "Đạo hàm bằng đúng 1 ở nửa dương · Truyền xuyên hàng chục tầng",
            EMERALD_NEON,
        )
        pill3 = make_pill("ReLU'(z) = 1 (nếu z > 0)   →   1¹⁰ = 1  (Không bị tắt dần!)", EMERALD_NEON)

        ax3 = np.array([0.0, 1.0, 0.0])
        x3 = Line(ax3 + [-3.4, 0, 0], ax3 + [3.4, 0, 0], color=SLATE_DIM, stroke_width=2.0)
        y3 = Line(ax3 + [0, -0.5, 0], ax3 + [0, 2.8, 0], color=SLATE_DIM, stroke_width=2.0)
        relu_neg = Line(ax3 + [-3.1, 0, 0], ax3, color=SLATE_DIM, stroke_width=4.5)
        relu_pos = Line(ax3, ax3 + [2.6, 2.6, 0], color=EMERALD_NEON, stroke_width=5.0)
        relu_lbl = Text("ReLU(z): độ dốc = 1", font=FONT_MONO, font_size=22, color=EMERALD_NEON).move_to(ax3 + [1.75, 2.85, 0.0])
        zero_lbl = Text("z ≤ 0 → 0", font=FONT_MONO, font_size=20, color=SLATE_DIM).move_to(ax3 + [-1.85, 0.35, 0.0])

        # Uniform strong gradient bars
        bars3 = VGroup()
        lbls3 = VGroup()
        for idx in range(6):
            bx = -3.0 + idx * 1.2
            bar = Rectangle(width=0.72, height=1.85, fill_color=EMERALD_NEON, fill_opacity=0.85, stroke_width=0)
            bar.move_to([bx, -3.1 + 1.85 / 2.0, 0.0])
            lb = Text(f"L{6 - idx}", font=FONT_MONO, font_size=18, color=WHITE_SOFT).move_to([bx, -3.45, 0.0])
            bars3.add(bar)
            lbls3.add(lb)
        flow_title = Text("Tín hiệu Gradient giữ nguyên 100% qua mọi tầng hoạt động", font=FONT_SANS, font_size=21, color=EMERALD_NEON).move_to([0.0, -0.75, 0.0])

        self.play(FadeIn(cap3), FadeIn(pill3), Create(x3), Create(y3), run_time=0.9)
        t_cur += 0.9
        self.play(Create(relu_neg), Create(relu_pos), FadeIn(relu_lbl), FadeIn(zero_lbl), run_time=1.5)
        t_cur += 1.5
        self.play(FadeIn(flow_title), LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars3], lag_ratio=0.12), FadeIn(lbls3), run_time=1.8)
        t_cur += 1.8
        prog_t.set_value(t_cur / total_dur)
        advance(10.1)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(x3), FadeOut(y3), FadeOut(relu_neg), FadeOut(relu_pos),
                  FadeOut(relu_lbl), FadeOut(zero_lbl), FadeOut(flow_title), FadeOut(bars3), FadeOut(lbls3), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric GELU/SwiGLU smooth manifold (43.7 -> 55.1s)
        # =====================================================================
        tl["beat4_3d_gelu"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "GELU & SwiGLU 3D Isometric: Mượt mà quanh gốc tọa độ",
            "Tránh neuron chết cứng (Dying ReLU) · Tiêu chuẩn của Transformer",
            PURPLE_NEON,
        )
        pill4 = make_pill("GELU(x) = x · Φ(x)   |   SwiGLU(x) = SiLU(xW) ⊙ (xV)", PURPLE_NEON)
        top_badge = make_pill("Đường cong mịn cho đạo hàm liên tục khắp mọi miền!", CYAN_NEON, y=3.65, width=7.5, height=0.68, font=FONT_SANS, font_size=21)

        azim_t = ValueTracker(-0.55)
        morph_t = ValueTracker(0.0)

        def build_3d_act():
            az = azim_t.get_value()
            m = morph_t.get_value()  # 0 = sharp ReLU, 1 = smooth GELU
            elev = 0.50
            sc = 0.88
            cx3, cy3 = 0.0, -0.55
            grp = VGroup()
            grid = np.linspace(-2.2, 2.2, 11)

            def act_val(x: float, y: float) -> float:
                r = max(0.0, x) + 0.35 * max(0.0, y)
                g = _gelu(x) + 0.35 * _gelu(y)
                return ((1.0 - m) * r + m * g) * 0.72

            # X-lines
            for yv in grid:
                pts = [iso_project(xv, yv, act_val(xv, yv), az, elev, sc, cx3, cy3) for xv in grid]
                col = interpolate_color(ManimColor(CYAN_NEON), ManimColor(PURPLE_NEON), m)
                grp.add(VMobject(color=col, stroke_width=2.1, stroke_opacity=0.85).set_points_as_corners(pts))
            # Y-lines
            for xv in grid:
                pts = [iso_project(xv, yv, act_val(xv, yv), az, elev, sc, cx3, cy3) for yv in grid]
                col = interpolate_color(ManimColor(BLUE_NEON), ManimColor(GOLD_NEON), m)
                grp.add(VMobject(color=col, stroke_width=1.8, stroke_opacity=0.72).set_points_as_corners(pts))

            # Highlight origin smooth dip
            o_pt = iso_project(0.0, 0.0, act_val(0.0, 0.0), az, elev, sc, cx3, cy3)
            grp.add(Dot(o_pt, radius=0.11, color=GOLD_NEON))
            tag = "GELU / SwiGLU mượt" if m > 0.5 else "Gãy khúc ReLU"
            lbl = Text(tag, font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD).move_to(o_pt + [0.0, 1.35, 0.0])
            grp.add(lbl)
            return grp

        surf3d = make_redraw(build_3d_act)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(surf3d), run_time=1.0)
        t_cur += 1.0
        self.play(morph_t.animate.set_value(1.0), azim_t.animate.set_value(0.25), run_time=5.2, rate_func=smooth)
        t_cur += 5.2
        prog_t.set_value(t_cur / total_dur)
        self.play(azim_t.animate.set_value(0.75), run_time=4.6, rate_func=smooth)
        t_cur += 4.6
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(surf3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (55.1 -> 66.0s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Chọn đúng Hàm Kích hoạt cho từng Kiến trúc",
            "Bẻ cong không gian đặc trưng · Giữ luồng đạo hàm sống khỏe",
            CYAN_NEON,
        )
        pill5 = make_pill("CNN → ReLU   |   Transformer & LLM → GELU / SwiGLU", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Phi tuyến giúp mạng sâu học ranh giới cong phức tạp", font=FONT_SANS, font_size=23, color=ROSE_NEON, weight=BOLD),
            Text("2. Tránh Sigmoid / Tanh ở tầng ẩn vì dễ tắt Gradient", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("3. ReLU giữ đạo hàm bằng 1, tăng tốc mạng tích chập", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("4. GELU & SwiGLU mượt mà là chuẩn mực cho LLM", font=FONT_SANS, font_size=23, color=PURPLE_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to(card.get_center())
        if items.width > 7.1:
            items.scale_to_fit_width(7.1)

        self.play(FadeIn(cap5), FadeIn(pill5), FadeIn(card), LaggedStart(*[FadeIn(it, shift=RIGHT * 0.25) for it in items], lag_ratio=0.2), run_time=1.8)
        t_cur += 1.8
        prog_t.set_value(t_cur / total_dur)
        advance(max(0.5, total_dur - t_cur))

        tl["end"] = round(t_cur, 2)
        out_dir = Path(__file__).resolve().parent / "timelines"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "activation_isometric_relu.json").write_text(json.dumps(tl, indent=2) + "\n")
