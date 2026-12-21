"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Weight Initialization (Xavier & He).

Visualizes why zero-init causes symmetry collapse, why naive N(0,1) explodes or vanishes across
10 layers, Xavier vs He variance formulas, and a 3D isometric variance-preserving signal cylinder.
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

# Exact He variance check: ReLU halves variance => Var(W) = 2 / n_in => 0.5 * n_in * (2/n_in) = 1.0
assert abs(0.5 * 512 * (2.0 / 512) - 1.0) < 1e-12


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


class InitIsometricXavierHe(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 59.5

        rng = np.random.default_rng(28)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("Khởi Tạo Trọng Số: Xavier & He", font=FONT_TITLE, font_size=36, color=CYAN_NEON, weight=BOLD)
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
        # BEAT 1: Zero Init -> Symmetry Collapse (0.0 -> 11.2s)
        # =====================================================================
        tl["beat1_zero_symmetry"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Khởi tạo W = 0: Bẫy Đối xứng tê liệt cả tầng!",
            "Mọi neuron nhận đạo hàm y hệt nhau → 1.000 neuron như đúng 1!",
            ROSE_NEON,
        )
        pill1 = make_pill("W = 0  ⇒  h₁ = h₂ = ... = h_n  ⇒  ∂L/∂w₁ = ∂L/∂w₂ (Mãi giống nhau!)", ROSE_NEON)

        in_node = Circle(radius=0.45, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.5).move_to([-2.7, 0.45, 0.0])
        in_lbl = Text("x", font=FONT_MONO, font_size=26, color=CYAN_NEON, weight=BOLD).move_to(in_node.get_center())
        out_node = Circle(radius=0.45, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.5).move_to([2.7, 0.45, 0.0])
        out_lbl = Text("ŷ", font=FONT_MONO, font_size=26, color=EMERALD_NEON, weight=BOLD).move_to(out_node.get_center())

        mid_nodes = VGroup()
        edges = VGroup()
        for idx, yv in enumerate([2.15, 0.45, -1.25]):
            c = Circle(radius=0.48, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.6).move_to([0.0, yv, 0.0])
            lb = Text("w=0", font=FONT_MONO, font_size=20, color=ROSE_NEON, weight=BOLD).move_to(c.get_center())
            mid_nodes.add(VGroup(c, lb))
            edges.add(Line(in_node.get_right(), c.get_left(), color=ROSE_NEON, stroke_width=2.2))
            edges.add(Line(c.get_right(), out_node.get_left(), color=ROSE_NEON, stroke_width=2.2))
        sym_note = make_pill("Cần phá vỡ đối xứng bằng khởi tạo ngẫu nhiên có kiểm soát!", GOLD_NEON, y=-2.85, width=7.5, height=0.70, font=FONT_SANS, font_size=20)

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(in_node), FadeIn(in_lbl), FadeIn(out_node), FadeIn(out_lbl),
                  FadeIn(edges), FadeIn(mid_nodes), run_time=1.3)
        t_cur += 1.3
        self.play(FadeIn(sym_note), run_time=0.9)
        t_cur += 0.9
        prog_t.set_value(t_cur / total_dur)
        advance(8.4)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(in_node), FadeOut(in_lbl), FadeOut(out_node), FadeOut(out_lbl),
                  FadeOut(edges), FadeOut(mid_nodes), FadeOut(sym_note), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: Variance Explosion / Collapse (11.2 -> 22.6s)
        # =====================================================================
        tl["beat2_variance_chaos"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Phương sai sai lệch: Bùng nổ (NaN) hoặc Tắt ngóm (0)!",
            "Chỉ sau 10 tầng, tín hiệu nhân lũy thừa lệch khỏi miền học",
            ORANGE_NEON,
        )
        pill2 = make_pill("Var quá lớn → 10^10 (NaN!)   |   Var quá nhỏ → 10⁻¹⁰ (Chết tín hiệu!)", ORANGE_NEON)

        def make_bar_row(y0: float, title: str, heights: list[float], col: str):
            grp = VGroup()
            grp.add(Text(title, font=FONT_SANS, font_size=21, color=col, weight=BOLD).move_to([0.0, y0 + 1.55, 0.0]))
            for i, h in enumerate(heights):
                bx = -2.8 + i * 1.12
                bar = Rectangle(width=0.68, height=max(0.08, h), fill_color=col, fill_opacity=0.85, stroke_width=0).move_to([bx, y0 - 0.35 + max(0.08, h) / 2.0, 0.0])
                lb = Text(f"L{i + 1}", font=FONT_MONO, font_size=17, color=WHITE_SOFT).move_to([bx, y0 - 0.68, 0.0])
                grp.add(bar, lb)
            return grp

        row_exp = make_bar_row(1.45, "Khởi tạo quá lớn (σ = 1.0): Bùng nổ!", [0.22, 0.42, 0.72, 1.12, 1.48, 1.72], ROSE_NEON)
        row_van = make_bar_row(-2.05, "Khởi tạo quá nhỏ (σ = 0.01): Tắt lịm!", [1.55, 0.75, 0.34, 0.16, 0.10, 0.08], ORANGE_NEON)

        self.play(FadeIn(cap2), FadeIn(pill2), FadeIn(row_exp), run_time=1.2)
        t_cur += 1.2
        self.play(FadeIn(row_van), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(8.4)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(row_exp), FadeOut(row_van), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: Xavier vs He Formulas (22.6 -> 37.4s)
        # =====================================================================
        tl["beat3_xavier_he"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "Xavier & He: Bảo toàn Phương sai Var(h) = 1 qua mọi tầng!",
            "Xavier cho Tanh/Sigmoid · He nhân đôi phương sai bù nửa âm ReLU",
            EMERALD_NEON,
        )
        pill3 = make_pill("Xavier: Var = 2/(n_in + n_out)   |   He (ReLU): Var = 2 / n_in", EMERALD_NEON)

        c_xav = RoundedRectangle(width=7.5, height=1.95, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=BLUE_NEON, stroke_width=2.4).move_to([0.0, 1.65, 0.0])
        t_xav = VGroup(
            Text("Xavier / Glorot Initialization (Tanh, Sigmoid)", font=FONT_SANS, font_size=22, color=BLUE_NEON, weight=BOLD),
            Text("Var(W)  =  2 / (n_in + n_out)", font=FONT_MONO, font_size=23, color=WHITE_SOFT),
            Text("Cân bằng cả chiều xuôi lẫn chiều lan truyền ngược", font=FONT_SANS, font_size=19, color=CYAN_NEON),
        ).arrange(DOWN, buff=0.18).move_to(c_xav.get_center())
        if t_xav.width > 6.9:
            t_xav.scale_to_fit_width(6.9)

        c_he = RoundedRectangle(width=7.5, height=1.95, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.4).move_to([0.0, -1.05, 0.0])
        t_he = VGroup(
            Text("He / Kaiming Initialization (ReLU, GELU, SwiGLU)", font=FONT_SANS, font_size=22, color=EMERALD_NEON, weight=BOLD),
            Text("Var(W)  =  2 / n_in", font=FONT_MONO, font_size=23, color=WHITE_SOFT),
            Text("Nhân hệ số 2 vì ReLU cắt bỏ đúng 50% phần âm!", font=FONT_SANS, font_size=19, color=GOLD_NEON),
        ).arrange(DOWN, buff=0.18).move_to(c_he.get_center())
        if t_he.width > 6.9:
            t_he.scale_to_fit_width(6.9)

        self.play(FadeIn(cap3), FadeIn(pill3), FadeIn(c_xav), FadeIn(t_xav), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(4.6)
        self.play(FadeIn(c_he), FadeIn(t_he), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(7.0)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(c_xav), FadeOut(t_xav), FadeOut(c_he), FadeOut(t_he), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Variance-Preserving Signal Cylinder (37.4 -> 49.5s)
        # =====================================================================
        tl["beat4_3d_tunnel"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "Ống Tín hiệu 3D Isometric: Phễu tắt dần → Trụ He ổn định",
            "Giữ nguyên bán kính phương sai xuyên suốt hàng chục tầng sâu!",
            CYAN_NEON,
        )
        pill4 = make_pill("Var(h_1) ≈ Var(h_5) ≈ Var(h_20) ≈ 1.0  (Huấn luyện mượt ngay epoch 1!)", CYAN_NEON)
        top_badge = make_pill("Khởi tạo He mở khóa khả năng huấn luyện mạng cực sâu!", EMERALD_NEON, y=3.65, width=7.5, height=0.68, font=FONT_SANS, font_size=20)

        azim_t = ValueTracker(-0.55)
        fix_t = ValueTracker(0.0)

        def build_3d_tunnel():
            az = azim_t.get_value()
            f = fix_t.get_value()  # 0 = decaying cone, 1 = uniform cylinder
            elev = 0.45
            sc = 0.88
            cx3, cy3 = 0.0, -0.55
            grp = VGroup()

            layers = np.linspace(-2.2, 2.2, 7)
            angles = np.linspace(0, 2 * math.pi, 22)
            for idx, x_l in enumerate(layers):
                r_bad = 1.45 * (0.72 ** idx)
                r_good = 1.15
                rad = (1.0 - f) * r_bad + f * r_good
                pts = [iso_project(x_l, rad * math.cos(a), rad * math.sin(a), az, elev, sc, cx3, cy3) for a in angles]
                col = interpolate_color(ManimColor(ROSE_NEON), ManimColor(EMERALD_NEON), f)
                grp.add(VMobject(color=col, stroke_width=2.6, stroke_opacity=0.88).set_points_as_corners(pts))

            # Longitudinal guide rails
            for a in [0, math.pi / 2, math.pi, 3 * math.pi / 2]:
                rail_pts = []
                for idx, x_l in enumerate(layers):
                    rad = (1.0 - f) * (1.45 * (0.72 ** idx)) + f * 1.15
                    rail_pts.append(iso_project(x_l, rad * math.cos(a), rad * math.sin(a), az, elev, sc, cx3, cy3))
                col = interpolate_color(ManimColor(ORANGE_NEON), ManimColor(CYAN_NEON), f)
                grp.add(VMobject(color=col, stroke_width=1.6, stroke_opacity=0.65).set_points_as_corners(rail_pts))

            tag = "Trụ phương sai He: Var ≈ 1.0!" if f > 0.6 else "Khởi tạo sai: Tín hiệu tắt dần!"
            grp.add(Text(tag, font=FONT_SANS, font_size=22, color=EMERALD_NEON if f > 0.6 else ROSE_NEON, weight=BOLD).move_to([0.0, -3.25, 0.0]))
            return grp

        tun3d = make_redraw(build_3d_tunnel)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(tun3d), run_time=1.0)
        t_cur += 1.0
        self.play(fix_t.animate.set_value(1.0), azim_t.animate.set_value(0.15), run_time=5.8, rate_func=smooth)
        t_cur += 5.8
        prog_t.set_value(t_cur / total_dur)
        self.play(azim_t.animate.set_value(0.60), run_time=4.7, rate_func=smooth)
        t_cur += 4.7
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(tun3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (49.5 -> 59.5s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Điểm xuất phát quyết định tốc độ hội tụ",
            "Phá vỡ đối xứng · Giữ phương sai ổn định xuyên suốt mạng sâu",
            CYAN_NEON,
        )
        pill5 = make_pill("Tanh/Sigmoid → Xavier   |   ReLU/GELU → He (Kaiming)", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Tuyệt đối không khởi tạo toàn bộ trọng số bằng 0", font=FONT_SANS, font_size=23, color=ROSE_NEON, weight=BOLD),
            Text("2. Phương sai sai lệch làm tín hiệu nổ hoặc tắt sau vài tầng", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("3. Dùng Xavier cho tầng đối xứng như Tanh và Sigmoid", font=FONT_SANS, font_size=23, color=BLUE_NEON, weight=BOLD),
            Text("4. Dùng He (2/n_in) cho mạng ReLU, GELU và Transformer", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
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
        (out_dir / "init_isometric_xavier_he.json").write_text(json.dumps(tl, indent=2) + "\n")
