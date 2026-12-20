"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Model Interpretability (Grad-CAM & SHAP).

Visualizes the Clever Hans snow-background shortcut trap, Grad-CAM gradient-
weighted feature map attribution, SHAP additive Shapley waterfall contributions,
and a 3D isometric Grad-CAM saliency elevation map.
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

# Exact SHAP additivity axiom check: base + sum(phi_i) = f(x)
SHAP_BASE = 0.50
SHAP_VALS = [0.24, 0.14, -0.09, 0.06]
SHAP_PRED = SHAP_BASE + sum(SHAP_VALS)
assert abs(SHAP_PRED - 0.85) < 1e-9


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
    ).move_to([0.0, y, 0.0])
    txt = Text(text, font=font, font_size=font_size, color=accent, weight=BOLD)
    if txt.width > width - 0.55:
        txt.scale_to_fit_width(width - 0.55)
    txt.move_to(box.get_center())
    return VGroup(box, txt)


class InterpIsometricGradCAM(Scene):
    def construct(self) -> None:
        tl = {}
        t_cursor = 0.0

        def mark(key: str) -> None:
            tl[key] = round(t_cursor, 3)

        def play_dt(*anims, run_time: float = 1.0, rate_func=smooth) -> None:
            nonlocal t_cursor
            self.play(*anims, run_time=run_time, rate_func=rate_func)
            t_cursor += run_time

        def wait_dt(dt: float) -> None:
            nonlocal t_cursor
            if dt > 0:
                self.wait(dt)
                t_cursor += dt

        rng = np.random.default_rng(201)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Giải Thích Mô Hình (XAI)", font=FONT_TITLE, font_size=36, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 50.0
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Black-box Shortcut Trap (Snow vs Wolf) (10.5s) ──
        mark("beat1_blackbox")
        cap = make_caption_pair(
            "Cái bẫy hộp đen: Đúng 99% nhưng nhìn nhầm nền tuyết!",
            "Mô hình học đường tắt (Shortcut) thay vì đặc trưng thực sự",
            ROSE_NEON,
        )
        pill = make_pill("Chính xác cao ≠ Lý do đúng!  Cần mở khóa hộp đen AI", ROSE_NEON)
        p1 = ValueTracker(0.0)

        def _build_bb():
            grp = VGroup()
            prog = p1.get_value()
            inp = RoundedRectangle(width=2.1, height=1.2, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([-2.7, 0.85, 0.0])
            inp_t = Text("Ảnh Sói", font=FONT_SANS, font_size=20, color=CYAN_NEON, weight=BOLD).move_to(inp.get_center())

            bb = RoundedRectangle(width=2.4, height=1.7, corner_radius=0.20, fill_color="#02050c", fill_opacity=0.98, stroke_color=ROSE_NEON, stroke_width=2.8).move_to([0.0, 0.85, 0.0])
            bb_t = Text("Hộp đen\n?", font=FONT_SANS, font_size=22, color=ROSE_NEON, weight=BOLD).move_to(bb.get_center())

            out = RoundedRectangle(width=2.1, height=1.2, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.2).move_to([2.7, 0.85, 0.0])
            out_t = Text("Sói: 99%", font=FONT_MONO, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to(out.get_center())

            grp.add(inp, inp_t, bb, bb_t, out, out_t,
                    Arrow(inp.get_right(), bb.get_left(), buff=0.06, color=CYAN_NEON),
                    Arrow(bb.get_right(), out.get_left(), buff=0.06, color=EMERALD_NEON))

            if prog > 0.40:
                warn = make_pill("Sự thật: Nó chỉ đang phát hiện nền tuyết trắng!", ROSE_NEON, y=-2.15, width=7.5, height=0.78, font=FONT_SANS, font_size=20)
                grp.add(warn)
            return grp

        m1 = make_redraw(_build_bb)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(9.3), run_time=8.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(10.5), run_time=0.6)

        # ── BEAT 2: Grad-CAM Formula & Weighted Feature Maps (9.5s) ──
        mark("beat2_gradcam")
        cap = make_caption_pair(
            "Grad-CAM: Trọng số hóa bản đồ đặc trưng bằng Gradient",
            "Nhân trọng số α_k với bản đồ A^k rồi qua ReLU giữ phần dương",
            ORANGE_NEON,
        )
        pill = make_pill("L_GradCAM = ReLU( Σ_k α_k · A^k )   với   α_k = GAP(∂y^c / ∂A^k)", ORANGE_NEON)
        p2 = ValueTracker(0.0)

        def _build_gcam():
            grp = VGroup()
            prog = p2.get_value()
            # 3 feature maps A^1, A^2, A^3 combining into Heatmap
            fms = [
                ("A¹ (α₁=0.62)", -2.4, 1.35, ORANGE_NEON),
                ("A² (α₂=0.31)", -2.4, -0.15, GOLD_NEON),
                ("A³ (α₃=0.07)", -2.4, -1.65, CYAN_NEON),
            ]
            for lbl, fx, fy, col in fms:
                box = RoundedRectangle(width=2.6, height=1.05, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=col, stroke_width=2.4).move_to([fx, fy, 0.0])
                t = Text(lbl, font=FONT_MONO, font_size=18, color=col, weight=BOLD).move_to(box.get_center())
                grp.add(box, t, Arrow([fx + 1.35, fy, 0.0], [0.85, -0.15, 0.0], buff=0.08, color=col, stroke_width=2.2))

            # Output 4x4 heatmap grid on right
            hm_x0, hm_y0 = 1.35, -1.25
            heat = [
                [0.1, 0.2, 0.2, 0.1],
                [0.2, 0.9, 1.0, 0.3],
                [0.2, 0.8, 0.9, 0.2],
                [0.1, 0.2, 0.1, 0.1],
            ]
            for r in range(4):
                for c in range(4):
                    v = heat[r][c] * prog
                    col = interpolate_color(ManimColor(NAVY_CARD), ManimColor(ORANGE_NEON), v)
                    sq = Square(side_length=0.58, fill_color=col, fill_opacity=0.92, stroke_color=SLATE_DIM, stroke_width=0.8).move_to([hm_x0 + c * 0.60, hm_y0 + (3 - r) * 0.60, 0.0])
                    grp.add(sq)
            grp.add(Text("Bản đồ nhiệt", font=FONT_SANS, font_size=19, color=GOLD_NEON, weight=BOLD).move_to([2.25, 1.45, 0.0]))
            return grp

        m2 = make_redraw(_build_gcam)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(11.3), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(18.8), run_time=7.5, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(20.0), run_time=0.6)

        # ── BEAT 3: SHAP Additive Waterfall (9.5s) ──
        mark("beat3_shap")
        cap = make_caption_pair(
            "SHAP: Chia công bằng đóng góp từng đặc trưng",
            "Dựa trên giá trị Shapley: f(x) = φ_0 + Σ φ_i",
            EMERALD_NEON,
        )
        pill = make_pill("0.50 (Gốc) + 0.24 + 0.14 − 0.09 + 0.06  =  0.85", EMERALD_NEON)
        p3 = ValueTracker(0.0)

        def _build_shap():
            grp = VGroup()
            prog = p3.get_value()
            feats = [
                ("Thu nhập cao", +0.24, EMERALD_NEON, 1.85),
                ("Lịch sử tín dụng", +0.14, EMERALD_NEON, 0.65),
                ("Nợ hiện tại", -0.09, ROSE_NEON, -0.55),
                ("Thời gian công tác", +0.06, EMERALD_NEON, -1.75),
            ]
            zero_x = 0.35
            grp.add(Line([zero_x, -2.4, 0.0], [zero_x, 2.45, 0.0], color=SLATE_DIM, stroke_width=2.0))
            for idx, (name, val, col, fy) in enumerate(feats):
                frac = max(0.0, min(1.0, prog * 4.5 - idx * 0.8))
                bw = abs(val) * 10.5 * frac
                bx = zero_x + bw / 2.0 if val > 0 else zero_x - bw / 2.0
                bar = Rectangle(width=max(0.04, bw), height=0.62, fill_color=col, fill_opacity=0.85, stroke_color=col, stroke_width=1.4).move_to([bx, fy, 0.0])
                lbl = Text(name, font=FONT_SANS, font_size=19, color=WHITE_SOFT, weight=BOLD).move_to([-2.15, fy, 0.0])
                vtxt = Text(f"{val:+.2f}", font=FONT_MONO, font_size=18, color=col, weight=BOLD).move_to([3.25 if val > 0 else -0.65, fy, 0.0])
                grp.add(bar, lbl, vtxt)

            note = make_pill("Cộng tổng mọi giá trị SHAP luôn khớp chính xác dự đoán f(x)!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m3 = make_redraw(_build_shap)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(20.8), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(28.3), run_time=7.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(29.5), run_time=0.6)

        # ── BEAT 4: 3D Isometric Saliency Elevation Heatmap (11.1s) ──
        mark("beat4_3d_heatmap")
        cap = make_caption_pair(
            "Bản đồ Saliency 3D Isometric: Vùng quyết định nổi cao",
            "Trục cao thể hiện trọng số đạo hàm trên từng điểm ảnh",
            GOLD_NEON,
        )
        pill = make_pill("Đỉnh cao 3D = Vùng ảnh ảnh hưởng mạnh nhất tới quyết định!", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_sal():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.58 + 0.35 * math.sin(prog * math.pi)
            elev = 0.45
            scale = 1.05
            cx, cy = 0.0, -0.65

            grid = np.linspace(-2.0, 2.0, 11)
            def sal(x, y):
                return 2.1 * prog * math.exp(-((x - 0.25) ** 2 + (y - 0.15) ** 2) / 0.75)

            for x in grid:
                pts = [iso_project(x, y, sal(x, y), azim, elev, scale, cx, cy) for y in grid]
                grp.add(VMobject(color=ORANGE_NEON, stroke_width=1.6, stroke_opacity=0.65).set_points_as_corners(pts))
            for y in grid:
                pts = [iso_project(x, y, sal(x, y), azim, elev, scale, cx, cy) for x in grid]
                grp.add(VMobject(color=GOLD_NEON, stroke_width=1.6, stroke_opacity=0.65).set_points_as_corners(pts))

            pk = iso_project(0.25, 0.15, sal(0.25, 0.15) + 0.12, azim, elev, scale, cx, cy)
            grp.add(Dot(pk, radius=0.16, color=GOLD_NEON))
            grp.add(Text("Vùng trọng tâm", font=FONT_SANS, font_size=18, color=GOLD_NEON, weight=BOLD).move_to(pk + np.array([0.0, 0.45, 0.0])))

            badge = make_pill("Kiểm chứng trực quan: AI nhìn đúng vật thể hay nhìn nhầm nền!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_sal)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(30.3), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(39.4), run_time=9.1, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(40.6), run_time=0.6)

        # ── BEAT 5: Summary Card (9.4s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Xây dựng AI Minh bạch, Tin cậy & An toàn",
            "Điều kiện tiên quyết cho Y tế, Tài chính & Xe tự hành",
            CYAN_NEON,
        )
        pill = make_pill("Grad-CAM (Ảnh)  +  SHAP (Bảng)  =  Gỡ lỗi & Tin cậy AI", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Phát hiện bẫy học đường tắt & thiên kiến dữ liệu", font=FONT_SANS, font_size=21, color=ROSE_NEON, weight=BOLD),
            Text("2. Grad-CAM tô sáng vùng quyết định của mạng CNN", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("3. SHAP phân bổ công bằng đóng góp từng đặc trưng", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("4. Bắt buộc cho kiểm định AI y khoa và tài chính", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(41.4), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.65), run_time=0.65)
        wait_dt(6.0)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "interp_isometric_gradcam.json").write_text(json.dumps(tl, indent=2) + "\n")
