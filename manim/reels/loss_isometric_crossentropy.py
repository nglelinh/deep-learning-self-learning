"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Classification Losses (MSE vs Cross-Entropy).

Visualizes why MSE + Sigmoid stalls on confident wrong predictions, Cross-Entropy -log(p)
penalty, the clean p - y gradient cancellation, and a 3D isometric convex Cross-Entropy bowl
vs flat MSE plateau. Ghost-free redraws and Unicode-only Text (no LaTeX).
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

# Exact math verification: -ln(0.01) = 4.60517
assert abs(-math.log(0.01) - 4.605170185988091) < 1e-9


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


class LossIsometricCrossEntropy(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 67.2

        rng = np.random.default_rng(24)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("Hàm Mất Mát: MSE vs Cross-Entropy", font=FONT_TITLE, font_size=36, color=CYAN_NEON, weight=BOLD)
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
        # BEAT 1: MSE + Sigmoid stall (0.0 -> 13.8s)
        # =====================================================================
        tl["beat1_mse_stall"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Dùng MSE cho Phân loại: Sai nặng nhưng học cực chậm!",
            "Độ dốc Sigmoid phẳng lỳ ở hai đầu → Bước cập nhật gần bằng 0",
            ROSE_NEON,
        )
        pill1 = make_pill("∂MSE/∂z = (p − y) · σ'(z)   |   Khi p=0.01, y=1 → σ' ≈ 0.01!", ROSE_NEON)

        card_a = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.2).move_to([0.0, 1.55, 0.0])
        txt_a = VGroup(
            Text("Dự đoán sai tự tin: p = 0.01 (Nhãn thật y = 1)", font=FONT_SANS, font_size=23, color=ROSE_NEON, weight=BOLD),
            Text("MSE chỉ phạt (0.01 − 1)² = 0.98 · Gradient bị ép × 0.01!", font=FONT_SANS, font_size=20, color=WHITE_SOFT),
        ).arrange(DOWN, buff=0.20).move_to(card_a.get_center())
        if txt_a.width > 6.9:
            txt_a.scale_to_fit_width(6.9)

        card_b = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.2).move_to([0.0, -1.05, 0.0])
        txt_b = VGroup(
            Text("Cross-Entropy: Phạt cực nặng −ln(0.01) = 4.61!", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("Gradient = p − y = −0.99 → Sửa sai lập tức với lực tối đa!", font=FONT_SANS, font_size=20, color=WHITE_SOFT),
        ).arrange(DOWN, buff=0.20).move_to(card_b.get_center())
        if txt_b.width > 6.9:
            txt_b.scale_to_fit_width(6.9)

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(card_a), FadeIn(txt_a), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(4.6)
        self.play(FadeIn(card_b), FadeIn(txt_b), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(6.2)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(card_a), FadeOut(txt_a), FadeOut(card_b), FadeOut(txt_b), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: Cross-Entropy -log(p) curve (13.8 -> 25.6s)
        # =====================================================================
        tl["beat2_ce_penalty"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Cross-Entropy = −log(p): Đo mức độ bất ngờ thông tin",
            "Xác suất đúng càng nhỏ, hình phạt càng vọt lên vô cực!",
            GOLD_NEON,
        )
        pill2 = make_pill("L_CE = −Σ y_i · log(p_i)   |   p → 0  ⇒  L_CE → +∞", GOLD_NEON)

        orig = np.array([-3.0, -2.55, 0.0])
        x_ax = Line(orig, orig + [6.2, 0, 0], color=SLATE_DIM, stroke_width=2.2)
        y_ax = Line(orig, orig + [0, 5.2, 0], color=SLATE_DIM, stroke_width=2.2)
        x_lbl = Text("Xác suất dự đoán p (cho nhãn đúng y = 1)", font=FONT_SANS, font_size=20, color=WHITE_SOFT).move_to([0.1, -3.1, 0.0])
        y_lbl = Text("Mất mát L", font=FONT_SANS, font_size=20, color=GOLD_NEON).move_to([-2.3, 2.95, 0.0])

        ps = np.linspace(0.015, 0.99, 80)
        ce_pts = [orig + [p * 5.8, min(4.8, -math.log(p) * 1.05), 0.0] for p in ps]
        mse_pts = [orig + [p * 5.8, ((1.0 - p) ** 2) * 1.05, 0.0] for p in ps]
        ce_curve = VMobject(color=GOLD_NEON, stroke_width=4.8).set_points_as_corners(ce_pts)
        mse_curve = VMobject(color=ROSE_NEON, stroke_width=3.8).set_points_as_corners(mse_pts)
        ce_tag = Text("Cross-Entropy −ln(p)", font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([0.3, 2.0, 0.0])
        mse_tag = Text("MSE (1 − p)²", font=FONT_SANS, font_size=21, color=ROSE_NEON, weight=BOLD).move_to([1.6, -1.65, 0.0])

        self.play(FadeIn(cap2), FadeIn(pill2), Create(x_ax), Create(y_ax), FadeIn(x_lbl), FadeIn(y_lbl), run_time=1.0)
        t_cur += 1.0
        self.play(Create(ce_curve), FadeIn(ce_tag), Create(mse_curve), FadeIn(mse_tag), run_time=1.8)
        t_cur += 1.8
        prog_t.set_value(t_cur / total_dur)
        advance(8.4)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(x_ax), FadeOut(y_ax), FadeOut(x_lbl), FadeOut(y_lbl),
                  FadeOut(ce_curve), FadeOut(mse_curve), FadeOut(ce_tag), FadeOut(mse_tag), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: Gradient cancellation magic (25.6 -> 40.5s)
        # =====================================================================
        tl["beat3_clean_grad"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "Phép màu đạo hàm: Triệt tiêu hoàn toàn bão hòa!",
            "Ghép Softmax/Sigmoid + Cross-Entropy → Gradient tinh gọn p − y",
            CYAN_NEON,
        )
        pill3 = make_pill("∂L / ∂z  =  (p − y) / [p(1−p)]  ×  p(1−p)  =  p − y !", CYAN_NEON)

        steps = VGroup()
        step_specs = [
            ("Bước 1: Đạo hàm Cross-Entropy theo p", "∂L / ∂p  =  (p − y) / [ p · (1 − p) ]", BLUE_NEON),
            ("Bước 2: Đạo hàm Sigmoid theo logit z", "∂p / ∂z  =  p · (1 − p)", PURPLE_NEON),
            ("Bước 3: Quy tắc chuỗi triệt tiêu mẫu số!", "∂L / ∂z  =  p − y   (Tỷ lệ thuận sai số!)", EMERALD_NEON),
        ]
        for idx, (title_s, eq_s, col) in enumerate(step_specs):
            box = RoundedRectangle(width=7.5, height=1.55, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=2.2)
            t_top = Text(title_s, font=FONT_SANS, font_size=21, color=col, weight=BOLD)
            t_bot = Text(eq_s, font=FONT_MONO, font_size=21, color=WHITE_SOFT)
            if t_bot.width > 6.9:
                t_bot.scale_to_fit_width(6.9)
            inner = VGroup(t_top, t_bot).arrange(DOWN, buff=0.18).move_to(box.get_center())
            steps.add(VGroup(box, inner))
        steps.arrange(DOWN, buff=0.45).move_to([0.0, 0.35, 0.0])

        self.play(FadeIn(cap3), FadeIn(pill3), run_time=0.8)
        t_cur += 0.8
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.25) for s in steps], lag_ratio=0.35), run_time=2.8)
        t_cur += 2.8
        prog_t.set_value(t_cur / total_dur)
        advance(10.7)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(steps), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Convex Bowl vs Flat MSE Plateau (40.5 -> 54.2s)
        # =====================================================================
        tl["beat4_3d_bowl"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "Mặt Mất mát 3D Isometric: Thung lũng lồi Cross-Entropy",
            "Không còn cao nguyên kẹt gradient · Quả cầu trượt thẳng về đáy!",
            EMERALD_NEON,
        )
        pill4 = make_pill("L_CE(w) lồi chặt → Hội tụ nhanh & ổn định tới cực tiểu toàn cục", EMERALD_NEON)
        top_badge = make_pill("Chuyển từ cao nguyên MSE phẳng sang thung lũng lồi Cross-Entropy", GOLD_NEON, y=3.65, width=7.6, height=0.68, font=FONT_SANS, font_size=20)

        azim_t = ValueTracker(-0.5)
        morph_t = ValueTracker(0.0)
        ball_t = ValueTracker(0.0)

        def build_3d_loss():
            az = azim_t.get_value()
            m = morph_t.get_value()
            bt = ball_t.get_value()
            elev = 0.52
            sc = 0.88
            cx3, cy3 = 0.0, -0.75
            grp = VGroup()
            grid = np.linspace(-2.1, 2.1, 11)

            def loss_z(x: float, y: float) -> float:
                # MSE + sigmoid plateau (flat far from 0, non-convex bump)
                sig = 1.0 / (1.0 + math.exp(-(x + 0.5 * y)))
                z_mse = 2.0 * ((1.0 - sig) ** 2)
                # Convex CE bowl
                z_ce = 0.45 * (x * x + y * y)
                return (1.0 - m) * z_mse + m * z_ce

            for yv in grid:
                pts = [iso_project(xv, yv, loss_z(xv, yv), az, elev, sc, cx3, cy3) for xv in grid]
                col = interpolate_color(ManimColor(ROSE_NEON), ManimColor(EMERALD_NEON), m)
                grp.add(VMobject(color=col, stroke_width=2.0, stroke_opacity=0.82).set_points_as_corners(pts))
            for xv in grid:
                pts = [iso_project(xv, yv, loss_z(xv, yv), az, elev, sc, cx3, cy3) for yv in grid]
                col = interpolate_color(ManimColor(ORANGE_NEON), ManimColor(CYAN_NEON), m)
                grp.add(VMobject(color=col, stroke_width=1.7, stroke_opacity=0.70).set_points_as_corners(pts))

            bx = -1.75 * (1.0 - bt)
            by = -1.25 * (1.0 - bt)
            bz = loss_z(bx, by) + 0.14
            b_pt = iso_project(bx, by, bz, az, elev, sc, cx3, cy3)
            grp.add(Dot(b_pt, radius=0.14, color=GOLD_NEON))
            lbl = Text("Cực tiểu toàn cục" if bt > 0.7 else "Đang tối ưu w*", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD).move_to(b_pt + [0.0, 0.55, 0.0])
            grp.add(lbl)
            return grp

        bowl3d = make_redraw(build_3d_loss)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(bowl3d), run_time=1.0)
        t_cur += 1.0
        self.play(morph_t.animate.set_value(1.0), azim_t.animate.set_value(0.15), run_time=5.0, rate_func=smooth)
        t_cur += 5.0
        prog_t.set_value(t_cur / total_dur)
        self.play(ball_t.animate.set_value(1.0), azim_t.animate.set_value(0.65), run_time=7.1, rate_func=smooth)
        t_cur += 7.1
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(bowl3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (54.2 -> 67.2s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Chọn Hàm Mất mát khớp với Phân phối Dữ liệu",
            "Tối thiểu Cross-Entropy ⇔ Kéo phân phối dự đoán sát thực tế",
            CYAN_NEON,
        )
        pill5 = make_pill("Hồi quy → MSE / Huber   |   Phân loại → Cross-Entropy", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. MSE + Sigmoid dễ bị bão hòa khi dự đoán sai tự tin", font=FONT_SANS, font_size=23, color=ROSE_NEON, weight=BOLD),
            Text("2. Cross-Entropy −log(p) phạt cực nặng sai lầm tự tin", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("3. Đạo hàm rút gọn còn p − y, hội tụ nhanh & mượt", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("4. Tối thiểu Cross-Entropy tương đương giảm KL Divergence", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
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
        (out_dir / "loss_isometric_crossentropy.json").write_text(json.dumps(tl, indent=2) + "\n")
