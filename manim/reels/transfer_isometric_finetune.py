"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Transfer Learning & Fine-Tuning.

Visualizes training from scratch vs reusing pretrained feature hierarchies,
contrasts Frozen Feature Extraction vs Full Fine-Tuning (low lr), and shows
a 3D isometric frozen backbone topped by an adapting domain-specific head.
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

# LoRA rank-r parameter ratio check: d=4096, r=16 => 2*r/d = 0.78%
LORA_RATIO = (2.0 * 16.0) / 4096.0
assert abs(LORA_RATIO - 0.0078125) < 1e-9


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


class TransferIsometricFinetune(Scene):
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

        rng = np.random.default_rng(191)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Transfer Learning & Fine-Tuning", font=FONT_TITLE, font_size=34, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 50.5
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: From Scratch vs Pretrained Convergence (10.1s) ──
        mark("beat1_scratch_cost")
        cap = make_caption_pair(
            "Huấn luyện từ đầu quá đắt khi dữ liệu đích ít!",
            "Transfer Learning hội tụ nhanh & chính xác hơn ngay từ epoch đầu",
            ROSE_NEON,
        )
        pill = make_pill("2.000 ảnh X-quang:  Từ đầu ~64%   vs   Transfer ~94%!", EMERALD_NEON)
        p1 = ValueTracker(0.0)

        def _build_curves():
            grp = VGroup()
            prog = p1.get_value()
            ax_x0, ax_y0 = -3.1, -2.2
            grp.add(Line([ax_x0, ax_y0, 0.0], [3.2, ax_y0, 0.0], color=SLATE_DIM, stroke_width=2.0))
            grp.add(Line([ax_x0, ax_y0, 0.0], [ax_x0, 2.3, 0.0], color=SLATE_DIM, stroke_width=2.0))
            grp.add(Text("Độ chính xác", font=FONT_SANS, font_size=17, color=SLATE_DIM).move_to([-2.4, 2.55, 0.0]))
            grp.add(Text("Epoch →", font=FONT_SANS, font_size=17, color=SLATE_DIM).move_to([0.1, -2.65, 0.0]))

            ts = np.linspace(0.0, max(0.05, prog), 60)
            tr_pts = [np.array([ax_x0 + 6.0 * t, ax_y0 + 4.1 * (0.58 + 0.37 * (1 - math.exp(-5.0 * t))), 0.0]) for t in ts]
            sc_pts = [np.array([ax_x0 + 6.0 * t, ax_y0 + 4.1 * (0.18 + 0.46 * (1 - math.exp(-1.8 * t))), 0.0]) for t in ts]
            if len(tr_pts) >= 2:
                grp.add(VMobject(color=EMERALD_NEON, stroke_width=4.0).set_points_as_corners(tr_pts))
                grp.add(VMobject(color=ROSE_NEON, stroke_width=3.2).set_points_as_corners(sc_pts))
            grp.add(Text("Transfer Learning (94%)", font=FONT_SANS, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to([1.3, 1.95, 0.0]))
            grp.add(Text("Train từ đầu (64%)", font=FONT_SANS, font_size=19, color=ROSE_NEON, weight=BOLD).move_to([1.4, -0.15, 0.0]))
            return grp

        m1 = make_redraw(_build_curves)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(8.9), run_time=8.1, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(10.1), run_time=0.6)

        # ── BEAT 2: Feature Hierarchy (General -> Specific) (10.0s) ──
        mark("beat2_hierarchy")
        cap = make_caption_pair(
            "Phân cấp đặc trưng: Từ phổ quát đến chuyên biệt",
            "Tầng thấp học cạnh & họa tiết · Tầng cao học khái niệm bài toán",
            CYAN_NEON,
        )
        pill = make_pill("Tầng 1–N (Phổ quát, tái sử dụng)  →  Đầu phân loại (Thay mới)", CYAN_NEON)
        p2 = ValueTracker(0.0)

        def _build_hier():
            grp = VGroup()
            prog = p2.get_value()
            layers = [
                ("Tầng đỉnh: Đầu phân loại mới (X-quang)", GOLD_NEON, 2.15, True),
                ("Tầng cao: Hình dạng & bộ phận đối tượng", PURPLE_NEON, 0.70, False),
                ("Tầng giữa: Họa tiết, góc & bề mặt", CYAN_NEON, -0.75, False),
                ("Tầng đầu: Cạnh, màu sắc & độ tương phản", BLUE_NEON, -2.20, False),
            ]
            for idx, (txt, col, ly, is_new) in enumerate(layers):
                lit = prog >= (3 - idx) * 0.22
                a = 1.0 if lit else 0.22
                box = RoundedRectangle(width=7.3, height=1.05, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95 * a, stroke_color=col, stroke_width=3.0 if is_new else 2.2).move_to([0.0, ly, 0.0])
                t = Text(txt, font=FONT_SANS, font_size=19, color=col, weight=BOLD, fill_opacity=a)
                if t.width > 6.8:
                    t.scale_to_fit_width(6.8)
                t.move_to(box.get_center())
                grp.add(box, t)
            return grp

        m2 = make_redraw(_build_hier)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(10.9), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(18.9), run_time=8.0, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(20.1), run_time=0.6)

        # ── BEAT 3: Two Strategies (Freeze vs Low-LR Fine-Tune) (10.5s) ──
        mark("beat3_strategies")
        cap = make_caption_pair(
            "Hai chiến lược: Đóng băng vs Tinh chỉnh toàn mạng",
            "Dữ liệu ít → Freeze Backbone · Dữ liệu lớn → Fine-Tune lr nhỏ",
            ORANGE_NEON,
        )
        pill = make_pill("Freeze: θ_head mới  |  Fine-Tune: lr = 1e−5 (tránh quên tri thức!)", ORANGE_NEON)
        p3 = ValueTracker(0.0)

        def _build_strat():
            grp = VGroup()
            prog = p3.get_value()
            c1 = RoundedRectangle(width=7.5, height=1.95, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.6).move_to([0.0, 1.60, 0.0])
            c1_h = Text("1. Feature Extraction (Đóng băng thân)", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD).move_to([0.0, 2.05, 0.0])
            c1_d = Text("Chỉ cập nhật đầu phân loại mới · Chống Overfitting khi dữ liệu ít", font=FONT_SANS, font_size=18, color=WHITE_SOFT).move_to([0.0, 1.15, 0.0])
            if c1_d.width > 7.0:
                c1_d.scale_to_fit_width(7.0)

            a2 = 1.0 if prog > 0.35 else 0.22
            c2 = RoundedRectangle(width=7.5, height=1.95, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95 * a2, stroke_color=ORANGE_NEON, stroke_width=2.6 * a2).move_to([0.0, -0.90, 0.0])
            c2_h = Text("2. Full Fine-Tuning (Mở khóa toàn mạng)", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD, fill_opacity=a2).move_to([0.0, -0.45, 0.0])
            c2_d = Text("Dùng tốc độ học rất nhỏ (1e−5) để chỉnh nhẹ mà không phá đặc trưng", font=FONT_SANS, font_size=18, color=WHITE_SOFT, fill_opacity=a2).move_to([0.0, -1.35, 0.0])
            if c2_d.width > 7.0:
                c2_d.scale_to_fit_width(7.0)

            grp.add(c1, c1_h, c1_d, c2, c2_h, c2_d)
            tag = make_pill("LoRA: chỉ học ma trận hạng thấp ΔW = B·A (< 1% tham số!)", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(tag)
            return grp

        m3 = make_redraw(_build_strat)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(20.9), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(29.4), run_time=8.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(30.6), run_time=0.6)

        # ── BEAT 4: 3D Isometric Frozen Backbone + Adapting Head (10.1s) ──
        mark("beat4_3d_adapt")
        cap = make_caption_pair(
            "Thân 3D Isometric cố định + Tầng Đỉnh thích ứng miền",
            "Giữ vững bản đồ đặc trưng nền · Xoay tầng đỉnh khớp bài toán mới",
            GOLD_NEON,
        )
        pill = make_pill("W_new = W_0 (đóng băng) + B·A (thích ứng hạng thấp)", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_tl():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.60
            elev = 0.44
            scale = 1.15
            cx, cy = 0.0, -0.35

            # 3 frozen blue backbone slabs
            for k in range(3):
                zv = -1.6 + k * 0.95
                corners = [
                    iso_project(-1.45, -1.15, zv, azim, elev, scale, cx, cy),
                    iso_project(1.45, -1.15, zv, azim, elev, scale, cx, cy),
                    iso_project(1.45, 1.15, zv, azim, elev, scale, cx, cy),
                    iso_project(-1.45, 1.15, zv, azim, elev, scale, cx, cy),
                ]
                grp.add(Polygon(*corners, fill_color=BLUE_NEON, fill_opacity=0.24, stroke_color=CYAN_NEON, stroke_width=2.0))

            # Top adapting gold head slab rotating smoothly into alignment
            top_azim = azim + 0.75 * (1.0 - prog)
            top_z = 1.45
            top_corners = [
                iso_project(-1.35, -1.05, top_z, top_azim, elev, scale, cx, cy),
                iso_project(1.35, -1.05, top_z, top_azim, elev, scale, cx, cy),
                iso_project(1.35, 1.05, top_z, top_azim, elev, scale, cx, cy),
                iso_project(-1.35, 1.05, top_z, top_azim, elev, scale, cx, cy),
            ]
            grp.add(Polygon(*top_corners, fill_color=GOLD_NEON, fill_opacity=0.35, stroke_color=GOLD_NEON, stroke_width=3.2))
            grp.add(Text("Tầng đỉnh thích ứng", font=FONT_SANS, font_size=18, color=GOLD_NEON, weight=BOLD).move_to([2.4, 1.75, 0.0]))
            grp.add(Text("Thân đóng băng", font=FONT_SANS, font_size=18, color=CYAN_NEON, weight=BOLD).move_to([2.4, -1.25, 0.0]))

            badge = make_pill("Tái sử dụng 99% tri thức nền tảng → Huấn luyện nhanh gấp 10×!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_tl)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(31.4), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(39.5), run_time=8.1, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(40.7), run_time=0.6)

        # ── BEAT 5: Summary Card (9.8s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Đứng trên vai những Mô hình Nền tảng khổng lồ",
            "Từ ResNet, ViT đến LoRA tinh chỉnh LLM trên 1 GPU đơn lẻ",
            CYAN_NEON,
        )
        pill = make_pill("Pretrain rộng  →  Transfer / LoRA hẹp  =  Hiệu quả tối đa!", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Tái sử dụng tầng đặc trưng phổ quát từ tập dữ liệu lớn", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. Đóng băng phần thân khi dữ liệu đích nhỏ để tránh học vẹt", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("3. Mở khóa tinh chỉnh với lr rất nhỏ khi dữ liệu đủ lớn", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("4. LoRA chỉ học ΔW = B·A giúp tinh chỉnh LLM siêu tiết kiệm", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(41.5), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(6.2)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "transfer_isometric_finetune.json").write_text(json.dumps(tl, indent=2) + "\n")
