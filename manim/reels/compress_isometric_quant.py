"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Model Compression.

Visualizes the memory bottleneck of FP32 billion-parameter models, Magnitude
Pruning into sparse matrices, FP32 -> INT8/INT4 Quantization (4x-8x memory cut),
and 3D isometric Teacher-to-Student Knowledge Distillation with temperature T.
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

# Exact memory footprint sanity check for a 7B model: FP32=28GB, INT8=7GB, INT4=3.5GB
MEM_FP32_GB = 7.0 * 4.0
MEM_INT8_GB = 7.0 * 1.0
MEM_INT4_GB = 7.0 * 0.5
assert abs(MEM_FP32_GB / MEM_INT4_GB - 8.0) < 1e-9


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


class CompressIsometricQuant(Scene):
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

        rng = np.random.default_rng(181)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Nén Mô Hình Học Sâu", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 48.1
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Memory Bottleneck of Billion-Param Models (9.1s) ──
        mark("beat1_bloat")
        cap = make_caption_pair(
            "Mô hình hàng tỷ tham số: Quá nặng cho thiết bị biên!",
            "Mô hình 7B ở FP32 chiếm tới 28 GB RAM chỉ để lưu trọng số",
            ROSE_NEON,
        )
        pill = make_pill("7B × 4 byte (FP32) = 28 GB  →  Vượt xa RAM điện thoại!", ROSE_NEON)
        p1 = ValueTracker(0.0)

        def _build_mem():
            grp = VGroup()
            prog = p1.get_value()
            bars = [
                ("FP32 (32-bit)", 28.0, ROSE_NEON, -2.2),
                ("FP16 (16-bit)", 14.0, ORANGE_NEON, -0.7),
                ("INT8 (8-bit)", 7.0, CYAN_NEON, 0.8),
                ("INT4 (4-bit)", 3.5, EMERALD_NEON, 2.3),
            ]
            base_y = -2.45
            grp.add(Line([-3.5, base_y, 0.0], [3.5, base_y, 0.0], color=SLATE_DIM, stroke_width=2.0))
            for idx, (lbl, gb, col, bx) in enumerate(bars):
                frac = max(0.05, min(1.0, prog * 4.2 - idx * 0.75))
                bh = (gb / 28.0) * 4.2 * frac
                r = Rectangle(width=1.05, height=max(0.08, bh), fill_color=col, fill_opacity=0.82, stroke_color=col, stroke_width=1.6).move_to([bx, base_y + max(0.08, bh) / 2.0, 0.0])
                v = Text(f"{gb:.1f} GB", font=FONT_MONO, font_size=16, color=col, weight=BOLD).move_to([bx, base_y + bh + 0.30, 0.0])
                t = Text(lbl.split(" ")[0], font=FONT_MONO, font_size=17, color=WHITE_SOFT).move_to([bx, base_y - 0.35, 0.0])
                grp.add(r, v, t)
            return grp

        m1 = make_redraw(_build_mem)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(7.9), run_time=7.1, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(9.1), run_time=0.6)

        # ── BEAT 2: Magnitude Pruning (Dense -> Sparse Matrix) (8.9s) ──
        mark("beat2_pruning")
        cap = make_caption_pair(
            "1. Cắt tỉa (Pruning): Xóa trọng số gần bằng 0",
            "Biến ma trận dày đặc thành ma trận thưa mà giữ nguyên độ chính xác",
            ORANGE_NEON,
        )
        pill = make_pill("M_ij = 1 nếu |W_ij| ≥ θ, ngược lại 0   →   W_pruned = M ⊙ W", ORANGE_NEON)
        p2 = ValueTracker(0.0)

        MAT = [
            [0.82, 0.03, -0.74, 0.01],
            [-0.02, 0.91, 0.04, -0.65],
            [0.05, -0.01, 0.78, 0.02],
            [-0.88, 0.02, -0.03, 0.69],
        ]

        def _build_prune():
            grp = VGroup()
            prog = p2.get_value()
            pruned_cnt = 0
            for r in range(4):
                for c in range(4):
                    val = MAT[r][c]
                    is_small = abs(val) < 0.10
                    cut = is_small and (prog > 0.35)
                    if cut:
                        pruned_cnt += 1
                    bx = -2.1 + c * 1.4
                    by = 2.0 - r * 1.2
                    col = SLATE_DIM if cut else (CYAN_NEON if not is_small else ORANGE_NEON)
                    box = RoundedRectangle(width=1.18, height=0.95, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.40 if cut else 0.94, stroke_color=col, stroke_width=1.4 if cut else 2.4).move_to([bx, by, 0.0])
                    txt = Text("0" if cut else f"{val:+.2f}", font=FONT_MONO, font_size=18, color=col, weight=BOLD if not cut else NORMAL).move_to(box.get_center())
                    grp.add(box, txt)
            sparsity = int(round(100 * pruned_cnt / 16))
            note = make_pill(f"Độ thưa (Sparsity): {sparsity}% trọng số đã được cắt gọn!", ORANGE_NEON, y=-3.25, width=7.5, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m2 = make_redraw(_build_prune)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(9.9), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(16.8), run_time=6.9, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(18.0), run_time=0.6)

        # ── BEAT 3: Quantization (FP32 -> INT8 / INT4) (10.4s) ──
        mark("beat3_quant")
        cap = make_caption_pair(
            "2. Lượng tử hóa: Ánh xạ số thực FP32 → Số nguyên INT8/4",
            "Chia khoảng liên tục thành các bậc rời rạc → Giảm 4×–8× RAM!",
            EMERALD_NEON,
        )
        pill = make_pill("q = clamp( round(x / s) + z,  q_min, q_max )", EMERALD_NEON)
        p3 = ValueTracker(0.0)

        def _build_quant():
            grp = VGroup()
            prog = p3.get_value()
            xs = np.linspace(-3.2, 3.2, 120)
            base_y = -0.35

            # Continuous FP32 sine-like curve vs quantized staircase
            cont_pts = [np.array([x, base_y + 1.85 * math.sin(x * 0.9), 0.0]) for x in xs]
            grp.add(VMobject(color=CYAN_NEON, stroke_width=2.6, stroke_opacity=0.60).set_points_as_corners(cont_pts))

            # Quantized levels (8 discrete steps)
            q_pts = []
            for x in xs:
                y_raw = 1.85 * math.sin(x * 0.9)
                y_q = round(y_raw / 0.55) * 0.55
                y_cur = y_raw * (1.0 - prog) + y_q * prog
                q_pts.append(np.array([x, base_y + y_cur, 0.0]))
            grp.add(VMobject(color=EMERALD_NEON, stroke_width=4.0).set_points_as_corners(q_pts))

            for lv in [-1.65, -1.10, -0.55, 0.0, 0.55, 1.10, 1.65]:
                grp.add(DashedLine([-3.3, base_y + lv, 0.0], [3.3, base_y + lv, 0.0], color=SLATE_DIM, stroke_width=1.0, stroke_opacity=0.35))

            grp.add(Text("FP32 liên tục", font=FONT_SANS, font_size=19, color=CYAN_NEON, weight=BOLD).move_to([-2.0, 2.55, 0.0]))
            grp.add(Text("INT8 / INT4 bậc thang", font=FONT_SANS, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to([1.8, 2.55, 0.0]))
            note = make_pill("INT4 cắt bộ nhớ từ 28 GB xuống chỉ còn 3.5 GB (nhỏ hơn 8×)!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m3 = make_redraw(_build_quant)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(18.8), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(27.2), run_time=8.4, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(28.4), run_time=0.6)

        # ── BEAT 4: 3D Isometric Knowledge Distillation (Teacher -> Student) (10.1s) ──
        mark("beat4_3d_distill")
        cap = make_caption_pair(
            "3. Chưng cất Tri thức 3D Isometric (Teacher → Student)",
            "Truyền phân phối xác suất mềm (nhiệt độ T) sang mạng nhỏ gọn",
            GOLD_NEON,
        )
        pill = make_pill("L_KD = α·CE(y, p_S) + (1−α)·T²·KL( p_T^(T) || p_S^(T) )", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_kd():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.60 + 0.25 * math.sin(prog * math.pi)
            elev = 0.44
            scale = 1.05
            cx, cy = 0.0, -0.35

            # Teacher 3D stack (left, tall 5 layers)
            for k in range(5):
                zv = -1.6 + k * 0.78
                corners = [
                    iso_project(-2.8, -0.95, zv, azim, elev, scale, cx, cy),
                    iso_project(-0.8, -0.95, zv, azim, elev, scale, cx, cy),
                    iso_project(-0.8, 0.95, zv, azim, elev, scale, cx, cy),
                    iso_project(-2.8, 0.95, zv, azim, elev, scale, cx, cy),
                ]
                grp.add(Polygon(*corners, fill_color=PURPLE_NEON, fill_opacity=0.28, stroke_color=PURPLE_NEON, stroke_width=2.0))
            grp.add(Text("Thầy (70B)", font=FONT_SANS, font_size=19, color=PURPLE_NEON, weight=BOLD).move_to([-2.0, -2.55, 0.0]))

            # Student 3D stack (right, compact 2 layers)
            for k in range(2):
                zv = -0.9 + k * 0.85
                corners = [
                    iso_project(1.0, -0.65, zv, azim, elev, scale, cx, cy),
                    iso_project(2.5, -0.65, zv, azim, elev, scale, cx, cy),
                    iso_project(2.5, 0.65, zv, azim, elev, scale, cx, cy),
                    iso_project(1.0, 0.65, zv, azim, elev, scale, cx, cy),
                ]
                grp.add(Polygon(*corners, fill_color=CYAN_NEON, fill_opacity=0.32, stroke_color=CYAN_NEON, stroke_width=2.2))
            grp.add(Text("Trò (7B)", font=FONT_SANS, font_size=19, color=CYAN_NEON, weight=BOLD).move_to([1.95, -2.55, 0.0]))

            # Flowing soft-target knowledge stream from Teacher -> Student
            p_src = iso_project(-0.8, 0.0, 0.6, azim, elev, scale, cx, cy)
            p_dst = iso_project(1.0, 0.0, -0.1, azim, elev, scale, cx, cy)
            grp.add(Arrow(p_src, p_dst, buff=0.10, color=GOLD_NEON, stroke_width=3.6))
            s = (prog * 2.2) % 1.0
            dot_p = p_src * (1.0 - s) + p_dst * s
            grp.add(Dot(dot_p, radius=0.15, color=GOLD_NEON))
            grp.add(Text("Soft Targets (T)", font=FONT_MONO, font_size=16, color=GOLD_NEON, weight=BOLD).move_to((p_src + p_dst) / 2 + np.array([0.0, 0.45, 0.0])))

            badge = make_pill("Xác suất mềm truyền cả 'tri thức ẩn' giữa các lớp giống nhau!", GOLD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_kd)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(29.2), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(37.3), run_time=8.1, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(38.5), run_time=0.6)

        # ── BEAT 5: Summary Card (9.6s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Đưa AI khổng lồ xuống ngay Điện thoại & Edge",
            "Bộ ba vũ khí tối ưu chi phí triển khai thực tế",
            CYAN_NEON,
        )
        pill = make_pill("Pruning + Quantization + Distillation = AI nhanh & siêu nhẹ!", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Cắt tỉa (Pruning) xóa trọng số thừa gần bằng 0", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("2. Lượng tử hóa INT8/INT4 giảm 4×–8× bộ nhớ RAM", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("3. Chưng cất truyền phân phối mềm từ Thầy sang Trò", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
            Text("4. Cốt lõi của DistilBERT, GGUF, AWQ & On-Device AI", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(39.3), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(6.0)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "compress_isometric_quant.json").write_text(json.dumps(tl, indent=2) + "\n")
