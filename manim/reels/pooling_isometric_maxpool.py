"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Pooling Layers & Spatial Downsampling.

Visualizes why high-res feature maps explode parameters, 2x2 Max Pooling (4x reduction),
local translation invariance, and a 3D isometric CNN spatial-pyramid + Global Average Pooling.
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

# Exact 2x2 MaxPool stride=2 reduction check: (4x4) -> (2x2) => 4x fewer spatial elements
assert (4 * 4) // (2 * 2) == 4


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


def make_iso_slab(w: float, d: float, z0: float, z1: float, az, elev, sc, cx, cy, col, opacity=0.35):
    hw, hd = w / 2.0, d / 2.0
    def p(x, y, z):
        return iso_project(x, y, z, az, elev, sc, cx, cy)
    top = Polygon(p(-hw, -hd, z1), p(hw, -hd, z1), p(hw, hd, z1), p(-hw, hd, z1),
                  fill_color=col, fill_opacity=opacity + 0.14, stroke_color=col, stroke_width=2.0)
    front = Polygon(p(-hw, -hd, z0), p(hw, -hd, z0), p(hw, -hd, z1), p(-hw, -hd, z1),
                    fill_color=col, fill_opacity=opacity, stroke_color=col, stroke_width=1.5)
    side = Polygon(p(hw, -hd, z0), p(hw, hd, z0), p(hw, hd, z1), p(hw, -hd, z1),
                   fill_color=col, fill_opacity=opacity * 0.75, stroke_color=col, stroke_width=1.5)
    return VGroup(front, side, top)


class PoolingIsometricMaxPool(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 56.3

        rng = np.random.default_rng(27)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("Tầng Gộp (Pooling) & CNN", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD)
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
        # BEAT 1: Feature map explosion -> Pooling compression (0.0 -> 10.7s)
        # =====================================================================
        tl["beat1_why_pool"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Ảnh phân giải cao → Bản đồ đặc trưng phình hàng triệu số!",
            "Tầng Gộp nén gọn không gian nhưng giữ trọn đặc trưng cốt lõi",
            CYAN_NEON,
        )
        pill1 = make_pill("224×224×64 = 3.2M số  →  MaxPool 2×2  →  112×112×64 (Giảm 4×!)", CYAN_NEON)

        b1 = RoundedRectangle(width=3.1, height=2.6, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.4).move_to([-2.15, 0.45, 0.0])
        t1 = VGroup(
            Text("Feature Map lớn", font=FONT_SANS, font_size=22, color=ROSE_NEON, weight=BOLD),
            Text("224 × 224 × 64", font=FONT_MONO, font_size=20, color=WHITE_SOFT),
            Text("3.2 triệu phần tử", font=FONT_SANS, font_size=19, color=ORANGE_NEON),
        ).arrange(DOWN, buff=0.22).move_to(b1.get_center())
        b2 = RoundedRectangle(width=2.8, height=1.8, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.4).move_to([2.25, 0.45, 0.0])
        t2 = VGroup(
            Text("Sau Pooling 2×2", font=FONT_SANS, font_size=22, color=EMERALD_NEON, weight=BOLD),
            Text("112 × 112 × 64", font=FONT_MONO, font_size=20, color=WHITE_SOFT),
            Text("Giảm 75% kích thước!", font=FONT_SANS, font_size=19, color=GOLD_NEON),
        ).arrange(DOWN, buff=0.18).move_to(b2.get_center())
        arr1 = Arrow(b1.get_right(), b2.get_left(), buff=0.14, color=CYAN_NEON, stroke_width=4.0)

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(b1), FadeIn(t1), run_time=1.0)
        t_cur += 1.0
        self.play(GrowArrow(arr1), FadeIn(b2), FadeIn(t2), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(7.8)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(b1), FadeOut(t1), FadeOut(b2), FadeOut(t2), FadeOut(arr1), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: 2x2 Max Pooling on 4x4 grid (10.7 -> 22.6s)
        # =====================================================================
        tl["beat2_maxpool"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Max Pooling 2×2: Chọn kích hoạt mạnh nhất mỗi vùng",
            "Giữ sắc nét cạnh & góc · Cắt ngay 4 lần số phần tử!",
            GOLD_NEON,
        )
        pill2 = make_pill("y_{i,j} = max_{u,v ∈ 2×2} x_{2i+u, 2j+v}   (Không thêm tham số!)", GOLD_NEON)

        mat = [
            [1, 3, 2, 0],
            [4, 8, 5, 1],
            [2, 1, 6, 3],
            [0, 5, 2, 9],
        ]
        quad_cols = [CYAN_NEON, PURPLE_NEON, EMERALD_NEON, GOLD_NEON]
        g_in = VGroup()
        cell = 0.72
        ox, oy = -2.15, 0.55
        for r in range(4):
            for c in range(4):
                q = (r // 2) * 2 + (c // 2)
                is_max = (r, c) in {(1, 1), (1, 2), (3, 1), (3, 3)}
                sq = Square(side_length=cell, fill_color=quad_cols[q] if is_max else NAVY_CARD,
                            fill_opacity=0.45 if is_max else 0.92, stroke_color=quad_cols[q], stroke_width=2.5 if is_max else 1.4)
                sq.move_to([ox + (c - 1.5) * cell, oy + (1.5 - r) * cell, 0.0])
                tx = Text(str(mat[r][c]), font=FONT_MONO, font_size=22, color=WHITE_SOFT if is_max else SLATE_DIM, weight=BOLD if is_max else NORMAL).move_to(sq.get_center())
                g_in.add(VGroup(sq, tx))

        out_vals = [[8, 5], [5, 9]]
        g_out = VGroup()
        ox2, oy2 = 2.35, 0.55
        for r in range(2):
            for c in range(2):
                q = r * 2 + c
                sq = Square(side_length=0.92, fill_color=quad_cols[q], fill_opacity=0.35, stroke_color=quad_cols[q], stroke_width=2.8)
                sq.move_to([ox2 + (c - 0.5) * 0.92, oy2 + (0.5 - r) * 0.92, 0.0])
                tx = Text(str(out_vals[r][c]), font=FONT_MONO, font_size=26, color=WHITE_SOFT, weight=BOLD).move_to(sq.get_center())
                g_out.add(VGroup(sq, tx))

        arr2 = Arrow([-0.55, 0.55, 0.0], [1.25, 0.55, 0.0], color=GOLD_NEON, stroke_width=4.0)
        lbl_m = Text("Max 2×2", font=FONT_SANS, font_size=20, color=GOLD_NEON, weight=BOLD).move_to([0.35, 1.0, 0.0])

        self.play(FadeIn(cap2), FadeIn(pill2), FadeIn(g_in), run_time=1.0)
        t_cur += 1.0
        self.play(GrowArrow(arr2), FadeIn(lbl_m), LaggedStart(*[FadeIn(c, scale=0.8) for c in g_out], lag_ratio=0.25), run_time=2.0)
        t_cur += 2.0
        prog_t.set_value(t_cur / total_dur)
        advance(8.3)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(g_in), FadeOut(g_out), FadeOut(arr2), FadeOut(lbl_m), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: Local Translation Invariance (22.6 -> 33.4s)
        # =====================================================================
        tl["beat3_invariance"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "Bất biến dịch chuyển cục bộ: Lệch 1 pixel vẫn khớp!",
            "Vật thể nhích nhẹ trong cửa sổ → Đầu ra MaxPool không đổi",
            EMERALD_NEON,
        )
        pill3 = make_pill("Max([1, 9, 2, 0]) = 9   ==   Max([0, 1, 9, 2]) = 9 !", EMERALD_NEON)

        def make_strip(y_pos: float, vals: list[int], title: str, col: str):
            grp = VGroup()
            grp.add(Text(title, font=FONT_SANS, font_size=21, color=col, weight=BOLD).move_to([-2.0, y_pos + 0.72, 0.0]))
            for i, v in enumerate(vals):
                is_hi = v == 9
                sq = Square(side_length=0.82, fill_color=EMERALD_NEON if is_hi else NAVY_CARD, fill_opacity=0.45 if is_hi else 0.92,
                            stroke_color=EMERALD_NEON if is_hi else SLATE_DIM, stroke_width=2.6 if is_hi else 1.4).move_to([-2.8 + i * 0.88, y_pos, 0.0])
                tx = Text(str(v), font=FONT_MONO, font_size=24, color=WHITE_SOFT, weight=BOLD if is_hi else NORMAL).move_to(sq.get_center())
                grp.add(sq, tx)
            arr = Arrow([0.35, y_pos, 0.0], [1.65, y_pos, 0.0], color=col, stroke_width=3.2)
            out_sq = Square(side_length=0.92, fill_color=EMERALD_NEON, fill_opacity=0.35, stroke_color=EMERALD_NEON, stroke_width=2.8).move_to([2.4, y_pos, 0.0])
            out_tx = Text("9", font=FONT_MONO, font_size=28, color=GOLD_NEON, weight=BOLD).move_to(out_sq.get_center())
            grp.add(arr, out_sq, out_tx)
            return grp

        s1 = make_strip(1.4, [1, 9, 2, 0], "Ảnh gốc (đỉnh ở ô 2)", CYAN_NEON)
        s2 = make_strip(-1.1, [0, 1, 9, 2], "Dịch phải 1 pixel (đỉnh ở ô 3)", PURPLE_NEON)
        eq_note = make_pill("Cùng ra 9 → Mạng nhận diện vật thể ổn định trước rung lắc!", EMERALD_NEON, y=-3.2, width=7.6, height=0.70, font=FONT_SANS, font_size=20)

        self.play(FadeIn(cap3), FadeIn(pill3), FadeIn(s1), run_time=1.1)
        t_cur += 1.1
        self.play(FadeIn(s2), FadeIn(eq_note), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(7.8)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(s1), FadeOut(s2), FadeOut(eq_note), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Spatial Pyramid + Global Average Pooling (33.4 -> 47.2s)
        # =====================================================================
        tl["beat4_3d_pyramid"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "Kim tự tháp 3D Isometric: Thu Không gian · Tăng Chiều sâu",
            "Đỉnh mạng dùng Global Average Pooling → Ép mỗi kênh về 1 số",
            PURPLE_NEON,
        )
        pill4 = make_pill("H×W giảm dần (224→7)  |  Kênh C tăng dần (64→512)  →  GAP (1×1×512)", PURPLE_NEON)
        top_badge = make_pill("GAP thay thế lớp Fully-Connected khổng lồ → Chống Overfitting!", GOLD_NEON, y=3.65, width=7.6, height=0.68, font=FONT_SANS, font_size=20)

        azim_t = ValueTracker(-0.55)
        stage_t = ValueTracker(0.0)

        def build_3d_pyr():
            az = azim_t.get_value()
            st = stage_t.get_value()
            elev = 0.48
            sc = 0.90
            cx3, cy3 = 0.0, -0.85
            grp = VGroup()

            # 4 stacked slabs: wider/flatter at bottom -> narrower/taller (deeper channels) on top
            specs = [
                (3.4, 3.4, 0.0, 0.35, CYAN_NEON),
                (2.3, 2.3, 0.85, 1.40, BLUE_NEON),
                (1.4, 1.4, 1.90, 2.65, PURPLE_NEON),
                (0.55, 0.55, 3.15, 4.10, GOLD_NEON),
            ]
            n_show = max(1, min(4, int(1 + st * 3.2)))
            for i in range(n_show):
                w, d, z0, z1, col = specs[i]
                grp.add(make_iso_slab(w, d, z0, z1, az, elev, sc, cx3, cy3, col, 0.34))

            lbl_bot = Text("Tầng sớm: Rộng × Nông", font=FONT_SANS, font_size=19, color=CYAN_NEON, weight=BOLD).move_to([-2.0, -2.55, 0.0])
            grp.add(lbl_bot)
            if n_show >= 4:
                lbl_top = Text("GAP: 1×1×C", font=FONT_MONO, font_size=20, color=GOLD_NEON, weight=BOLD).move_to([2.05, 2.15, 0.0])
                grp.add(lbl_top)
            return grp

        pyr3d = make_redraw(build_3d_pyr)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(pyr3d), run_time=1.0)
        t_cur += 1.0
        self.play(stage_t.animate.set_value(1.0), azim_t.animate.set_value(0.20), run_time=6.8, rate_func=smooth)
        t_cur += 6.8
        prog_t.set_value(t_cur / total_dur)
        self.play(azim_t.animate.set_value(0.75), run_time=5.4, rate_func=smooth)
        t_cur += 5.4
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(pyr3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (47.2 -> 56.3s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Tầng Gộp: Cầu nối Vàng của Mạng Thị giác",
            "Mở rộng vùng cảm thụ · Giảm chi phí · Bền vững trước dịch chuyển",
            CYAN_NEON,
        )
        pill5 = make_pill("MaxPool (Giữ cạnh)  |  AvgPool (Làm mịn)  |  GAP (Đỉnh mạng)", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Thu nhỏ kích thước không gian H×W gấp 4 lần mỗi tầng", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
            Text("2. Max Pooling giữ nổi bật cạnh, góc và đặc trưng mạnh", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("3. Tạo bất biến dịch chuyển cục bộ, chống học vẹt", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("4. Global Average Pooling loại bỏ hàng triệu tham số cuối", font=FONT_SANS, font_size=23, color=PURPLE_NEON, weight=BOLD),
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
        (out_dir / "pooling_isometric_maxpool.json").write_text(json.dumps(tl, indent=2) + "\n")
