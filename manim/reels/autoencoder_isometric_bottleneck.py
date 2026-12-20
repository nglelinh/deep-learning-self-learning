"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Autoencoder & Manifold Compression.

Visualizes unsupervised compression/reconstruction, the hourglass Encoder -> Bottleneck z ->
Decoder architecture, Denoising Autoencoder corruption recovery, and a 3D isometric curved
manifold unrolling cleanly onto a 2D latent plane. Ghost-free redraws, Unicode-only Text.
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

# Compression ratio sanity check: 784 -> 32 => 24.5x
assert abs(784.0 / 32.0 - 24.5) < 1e-9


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


class AutoencoderIsometricBottleneck(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 63.5

        rng = np.random.default_rng(25)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("Autoencoder & Cổ Chai Ẩn", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD)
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
        # BEAT 1: Unsupervised compression (0.0 -> 13.9s)
        # =====================================================================
        tl["beat1_compress"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Tự học nén ảnh không cần nhãn: x → z → x̂",
            "Ép 784 điểm ảnh xuống 32 số rồi khôi phục lại ảnh gốc!",
            CYAN_NEON,
        )
        pill1 = make_pill("L(x, x̂) = || x − Decoder(Encoder(x)) ||²   (Tự giám sát)", CYAN_NEON)

        b_in = RoundedRectangle(width=2.1, height=2.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=BLUE_NEON, stroke_width=2.4).move_to([-2.7, 0.35, 0.0])
        t_in = Text("Ảnh x\n(784 chiều)", font=FONT_SANS, font_size=21, color=BLUE_NEON, weight=BOLD).move_to(b_in.get_center())
        b_z = RoundedRectangle(width=1.45, height=1.2, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.6).move_to([0.0, 0.35, 0.0])
        t_z = Text("Mã z\n(32 chiều)", font=FONT_SANS, font_size=20, color=GOLD_NEON, weight=BOLD).move_to(b_z.get_center())
        b_out = RoundedRectangle(width=2.1, height=2.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.4).move_to([2.7, 0.35, 0.0])
        t_out = Text("Ảnh x̂\n(Tái tạo)", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD).move_to(b_out.get_center())
        arr1 = Arrow(b_in.get_right(), b_z.get_left(), buff=0.12, color=CYAN_NEON, stroke_width=3.5)
        arr2 = Arrow(b_z.get_right(), b_out.get_left(), buff=0.12, color=EMERALD_NEON, stroke_width=3.5)
        ratio_pill = make_pill("Tỷ lệ nén 24.5× — Tự học biểu diễn mà không cần gán nhãn!", GOLD_NEON, y=-2.35, width=7.5, height=0.72, font=FONT_SANS, font_size=20)

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(b_in), FadeIn(t_in), run_time=1.0)
        t_cur += 1.0
        self.play(GrowArrow(arr1), FadeIn(b_z), FadeIn(t_z), run_time=1.2)
        t_cur += 1.2
        self.play(GrowArrow(arr2), FadeIn(b_out), FadeIn(t_out), FadeIn(ratio_pill), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(9.8)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(b_in), FadeOut(t_in), FadeOut(b_z), FadeOut(t_z),
                  FadeOut(b_out), FadeOut(t_out), FadeOut(arr1), FadeOut(arr2), FadeOut(ratio_pill), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: Hourglass Encoder-Bottleneck-Decoder (13.9 -> 28.0s)
        # =====================================================================
        tl["beat2_hourglass"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Kiến trúc Đồng hồ cát: Nút thắt cổ chai ép chắt lọc",
            "Cổ chai hẹp ngăn học thuộc lòng → Giữ lại đúng đặc trưng cốt lõi",
            GOLD_NEON,
        )
        pill2 = make_pill("z = f_θ(x)  (Encoder)   |   x̂ = g_φ(z)  (Decoder)", GOLD_NEON)

        widths = [6.4, 4.4, 2.2, 4.4, 6.4]
        labels = [
            ("Đầu vào x (784)", BLUE_NEON),
            ("Encoder (256 → 128)", CYAN_NEON),
            ("Cổ chai z (32)", GOLD_NEON),
            ("Decoder (128 → 256)", PURPLE_NEON),
            ("Tái tạo x̂ (784)", EMERALD_NEON),
        ]
        ys = [2.6, 1.45, 0.3, -0.85, -2.0]
        hg = VGroup()
        for w, (txt, col), yv in zip(widths, labels, ys):
            rect = RoundedRectangle(width=w, height=0.82, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=2.4).move_to([0.0, yv, 0.0])
            lb = Text(txt, font=FONT_SANS, font_size=21, color=col, weight=BOLD).move_to(rect.get_center())
            if lb.width > w - 0.35:
                lb.scale_to_fit_width(w - 0.35)
            hg.add(VGroup(rect, lb))
        arrows_hg = VGroup(*[
            Arrow([0.0, ys[i] - 0.43, 0.0], [0.0, ys[i + 1] + 0.43, 0.0], buff=0.04, color=SLATE_DIM, stroke_width=2.6, max_tip_length_to_length_ratio=0.35)
            for i in range(4)
        ])

        self.play(FadeIn(cap2), FadeIn(pill2), LaggedStart(*[FadeIn(r, shift=DOWN * 0.15) for r in hg], lag_ratio=0.18), FadeIn(arrows_hg), run_time=2.4)
        t_cur += 2.4
        prog_t.set_value(t_cur / total_dur)
        advance(11.1)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(hg), FadeOut(arrows_hg), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: Denoising Autoencoder (28.0 -> 40.2s)
        # =====================================================================
        tl["beat3_denoising"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "Denoising Autoencoder: Rắc nhiễu để buộc hiểu cấu trúc",
            "Đầu vào bị che/nhiễu x̃ → Khôi phục ảnh sạch x gốc!",
            ORANGE_NEON,
        )
        pill3 = make_pill("x̃ = x + ε  (Nhiễu)   →   L = || x − g(f(x̃)) ||²", ORANGE_NEON)

        def make_grid_img(cx: float, cy: float, noisy: bool, border_col: str, caption: str):
            g = VGroup()
            cell = 0.36
            # Clean "T" pattern on 5x5
            clean_mat = [
                [1, 1, 1, 1, 1],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
            ]
            noisy_coords = {(0, 2), (2, 2), (1, 0), (3, 4)}
            for r in range(5):
                for c in range(5):
                    val = clean_mat[r][c]
                    if noisy and (r, c) in noisy_coords:
                        fill = ROSE_NEON
                        op = 0.85
                    elif val == 1:
                        fill = CYAN_NEON if not noisy else ORANGE_NEON
                        op = 0.90
                    else:
                        fill = NAVY_CARD
                        op = 0.90
                    sq = Square(side_length=cell, fill_color=fill, fill_opacity=op, stroke_color=SLATE_DIM, stroke_width=1.0)
                    sq.move_to([cx + (c - 2) * cell, cy + (2 - r) * cell, 0.0])
                    g.add(sq)
            frame = RoundedRectangle(width=5 * cell + 0.25, height=5 * cell + 0.25, corner_radius=0.14, stroke_color=border_col, stroke_width=2.4, fill_opacity=0.0).move_to([cx, cy, 0.0])
            lb = Text(caption, font=FONT_SANS, font_size=21, color=border_col, weight=BOLD).move_to([cx, cy - 1.45, 0.0])
            return VGroup(g, frame, lb)

        g_noisy = make_grid_img(-2.15, 0.55, True, ORANGE_NEON, "Ảnh nhiễu x̃")
        g_clean = make_grid_img(2.15, 0.55, False, EMERALD_NEON, "Ảnh sạch x̂")
        arr_dn = Arrow([-0.95, 0.55, 0.0], [0.95, 0.55, 0.0], color=GOLD_NEON, stroke_width=4.0)
        dn_lbl = Text("Autoencoder", font=FONT_MONO, font_size=18, color=GOLD_NEON).move_to([0.0, 0.98, 0.0])
        note3 = make_pill("Không thể sao chép mù quáng → Học hình học thực của dữ liệu!", EMERALD_NEON, y=-2.45, width=7.6, height=0.72, font=FONT_SANS, font_size=20)

        self.play(FadeIn(cap3), FadeIn(pill3), FadeIn(g_noisy), run_time=1.0)
        t_cur += 1.0
        self.play(GrowArrow(arr_dn), FadeIn(dn_lbl), FadeIn(g_clean), FadeIn(note3), run_time=1.5)
        t_cur += 1.5
        prog_t.set_value(t_cur / total_dur)
        advance(9.1)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(g_noisy), FadeOut(g_clean), FadeOut(arr_dn), FadeOut(dn_lbl), FadeOut(note3), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Manifold Unrolling to 2D Latent Plane (40.2 -> 52.7s)
        # =====================================================================
        tl["beat4_3d_manifold"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "Trải phẳng Đa tạp 3D Isometric xuống Mặt phẳng Ẩn 2D",
            "Dữ liệu cong nhiều chiều → Tọa độ ẩn z gọn gàng, dễ phân cụm",
            PURPLE_NEON,
        )
        pill4 = make_pill("Autoencoder phi tuyến = Tổng quát hóa PCA trên đa tạp cong!", PURPLE_NEON)
        top_badge = make_pill("Trải dải cuộn 3D thành mặt phẳng latent 2D sạch đẹp!", CYAN_NEON, y=3.65, width=7.5, height=0.68, font=FONT_SANS, font_size=21)

        azim_t = ValueTracker(-0.5)
        unroll_t = ValueTracker(0.0)

        def build_3d_manifold():
            az = azim_t.get_value()
            u = unroll_t.get_value()  # 0 = curved Swiss-roll ribbon, 1 = flat 2D plane
            elev = 0.50
            sc = 0.95
            cx3, cy3 = 0.0, -0.45
            grp = VGroup()

            ts = np.linspace(0.0, 1.0, 16)
            ws = np.linspace(-1.2, 1.2, 5)

            def pt_3d(t_val: float, w_val: float):
                # Curved arch/scroll in 3D
                ang = (t_val - 0.5) * 2.8 * math.pi * 0.55
                r = 1.15 + 0.45 * t_val
                x_c = r * math.sin(ang)
                z_c = r * math.cos(ang) - 0.25
                y_c = w_val
                # Flat 2D latent plane at z = -0.7
                x_f = (t_val - 0.5) * 4.0
                y_f = w_val
                z_f = -0.65
                return (
                    (1.0 - u) * x_c + u * x_f,
                    (1.0 - u) * y_c + u * y_f,
                    (1.0 - u) * z_c + u * z_f,
                )

            for wv in ws:
                pts = [iso_project(*pt_3d(tv, wv), az, elev, sc, cx3, cy3) for tv in ts]
                col = interpolate_color(ManimColor(PURPLE_NEON), ManimColor(CYAN_NEON), u)
                grp.add(VMobject(color=col, stroke_width=2.3, stroke_opacity=0.88).set_points_as_corners(pts))
            for idx, tv in enumerate(ts):
                if idx % 2 == 0:
                    pts = [iso_project(*pt_3d(tv, wv), az, elev, sc, cx3, cy3) for wv in ws]
                    col = interpolate_color(ManimColor(BLUE_NEON), ManimColor(EMERALD_NEON), tv)
                    grp.add(VMobject(color=col, stroke_width=1.8, stroke_opacity=0.75).set_points_as_corners(pts))

            # Sample latent cluster dots riding on the manifold
            for tv, wv, col in [(0.2, -0.5, ROSE_NEON), (0.5, 0.1, GOLD_NEON), (0.8, 0.55, EMERALD_NEON)]:
                p = iso_project(*pt_3d(tv, wv), az, elev, sc, cx3, cy3)
                grp.add(Dot(p, radius=0.12, color=col))

            tag = "Mặt phẳng ẩn z (2D)" if u > 0.65 else "Đa tạp dữ liệu cong (3D)"
            grp.add(Text(tag, font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.25, 0.0]))
            return grp

        man3d = make_redraw(build_3d_manifold)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(man3d), run_time=1.0)
        t_cur += 1.0
        self.play(unroll_t.animate.set_value(1.0), azim_t.animate.set_value(0.25), run_time=6.2, rate_func=smooth)
        t_cur += 6.2
        prog_t.set_value(t_cur / total_dur)
        self.play(azim_t.animate.set_value(0.75), run_time=4.7, rate_func=smooth)
        t_cur += 4.7
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(man3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (52.7 -> 63.5s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Từ Nén Dữ liệu đến Nền móng Mô hình Sinh",
            "Khử nhiễu · Phát hiện bất thường · Bước đệm lên VAE",
            CYAN_NEON,
        )
        pill5 = make_pill("Autoencoder (Nén điểm)  →  VAE (Sinh phân phối xác suất)", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Tự học biểu diễn nén không cần nhãn thủ công", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
            Text("2. Cổ chai hẹp z buộc mạng lọc đặc trưng tinh túy", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("3. Denoising Autoencoder chống sao chép, học hình học", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("4. Ứng dụng mạnh cho phát hiện bất thường & VAE", font=FONT_SANS, font_size=23, color=PURPLE_NEON, weight=BOLD),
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
        (out_dir / "autoencoder_isometric_bottleneck.json").write_text(json.dumps(tl, indent=2) + "\n")
