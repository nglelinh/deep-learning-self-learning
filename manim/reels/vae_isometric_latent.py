"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Variational Autoencoders (VAE).

Contrasts discontinuous Autoencoder point-codes with VAE Gaussian latent clouds
q(z|x) = N(mu, sigma^2), animates the Reparameterization Trick z = mu + sigma * eps
enabling backpropagation through sampling, and visualizes a 3D isometric continuous
latent manifold shaped by ELBO (Reconstruction + KL divergence).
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

# Exact KL divergence check for N(mu=1.0, sigma=0.5) vs N(0, 1)
MU_EX, SIG_EX = 1.0, 0.5
KL_EX = -0.5 * (1.0 + math.log(SIG_EX ** 2) - MU_EX ** 2 - SIG_EX ** 2)
assert abs(KL_EX - (0.5 * (1.0 + 0.25 - 1.0 - math.log(0.25)))) < 1e-9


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


class VAEIsometricLatent(Scene):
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

        rng = np.random.default_rng(101)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=CYAN_NEON, fill_opacity=rng.uniform(0.10, 0.24)))
        self.add(bg_dots)

        header = Text("Variational Autoencoder (VAE)", font=FONT_TITLE, font_size=31, color=CYAN_NEON, weight=BOLD)
        if header.width > 8.3:
            header.scale_to_fit_width(8.3)
        header.move_to([0.0, 6.95, 0.0])
        h_line = Line([-3.9, 6.42, 0.0], [3.9, 6.42, 0.0], stroke_color=PURPLE_NEON, stroke_width=1.5, stroke_opacity=0.6)

        prog_track = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], stroke_color=SLATE_DIM, stroke_width=4.0, stroke_opacity=0.35)
        prog_val = ValueTracker(0.0)
        prog_fill = make_redraw(lambda: Line(
            [-3.8, -6.95, 0.0],
            [-3.8 + 7.6 * max(0.005, min(1.0, prog_val.get_value())), -6.95, 0.0],
            stroke_color=CYAN_NEON,
            stroke_width=5.0,
        ))
        self.add(header, h_line, prog_track, prog_fill)

        # BEAT 1: Standard Autoencoder Gaps (11.6s)
        mark("beat1_ae_gaps")
        cap = make_caption_pair("Autoencoder thường: không gian ẩn đầy lỗ hổng!", "Chọn điểm ở khoảng trống → sinh ra ảnh nhiễu vô nghĩa", RED_NEON)
        form = make_formula_pill("AE thường: x → 1 điểm rời rạc z (không thể lấy mẫu mới)", ROSE_NEON)

        p1 = ValueTracker(0.0)

        def _build_ae_gaps():
            s = p1.get_value()
            grp = VGroup()
            box = RoundedRectangle(width=6.8, height=5.0, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.7, stroke_color=SLATE_DIM, stroke_width=1.8).move_to([0.0, 0.25, 0.0])
            grp.add(box)
            clusters = [
                (-2.1, 1.5, CYAN_NEON, "Ảnh Mèo"),
                (2.0, 1.3, GOLD_NEON, "Ảnh Chó"),
                (-1.8, -1.2, EMERALD_NEON, "Ảnh Chim"),
                (2.1, -1.3, PURPLE_NEON, "Ảnh Cá"),
            ]
            for cx0, cy0, col, lbl in clusters:
                grp.add(Dot([cx0, cy0, 0.0], radius=0.14, color=col))
                grp.add(Text(lbl, font=FONT_SANS, font_size=18, color=col, weight=BOLD).next_to([cx0, cy0, 0.0], DOWN, buff=0.14))

            # Red question-mark probe wandering into empty void at (0, 0.2)
            px = -2.1 * (1.0 - min(1.0, s * 1.4)) + 0.0 * min(1.0, s * 1.4)
            py = 1.5 * (1.0 - min(1.0, s * 1.4)) + 0.2 * min(1.0, s * 1.4)
            grp.add(Dot([px, py, 0.0], radius=0.15, color=RED_NEON))
            if s > 0.55:
                grp.add(Circle(radius=0.85, stroke_color=RED_NEON, stroke_width=2.0, stroke_opacity=0.65).move_to([0.0, 0.2, 0.0]))
                grp.add(Text("Khoảng trống → Nhiễu!", font=FONT_SANS, font_size=21, color=ROSE_NEON, weight=BOLD).move_to([0.0, -3.05, 0.0]))
            return grp

        m1 = make_redraw(_build_ae_gaps)
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(m1), run_time=1.3)
        play_t(p1.animate.set_value(1.0), prog_val.animate.set_value(0.20), run_time=8.9, rate_func=smooth)
        wait_t(1.4)

        # BEAT 2: VAE Gaussian Clouds q(z|x) = N(mu, sigma^2) (9.8s)
        mark("beat2_gaussian")
        cap2 = make_caption_pair("VAE: mã hóa mỗi ảnh thành đám mây Gauss", "Thay vì 1 điểm, Encoder dự đoán trung bình μ và độ lệch σ", CYAN_NEON)
        form2 = make_formula_pill("q_φ(z | x)  =  N( μ(x),  σ²(x) )", CYAN_NEON)

        p2 = ValueTracker(0.0)

        def _build_clouds():
            s = p2.get_value()
            grp = VGroup()
            box = RoundedRectangle(width=6.8, height=5.0, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.7, stroke_color=CYAN_NEON, stroke_width=1.8).move_to([0.0, 0.25, 0.0])
            grp.add(box)
            clusters = [
                (-1.25, 0.95, CYAN_NEON, "μ₁, σ₁"),
                (1.25, 0.85, GOLD_NEON, "μ₂, σ₂"),
                (-1.05, -0.75, EMERALD_NEON, "μ₃, σ₃"),
                (1.15, -0.80, PURPLE_NEON, "μ₄, σ₄"),
            ]
            for cx0, cy0, col, lbl in clusters:
                for ring_r, op in ((1.45, 0.14), (1.00, 0.24), (0.55, 0.42)):
                    grp.add(Circle(radius=ring_r * (0.25 + 0.75 * s), fill_color=col, fill_opacity=op, stroke_color=col, stroke_width=1.4, stroke_opacity=0.6).move_to([cx0, cy0, 0.0]))
                grp.add(Dot([cx0, cy0, 0.0], radius=0.09, color=WHITE_SOFT))
                grp.add(Text(lbl, font=FONT_MONO, font_size=17, color=WHITE_SOFT, weight=BOLD).next_to([cx0, cy0, 0.0], UP, buff=0.14))
            grp.add(Text("Các đám mây phủ kín & giao thoa mượt mà!", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD).move_to([0.0, -3.05, 0.0]))
            return grp

        m2 = make_redraw(_build_clouds)
        play_t(FadeOut(m1), ReplacementTransform(cap, cap2), ReplacementTransform(form, form2), FadeIn(m2), run_time=1.0)
        cap, form = cap2, form2
        play_t(p2.animate.set_value(1.0), prog_val.animate.set_value(0.39), run_time=7.5, rate_func=smooth)
        wait_t(1.3)

        # BEAT 3: Reparameterization Trick z = mu + sigma * eps (13.2s)
        mark("beat3_reparam")
        cap3 = make_caption_pair("Mẹo Tái tham số hóa (Reparameterization)", "Tách nhiễu ε ~ N(0, I) ra ngoài để Gradient chảy ngược!", EMERALD_NEON)
        form3 = make_formula_pill("z  =  μ  +  σ ⊙ ε     (ε ~ N(0, I))", EMERALD_NEON)

        p3 = ValueTracker(0.0)

        def _build_reparam():
            s = p3.get_value()
            grp = VGroup()
            enc = RoundedRectangle(width=2.1, height=2.2, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=BLUE_NEON, stroke_width=2.4).move_to([-2.9, 0.3, 0.0])
            enc_t = Text("Encoder", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD).move_to(enc.get_center())
            dec = RoundedRectangle(width=2.1, height=2.2, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.4).move_to([2.9, 0.3, 0.0])
            dec_t = Text("Decoder", font=FONT_SANS, font_size=22, color=PURPLE_NEON, weight=BOLD).move_to(dec.get_center())

            mu_b = Circle(radius=0.40, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([-0.85, 1.15, 0.0])
            mu_t = Text("μ", font=FONT_MONO, font_size=26, color=CYAN_NEON, weight=BOLD).move_to(mu_b.get_center())
            sg_b = Circle(radius=0.40, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ORANGE_NEON, stroke_width=2.4).move_to([-0.85, -0.55, 0.0])
            sg_t = Text("σ", font=FONT_MONO, font_size=26, color=ORANGE_NEON, weight=BOLD).move_to(sg_b.get_center())

            z_b = RoundedRectangle(width=1.45, height=0.85, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.96, stroke_color=GOLD_NEON, stroke_width=2.6).move_to([0.90, 0.30, 0.0])
            z_t = Text("z = μ+σε", font=FONT_MONO, font_size=18, color=GOLD_NEON, weight=BOLD).move_to(z_b.get_center())

            eps_b = RoundedRectangle(width=2.2, height=0.72, corner_radius=0.36, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.2).move_to([0.90, -2.15, 0.0])
            eps_t = Text("ε ~ N(0, I)", font=FONT_MONO, font_size=19, color=PURPLE_NEON, weight=BOLD).move_to(eps_b.get_center())

            grp.add(enc, enc_t, dec, dec_t, mu_b, mu_t, sg_b, sg_t, z_b, z_t, eps_b, eps_t)
            grp.add(Arrow([-1.82, 0.85, 0.0], [-1.28, 1.10, 0.0], buff=0.04, color=CYAN_NEON, stroke_width=2.6))
            grp.add(Arrow([-1.82, -0.25, 0.0], [-1.28, -0.50, 0.0], buff=0.04, color=ORANGE_NEON, stroke_width=2.6))
            grp.add(Arrow([-0.42, 1.05, 0.0], [0.15, 0.50, 0.0], buff=0.04, color=CYAN_NEON, stroke_width=2.6))
            grp.add(Arrow([-0.42, -0.45, 0.0], [0.15, 0.10, 0.0], buff=0.04, color=ORANGE_NEON, stroke_width=2.6))
            grp.add(Arrow([1.65, 0.30, 0.0], [1.82, 0.30, 0.0], buff=0.02, color=GOLD_NEON, stroke_width=2.8))
            grp.add(DashedLine([0.90, -1.75, 0.0], [0.90, -0.18, 0.0], color=PURPLE_NEON, stroke_width=2.4))

            # Animated backward gradient pulse flowing smoothly Decoder -> z -> mu & sigma -> Encoder
            back_pts = [[2.8, 1.55, 0.0], [0.90, 1.95, 0.0], [-0.85, 1.95, 0.0], [-2.8, 1.55, 0.0]]
            bc = VMobject(stroke_color=EMERALD_NEON, stroke_width=4.0)
            bc.set_points_smoothly(back_pts)
            grp.add(bc)
            p_dot = bc.point_from_proportion(s % 1.0)
            grp.add(Dot(p_dot, radius=0.14, color=GOLD_NEON))
            grp.add(Text("← Gradient chảy mượt về Encoder!", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD).move_to([0.0, 2.55, 0.0]))
            grp.add(Text("Nhiễu ε nằm nhánh ngoài → không chặn đạo hàm!", font=FONT_SANS, font_size=20, color=PURPLE_NEON, weight=BOLD).move_to([0.0, -3.25, 0.0]))
            return grp

        m3 = make_redraw(_build_reparam)
        play_t(FadeOut(m2), ReplacementTransform(cap, cap3), ReplacementTransform(form, form3), FadeIn(m3), run_time=1.0)
        cap, form = cap3, form3
        play_t(p3.animate.set_value(2.0), prog_val.animate.set_value(0.62), run_time=10.8, rate_func=linear)
        wait_t(1.4)

        # BEAT 4: 3D Isometric ELBO Gaussian Manifold (11.4s)
        mark("beat4_3d_elbo")
        cap4 = make_caption_pair("Hàm ELBO: cân bằng Tái tạo + Phân kỳ KL", "Không gian ẩn 3D liên tục quanh phân phối chuẩn N(0, I)", GOLD_NEON)
        form4 = make_formula_pill("L_ELBO = L_tái_tạo(x, x̂)  +  D_KL( q(z|x) ‖ N(0,I) )", GOLD_NEON)

        p4 = ValueTracker(0.0)

        def _build_3d_manifold():
            s = p4.get_value()
            grp = VGroup()
            az = -0.65 + 0.40 * s
            el = 0.56
            sc = 1.48
            cx, cy = 0.0, -0.55

            grid = np.linspace(-1.85, 1.85, 11)
            for gv in grid:
                pts_x = [iso_project(x0, gv, 1.85 * math.exp(-0.45 * (x0 * x0 + gv * gv)), az, el, sc, cx, cy) for x0 in np.linspace(-1.85, 1.85, 17)]
                pts_y = [iso_project(gv, y0, 1.85 * math.exp(-0.45 * (gv * gv + y0 * y0)), az, el, sc, cx, cy) for y0 in np.linspace(-1.85, 1.85, 17)]
                for pts in (pts_x, pts_y):
                    c = VMobject(stroke_color=CYAN_NEON, stroke_width=1.5, stroke_opacity=0.48)
                    c.set_points_as_corners(pts)
                    grp.add(c)

            # Smooth latent interpolation curve from z_A to z_B on the Gaussian bell
            t_vals = np.linspace(0.0, s, 25)
            ip_pts = []
            for tv in t_vals:
                x0 = -1.25 * (1.0 - tv) + 1.25 * tv
                y0 = -0.75 * (1.0 - tv) + 0.85 * tv
                z0 = 1.85 * math.exp(-0.45 * (x0 * x0 + y0 * y0)) + 0.06
                ip_pts.append(iso_project(x0, y0, z0, az, el, sc, cx, cy))
            if len(ip_pts) >= 2:
                ic = VMobject(stroke_color=GOLD_NEON, stroke_width=4.4)
                ic.set_points_as_corners(ip_pts)
                grp.add(ic)
            grp.add(Dot(ip_pts[0], radius=0.12, color=EMERALD_NEON))
            grp.add(Dot(ip_pts[-1], radius=0.14, color=GOLD_NEON))

            bd = RoundedRectangle(width=7.8, height=0.76, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=GOLD_NEON, stroke_width=1.8).move_to([0.0, 3.65, 0.0])
            bt = Text("Nội suy mượt mà z_A → z_B trên phân phối N(0, I)", font=FONT_SANS, font_size=19, color=GOLD_NEON, weight=BOLD)
            if bt.width > 7.2: bt.scale_to_fit_width(7.2)
            bt.move_to(bd.get_center())
            grp.add(bd, bt)
            return grp

        m4 = make_redraw(_build_3d_manifold)
        play_t(FadeOut(m3), ReplacementTransform(cap, cap4), ReplacementTransform(form, form4), FadeIn(m4), run_time=1.0)
        cap, form = cap4, form4
        play_t(p4.animate.set_value(1.0), prog_val.animate.set_value(0.84), run_time=9.1, rate_func=smooth)
        wait_t(1.3)

        # BEAT 5: Summary (8.6s)
        mark("beat5_summary")
        cap5 = make_caption_pair("Nền tảng toán học của AI tạo sinh hiện đại", "Từ VAE cổ điển tới Latent Diffusion & Stable Diffusion", CYAN_NEON)
        form5 = make_formula_pill("z = μ + σ⊙ε   |   ELBO = Tái tạo + D_KL", GOLD_NEON)

        card = RoundedRectangle(width=7.8, height=4.3, corner_radius=0.24, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        bullets = VGroup(
            Text("1. Mã hóa dữ liệu thành đám mây Gauss N(μ, σ²)", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD),
            Text("2. Tái tham số hóa z = μ + σ⊙ε giữ gradient mượt", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD),
            Text("3. Phân kỳ KL lấp kín khoảng trống không gian ẩn", font=FONT_SANS, font_size=24, color=PURPLE_NEON, weight=BOLD),
            Text("4. Nền móng nén ẩn của Stable Diffusion & Video AI", font=FONT_SANS, font_size=24, color=GOLD_NEON, weight=BOLD),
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
            run_time=2.5,
        )
        wait_t(6.1)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/vae_isometric_latent.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
