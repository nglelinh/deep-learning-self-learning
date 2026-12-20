"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining GAN & Minimax Game.

Visualizes the Generator (G) vs. Discriminator (D) adversarial loop, the Minimax
value function V(D, G), progressive distribution alignment p_g -> p_data, and
a 3D isometric saddle surface illustrating Nash equilibrium at D*(x) = 0.5.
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

# Exact optimal discriminator check when p_g(x) == p_data(x)
D_STAR_EQ = 0.5
V_STAR_EQ = math.log(0.5) + math.log(0.5)
assert abs(V_STAR_EQ - (-math.log(4.0))) < 1e-9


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


class GANIsometricMinimax(Scene):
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

        rng = np.random.default_rng(121)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("GAN & Trò chơi Minimax", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 50.8
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Generator vs Discriminator Loop (11.4s) ──
        mark("beat1_two_players")
        cap = make_caption_pair(
            "Cuộc đấu trí giữa Bộ sinh G và Giám khảo D",
            "G vẽ ảnh giả từ nhiễu z · D phân biệt ảnh Thật vs Giả",
            CYAN_NEON,
        )
        pill = make_pill("z ~ N(0, I)  →  G(z) (Giả)  vs  x (Thật)  →  D(·) ∈ [0, 1]", CYAN_NEON)
        p1 = ValueTracker(0.0)

        def _build_loop():
            grp = VGroup()
            prog = p1.get_value()

            # Noise z
            z_box = RoundedRectangle(width=1.7, height=1.0, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=PURPLE_NEON, stroke_width=2.2).move_to([-2.9, 1.85, 0.0])
            z_txt = Text("Nhiễu z", font=FONT_SANS, font_size=19, color=PURPLE_NEON, weight=BOLD).move_to(z_box.get_center())

            # Generator G
            g_box = RoundedRectangle(width=2.3, height=1.3, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.8).move_to([0.0, 1.85, 0.0])
            g_txt = Text("Bộ sinh G", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD).move_to(g_box.get_center())

            # Real data x
            x_box = RoundedRectangle(width=2.1, height=1.0, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=EMERALD_NEON, stroke_width=2.2).move_to([-2.7, -1.35, 0.0])
            x_txt = Text("Ảnh thật x", font=FONT_SANS, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to(x_box.get_center())

            # Discriminator D
            d_box = RoundedRectangle(width=2.6, height=1.5, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.8).move_to([1.95, -0.35, 0.0])
            d_txt = Text("Giám khảo D", font=FONT_SANS, font_size=22, color=ROSE_NEON, weight=BOLD).move_to(d_box.get_center())

            a1 = Arrow(z_box.get_right(), g_box.get_left(), buff=0.08, color=PURPLE_NEON, stroke_width=2.4)
            a2 = Arrow(g_box.get_right(), d_box.get_top() + LEFT * 0.3, buff=0.08, color=CYAN_NEON, stroke_width=2.4)
            a3 = Arrow(x_box.get_right(), d_box.get_left(), buff=0.08, color=EMERALD_NEON, stroke_width=2.4)

            grp.add(z_box, z_txt, g_box, g_txt, x_box, x_txt, d_box, d_txt, a1, a2, a3)

            # Animated glowing signal token moving through G -> D
            t_mod = (prog * 1.8) % 1.0
            if t_mod < 0.5:
                s = t_mod * 2.0
                pos = z_box.get_right() * (1 - s) + g_box.get_left() * s
                grp.add(Dot(pos, radius=0.12, color=GOLD_NEON))
            else:
                s = (t_mod - 0.5) * 2.0
                pos = g_box.get_right() * (1 - s) + (d_box.get_top() + LEFT * 0.3) * s
                grp.add(Dot(pos, radius=0.12, color=CYAN_NEON))

            verdict = make_pill("D(x) → 1 (Thật)   |   D(G(z)) → 0 (Giả)", GOLD_NEON, y=-3.25, width=7.4, height=0.72, font=FONT_MONO, font_size=20)
            grp.add(verdict)
            return grp

        m1 = make_redraw(_build_loop)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(10.2), run_time=9.4, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(11.4), run_time=0.6)

        # ── BEAT 2: Minimax Tug-of-War (11.5s) ──
        mark("beat2_minimax")
        cap = make_caption_pair(
            "Trò chơi Minimax: kéo co hai chiều đối nghịch",
            "D cực đại hóa V(D, G) · G cực tiểu hóa V(D, G)",
            ORANGE_NEON,
        )
        pill = make_pill("min_G max_D  E[log D(x)] + E[log(1 − D(G(z)))]", ORANGE_NEON)
        p2 = ValueTracker(0.0)

        def _build_tug():
            grp = VGroup()
            prog = p2.get_value()
            # Balance bar / tug-of-war
            osc = 0.95 * math.sin(prog * 3.0 * math.pi) * (1.0 - 0.65 * prog)
            bar_y = 0.85
            track = Line([-3.4, bar_y, 0.0], [3.4, bar_y, 0.0], color=SLATE_DIM, stroke_width=6.0, stroke_opacity=0.45)
            mid_tick = Line([0.0, bar_y - 0.35, 0.0], [0.0, bar_y + 0.35, 0.0], color=GOLD_NEON, stroke_width=2.5)
            knot_x = osc * 2.2
            knot_glow = Dot([knot_x, bar_y, 0.0], radius=0.36, color=GOLD_NEON, fill_opacity=0.28)
            knot = Dot([knot_x, bar_y, 0.0], radius=0.18, color=GOLD_NEON)
            grp.add(track, mid_tick, knot_glow, knot)

            # Left: G pulls MIN, Right: D pulls MAX
            g_card = RoundedRectangle(width=3.3, height=2.1, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([-2.0, -1.65, 0.0])
            g_t1 = Text("← G kéo MIN", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD).move_to([-2.0, -1.15, 0.0])
            g_t2 = Text("Đánh lừa D(G(z)) → 1", font=FONT_MONO, font_size=16, color=WHITE_SOFT).move_to([-2.0, -1.95, 0.0])

            d_card = RoundedRectangle(width=3.3, height=2.1, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=ROSE_NEON, stroke_width=2.4).move_to([2.0, -1.65, 0.0])
            d_t1 = Text("D kéo MAX →", font=FONT_SANS, font_size=22, color=ROSE_NEON, weight=BOLD).move_to([2.0, -1.15, 0.0])
            d_t2 = Text("Bắt bài D(G(z)) → 0", font=FONT_MONO, font_size=16, color=WHITE_SOFT).move_to([2.0, -1.95, 0.0])

            grp.add(g_card, g_t1, g_t2, d_card, d_t1, d_t2)

            eq_tag = make_pill("Mục tiêu hội tụ: Điểm cân bằng Nash (D* = 0.5)", GOLD_NEON, y=2.65, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(eq_tag)
            return grp

        m2 = make_redraw(_build_tug)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(12.2), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(21.7), run_time=9.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(22.9), run_time=0.6)

        # ── BEAT 3: Distribution Alignment p_g -> p_data (8.5s) ──
        mark("beat3_dist_match")
        cap = make_caption_pair(
            "Phân phối giả p_g dịch chuyển khớp p_data",
            "Khi p_g = p_data, giám khảo D không thể phân biệt thật giả",
            EMERALD_NEON,
        )
        pill = make_pill("D*(x) = p_data(x) / (p_data(x) + p_g(x))  →  0.50", EMERALD_NEON)
        p3 = ValueTracker(0.0)

        def _build_dist():
            grp = VGroup()
            prog = p3.get_value()
            xs = np.linspace(-3.4, 3.4, 90)
            base_y = -2.20

            # Real distribution p_data: bimodal emerald
            def p_real(x):
                return 0.55 * math.exp(-((x + 0.9) ** 2) / 0.7) + 0.85 * math.exp(-((x - 1.1) ** 2) / 0.8)

            # Fake distribution p_g morphs from shifted unimodal -> exact match
            def p_fake(x):
                raw = 1.05 * math.exp(-((x + 1.8) ** 2) / 0.9)
                return (1.0 - prog) * raw + prog * p_real(x)

            r_pts = [np.array([x, base_y + 2.8 * p_real(x), 0.0]) for x in xs]
            f_pts = [np.array([x, base_y + 2.8 * p_fake(x), 0.0]) for x in xs]
            d_pts = []
            for x in xs:
                pr = p_real(x) + 1e-4
                pf = p_fake(x) + 1e-4
                ds = pr / (pr + pf)
                d_pts.append(np.array([x, base_y + 2.8 * ds, 0.0]))

            r_curve = VMobject(color=EMERALD_NEON, stroke_width=4.0).set_points_as_corners(r_pts)
            f_curve = VMobject(color=CYAN_NEON, stroke_width=4.0).set_points_as_corners(f_pts)
            d_curve = DashedVMobject(VMobject(color=GOLD_NEON, stroke_width=2.8).set_points_as_corners(d_pts), num_dashes=24)

            axis = Line([-3.55, base_y, 0.0], [3.55, base_y, 0.0], color=SLATE_DIM, stroke_width=2.0)
            grp.add(axis, r_curve, f_curve, d_curve)

            # Legend row
            l1 = Text("p_data (Thật)", font=FONT_SANS, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to([-2.4, 2.55, 0.0])
            l2 = Text("p_g (Giả)", font=FONT_SANS, font_size=19, color=CYAN_NEON, weight=BOLD).move_to([0.1, 2.55, 0.0])
            l3 = Text("D*(x)", font=FONT_MONO, font_size=19, color=GOLD_NEON, weight=BOLD).move_to([2.4, 2.55, 0.0])
            grp.add(l1, l2, l3)

            jsd = max(0.0, 0.69 * (1.0 - prog) ** 1.5)
            stat = make_pill(f"Phân kỳ JSD(p_data || p_g) ≈ {jsd:.2f}", GOLD_NEON, y=-3.25, width=7.2, height=0.72, font=FONT_MONO, font_size=20)
            grp.add(stat)
            return grp

        m3 = make_redraw(_build_dist)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(23.7), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(30.2), run_time=6.5, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(31.4), run_time=0.6)

        # ── BEAT 4: 3D Isometric Saddle Point (Nash Equilibrium) (11.0s) ──
        mark("beat4_3d_saddle")
        cap = make_caption_pair(
            "Mặt cong Yên ngựa 3D Isometric & Điểm Nash",
            "G đi xuống theo trục u · D leo lên theo trục v",
            GOLD_NEON,
        )
        pill = make_pill("V(u, v) = u² − v²   →   Điểm yên ngựa (0, 0) = Cân bằng Nash", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_saddle():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.62 + 0.35 * math.sin(prog * math.pi)
            elev = 0.45
            scale = 1.28
            cx, cy = 0.0, -0.35

            grid = np.linspace(-1.7, 1.7, 11)
            for u in grid:
                pts = [iso_project(u, v, 0.32 * (u * u - v * v), azim, elev, scale, cx, cy) for v in grid]
                grp.add(VMobject(color=BLUE_NEON, stroke_width=1.3, stroke_opacity=0.45).set_points_as_corners(pts))
            for v in grid:
                pts = [iso_project(u, v, 0.32 * (u * u - v * v), azim, elev, scale, cx, cy) for u in grid]
                grp.add(VMobject(color=CYAN_NEON, stroke_width=1.3, stroke_opacity=0.45).set_points_as_corners(pts))

            # Spiral trajectory converging toward saddle (0, 0)
            ts = np.linspace(0.0, max(0.05, prog * 3.8 * math.pi), 90)
            traj_pts = []
            for th in ts:
                r = 1.45 * math.exp(-0.18 * th)
                u = r * math.cos(th)
                v = r * math.sin(th)
                traj_pts.append(iso_project(u, v, 0.32 * (u * u - v * v) + 0.06, azim, elev, scale, cx, cy))
            if len(traj_pts) >= 2:
                grp.add(VMobject(color=ROSE_NEON, stroke_width=3.6).set_points_as_corners(traj_pts))
                grp.add(Dot(traj_pts[-1], radius=0.14, color=ROSE_NEON))

            # Saddle point marker
            s_pt = iso_project(0.0, 0.0, 0.06, azim, elev, scale, cx, cy)
            grp.add(Dot(s_pt, radius=0.22, color=GOLD_NEON, fill_opacity=0.32))
            grp.add(Dot(s_pt, radius=0.12, color=GOLD_NEON))
            grp.add(Text("Nash (D*=0.5)", font=FONT_MONO, font_size=17, color=GOLD_NEON, weight=BOLD).move_to(s_pt + np.array([0.0, 0.45, 0.0])))

            badge = make_pill("Xoắn ốc quanh yên ngựa → lý do GAN khó huấn luyện!", GOLD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_saddle)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(32.2), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(41.2), run_time=9.0, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(42.4), run_time=0.6)

        # ── BEAT 5: Summary Card (8.4s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Kỷ nguyên tổng hợp hình ảnh siêu thực",
            "Từ GAN nguyên bản đến DCGAN, WGAN và StyleGAN",
            CYAN_NEON,
        )
        pill = make_pill("Cân bằng Nash: p_g = p_data  |  V* = −log(4)", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. G tạo mẫu giả từ nhiễu, D chấm điểm thật/giả", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. Huấn luyện đối nghịch theo trò chơi Minimax", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("3. Tối ưu tương đương cực tiểu phân kỳ JSD", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("4. Cân bằng yên ngựa Nash tại D*(x) = 0.5", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(43.2), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.65), run_time=0.65)
        wait_dt(5.0)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gan_isometric_minimax.json").write_text(json.dumps(tl, indent=2) + "\n")
