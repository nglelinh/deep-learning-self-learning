"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Self-Supervised Contrastive Learning.

Visualizes learning without manual labels via augmented positive pairs vs batch
negatives, InfoNCE pull/push dynamics with cosine similarity & temperature tau,
and Alignment + Uniformity on a 3D isometric unit hypersphere preventing collapse.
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

# Exact InfoNCE sanity check: pos sim = 0.90, 3 neg sims = -0.10, tau = 0.20
TAU_EX = 0.20
POS_EX = math.exp(0.90 / TAU_EX)
NEG_EX = 3.0 * math.exp(-0.10 / TAU_EX)
INFONCE_EX = -math.log(POS_EX / (POS_EX + NEG_EX))
assert 0.01 < INFONCE_EX < 0.05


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


class SSLIsometricContrastive(Scene):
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

        rng = np.random.default_rng(131)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Học Tự Giám Sát (SSL)", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 50.9
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Unlabeled data ocean (9.3s) ──
        mark("beat1_unlabeled")
        cap = make_caption_pair(
            "Không thể gán nhãn thủ công hàng tỷ bức ảnh!",
            "Học tự giám sát biến chính dữ liệu thành tín hiệu huấn luyện",
            ORANGE_NEON,
        )
        pill = make_pill("Dữ liệu có nhãn: nhỏ & đắt  |  Dữ liệu thô: vô hạn", ORANGE_NEON)
        p1 = ValueTracker(0.0)

        def _build_ocean():
            grp = VGroup()
            prog = p1.get_value()
            # Grid of 4x4 image tiles: only 2 labeled, 14 unlabeled lighting up with SSL
            idx = 0
            for r in range(4):
                for c in range(4):
                    px = -2.4 + c * 1.6
                    py = 2.1 - r * 1.35
                    is_lab = (r == 0 and c < 2)
                    lit = prog > (idx / 16.0)
                    col = EMERALD_NEON if is_lab else (CYAN_NEON if lit else SLATE_DIM)
                    tile = RoundedRectangle(
                        width=1.25, height=1.0, corner_radius=0.14,
                        fill_color=NAVY_CARD, fill_opacity=0.92,
                        stroke_color=col, stroke_width=2.6 if (is_lab or lit) else 1.4,
                    ).move_to([px, py, 0.0])
                    lbl = Text("Nhãn" if is_lab else ("SSL" if lit else "?"), font=FONT_MONO, font_size=18, color=col, weight=BOLD).move_to(tile.get_center())
                    grp.add(tile, lbl)
                    idx += 1
            note = make_pill("Khai thác 100% kho dữ liệu không nhãn!", CYAN_NEON, y=-3.25, width=7.2, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m1 = make_redraw(_build_ocean)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(8.1), run_time=7.3, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(9.3), run_time=0.6)

        # ── BEAT 2: Two Augmented Views = Positive Pair (10.0s) ──
        mark("beat2_views")
        cap = make_caption_pair(
            "Tạo cặp dương từ 2 góc nhìn biến đổi của 1 ảnh",
            "Cắt xoay & đổi màu cùng gốc → Dương · Ảnh khác → Âm",
            EMERALD_NEON,
        )
        pill = make_pill("x̃_i = t_1(x),  x̃_j = t_2(x)  →  Cặp dương (z_i, z_j)", EMERALD_NEON)
        p2 = ValueTracker(0.0)

        def _build_views():
            grp = VGroup()
            prog = p2.get_value()
            # Original image x at top
            orig = RoundedRectangle(width=2.3, height=1.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.6).move_to([0.0, 2.55, 0.0])
            orig_t = Text("Ảnh gốc x", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD).move_to(orig.get_center())
            grp.add(orig, orig_t)

            # Two views
            v1 = RoundedRectangle(width=2.7, height=1.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.5).move_to([-2.15, 0.45, 0.0])
            v1_t = Text("Cắt + Xoay x̃_i", font=FONT_SANS, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to(v1.get_center())
            v2 = RoundedRectangle(width=2.7, height=1.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.5).move_to([2.15, 0.45, 0.0])
            v2_t = Text("Đổi màu x̃_j", font=FONT_SANS, font_size=19, color=EMERALD_NEON, weight=BOLD).move_to(v2.get_center())
            grp.add(
                Arrow(orig.get_bottom() + LEFT * 0.4, v1.get_top(), buff=0.08, color=GOLD_NEON, stroke_width=2.4),
                Arrow(orig.get_bottom() + RIGHT * 0.4, v2.get_top(), buff=0.08, color=GOLD_NEON, stroke_width=2.4),
                v1, v1_t, v2, v2_t,
            )

            # Encoder f(.) -> z_i, z_j
            z1 = RoundedRectangle(width=2.2, height=0.95, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([-2.15, -1.65, 0.0])
            z1_t = Text("z_i = f(x̃_i)", font=FONT_MONO, font_size=19, color=CYAN_NEON, weight=BOLD).move_to(z1.get_center())
            z2 = RoundedRectangle(width=2.2, height=0.95, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([2.15, -1.65, 0.0])
            z2_t = Text("z_j = f(x̃_j)", font=FONT_MONO, font_size=19, color=CYAN_NEON, weight=BOLD).move_to(z2.get_center())
            grp.add(
                Arrow(v1.get_bottom(), z1.get_top(), buff=0.08, color=EMERALD_NEON, stroke_width=2.2),
                Arrow(v2.get_bottom(), z2.get_top(), buff=0.08, color=EMERALD_NEON, stroke_width=2.2),
                z1, z1_t, z2, z2_t,
            )

            # Pulling double arrow between z_i and z_j
            if prog > 0.35:
                pull = DoubleArrow(z1.get_right(), z2.get_left(), buff=0.10, color=EMERALD_NEON, stroke_width=3.2)
                ptxt = Text("Kéo gần!", font=FONT_SANS, font_size=18, color=EMERALD_NEON, weight=BOLD).move_to([0.0, -1.15, 0.0])
                grp.add(pull, ptxt)

            neg = make_pill("Mọi ảnh khác trong batch → Mẫu âm (Đẩy ra xa!)", ROSE_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(neg)
            return grp

        m2 = make_redraw(_build_views)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(10.1), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(18.1), run_time=8.0, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(19.3), run_time=0.6)

        # ── BEAT 3: InfoNCE Pull & Push Dynamics (11.4s) ──
        mark("beat3_infonce")
        cap = make_caption_pair(
            "Hàm mất mát InfoNCE: Kéo cặp dương, đẩy mẫu âm",
            "Tối đa độ tương đồng cosin sim(z_i, z_j) / τ",
            CYAN_NEON,
        )
        pill = make_pill("L = −log [ exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) ]", CYAN_NEON)
        p3 = ValueTracker(0.0)

        def _build_infonce():
            grp = VGroup()
            prog = p3.get_value()
            center = np.array([0.0, 0.20, 0.0])
            ring = Circle(radius=2.55, color=SLATE_DIM, stroke_width=1.6, stroke_opacity=0.45).move_to(center)
            grp.add(ring)

            # Anchor z_i at angle 90 deg
            ang_i = math.pi / 2.0
            pi = center + 2.55 * np.array([math.cos(ang_i), math.sin(ang_i), 0.0])
            # Positive z_j starts at 20 deg and rotates close to 80 deg
            ang_j = math.radians(22.0 + 58.0 * prog)
            pj = center + 2.55 * np.array([math.cos(ang_j), math.sin(ang_j), 0.0])

            # 4 Negatives start somewhat close and get pushed away around bottom hemisphere
            neg_starts = [135.0, 175.0, -35.0, -80.0]
            neg_ends = [185.0, 225.0, -50.0, -100.0]
            for a0, a1 in zip(neg_starts, neg_ends):
                ang = math.radians(a0 + (a1 - a0) * prog)
                pk = center + 2.55 * np.array([math.cos(ang), math.sin(ang), 0.0])
                grp.add(Line(pi, pk, color=ROSE_NEON, stroke_width=1.8, stroke_opacity=0.45))
                grp.add(Dot(pk, radius=0.14, color=ROSE_NEON))

            # Positive link
            grp.add(Line(pi, pj, color=EMERALD_NEON, stroke_width=4.0))
            grp.add(Dot(pi, radius=0.22, color=CYAN_NEON, fill_opacity=0.30))
            grp.add(Dot(pi, radius=0.15, color=CYAN_NEON))
            grp.add(Dot(pj, radius=0.22, color=EMERALD_NEON, fill_opacity=0.30))
            grp.add(Dot(pj, radius=0.15, color=EMERALD_NEON))
            grp.add(Text("z_i", font=FONT_MONO, font_size=19, color=CYAN_NEON, weight=BOLD).move_to(pi + np.array([0.0, 0.38, 0.0])))
            grp.add(Text("z_j (+)", font=FONT_MONO, font_size=18, color=EMERALD_NEON, weight=BOLD).move_to(pj + np.array([0.52, 0.25, 0.0])))

            sim_val = math.cos(ang_i - ang_j)
            stat = make_pill(f"cos(z_i, z_j) = {sim_val:.2f}   |   Nhiệt độ τ = 0.20", GOLD_NEON, y=-3.25, width=7.5, height=0.72, font=FONT_MONO, font_size=20)
            grp.add(stat)
            return grp

        m3 = make_redraw(_build_infonce)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(20.1), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(29.5), run_time=9.4, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(30.7), run_time=0.6)

        # ── BEAT 4: 3D Isometric Unit Hypersphere (Alignment + Uniformity) (10.7s) ──
        mark("beat4_3d_sphere")
        cap = make_caption_pair(
            "Mặt cầu đơn vị 3D Isometric: Căn chỉnh & Dàn đều",
            "Ngăn sụp đổ biểu diễn khi mọi vector co cụm về 1 điểm",
            GOLD_NEON,
        )
        pill = make_pill("Alignment (cặp dương sát) + Uniformity (dàn đều mặt cầu S^{d-1})", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_sphere():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.5 + 0.85 * prog
            elev = 0.38
            scale = 1.95
            cx, cy = 0.0, -0.35

            # Wireframe unit sphere (latitudes & longitudes)
            for lat in [-60, -30, 0, 30, 60]:
                phi = math.radians(lat)
                r = math.cos(phi)
                z = math.sin(phi)
                pts = [iso_project(r * math.cos(t), r * math.sin(t), z, azim, elev, scale, cx, cy)
                       for t in np.linspace(0, 2 * math.pi, 40)]
                grp.add(VMobject(color=BLUE_NEON, stroke_width=1.2, stroke_opacity=0.35).set_points_as_corners(pts))
            for lon in range(0, 180, 30):
                th = math.radians(lon)
                pts = [iso_project(math.cos(p) * math.cos(th), math.cos(p) * math.sin(th), math.sin(p), azim, elev, scale, cx, cy)
                       for p in np.linspace(0, 2 * math.pi, 40)]
                grp.add(VMobject(color=CYAN_NEON, stroke_width=1.2, stroke_opacity=0.30).set_points_as_corners(pts))

            # 6 semantic clusters spreading uniformly on the sphere
            base_dirs = [
                (0.95, 0.25, 0.18, CYAN_NEON),
                (-0.90, 0.30, 0.31, EMERALD_NEON),
                (0.20, 0.92, -0.33, GOLD_NEON),
                (-0.25, -0.90, 0.35, ROSE_NEON),
                (0.35, -0.20, 0.91, PURPLE_NEON),
                (-0.30, 0.25, -0.92, ORANGE_NEON),
            ]
            for dx, dy, dz, col in base_dirs:
                # Start clumped near (0, 0, 1) and spread out to uniform target
                vx = (1.0 - prog) * 0.15 + prog * dx
                vy = (1.0 - prog) * 0.15 + prog * dy
                vz = (1.0 - prog) * 0.98 + prog * dz
                norm = math.sqrt(vx * vx + vy * vy + vz * vz)
                vx, vy, vz = vx / norm, vy / norm, vz / norm
                p_a = iso_project(vx, vy, vz, azim, elev, scale, cx, cy)
                p_b = iso_project(vx + 0.06, vy - 0.05, vz + 0.04, azim, elev, scale, cx, cy)
                grp.add(Dot(p_a, radius=0.14, color=col))
                grp.add(Dot(p_b, radius=0.11, color=col, fill_opacity=0.80))

            badge = make_pill("Không sụp đổ: các cụm phủ đều khắp mặt cầu đơn vị!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_sphere)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(31.5), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(40.2), run_time=8.7, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(41.4), run_time=0.6)

        # ── BEAT 5: Summary Card (9.5s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Nền móng của thị giác & đa phương thức hiện đại",
            "SimCLR, MoCo, DINOv2 và CLIP đều đứng trên trực giác này",
            CYAN_NEON,
        )
        pill = make_pill("Tự giám sát = Học biểu diễn mạnh mà không cần nhãn!", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Tạo 2 góc nhìn biến đổi làm cặp dương tự động", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("2. InfoNCE kéo cặp dương gần, đẩy mẫu âm xa", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("3. Căn chỉnh + Dàn đều trên mặt cầu ngăn sụp đổ", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
            Text("4. Cốt lõi của SimCLR, DINOv2 & CLIP đa phương thức", font=FONT_SANS, font_size=21, color=PURPLE_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(42.2), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(5.9)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ssl_isometric_contrastive.json").write_text(json.dumps(tl, indent=2) + "\n")
