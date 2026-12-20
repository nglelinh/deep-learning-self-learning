"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Adam & AdamW Optimizer.

Simulates real SGD vs Momentum vs Adam trajectories on an ill-conditioned ravine
L(u, v) = 0.14*u^2 + 2.2*v^2 (condition number ~15.7), then races SGD vs Adam
on a 3D isometric neon ravine surface and contrasts Adam vs decoupled AdamW.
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

# Real optimizer trajectories on L(u, v) = A*u^2 + B*v^2
A_COEF, B_COEF = 0.14, 2.20


def loss_fn(u: float, v: float) -> float:
    return A_COEF * u * u + B_COEF * v * v


def grad_fn(u: float, v: float) -> tuple[float, float]:
    return 2.0 * A_COEF * u, 2.0 * B_COEF * v


def sim_sgd(steps: int = 28):
    u, v = -2.4, 0.85
    pts = [(u, v)]
    lr = 0.44
    for _ in range(steps):
        gu, gv = grad_fn(u, v)
        u -= lr * gu
        v -= lr * gv
        pts.append((u, v))
    return pts


def sim_momentum(steps: int = 28):
    u, v = -2.4, 0.85
    mu, mv = 0.0, 0.0
    pts = [(u, v)]
    lr, beta = 0.18, 0.78
    for _ in range(steps):
        gu, gv = grad_fn(u, v)
        mu = beta * mu + (1.0 - beta) * gu
        mv = beta * mv + (1.0 - beta) * gv
        u -= lr * mu
        v -= lr * mv
        pts.append((u, v))
    return pts


def sim_adam(steps: int = 28):
    u, v = -2.4, 0.85
    mu, mv = 0.0, 0.0
    vu, vv = 0.0, 0.0
    pts = [(u, v)]
    lr, b1, b2, eps = 0.14, 0.80, 0.99, 1e-8
    for t in range(1, steps + 1):
        gu, gv = grad_fn(u, v)
        mu = b1 * mu + (1.0 - b1) * gu
        mv = b1 * mv + (1.0 - b1) * gv
        vu = b2 * vu + (1.0 - b2) * gu * gu
        vv = b2 * vv + (1.0 - b2) * gv * gv
        mh_u, mh_v = mu / (1.0 - b1 ** t), mv / (1.0 - b1 ** t)
        vh_u, vh_v = vu / (1.0 - b2 ** t), vv / (1.0 - b2 ** t)
        u -= lr * mh_u / (math.sqrt(vh_u) + eps)
        v -= lr * mh_v / (math.sqrt(vh_v) + eps)
        pts.append((u, v))
    return pts


TRAJ_SGD = sim_sgd(28)
TRAJ_MOM = sim_momentum(28)
TRAJ_ADAM = sim_adam(28)
assert loss_fn(*TRAJ_ADAM[-1]) < loss_fn(*TRAJ_SGD[-1]) * 0.2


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


class AdamWIsometricValley(Scene):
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

        rng = np.random.default_rng(71)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=CYAN_NEON, fill_opacity=rng.uniform(0.10, 0.25)))
        self.add(bg_dots)

        header = Text("Adam & AdamW Optimizer", font=FONT_TITLE, font_size=33, color=CYAN_NEON, weight=BOLD)
        header.move_to([0.0, 6.95, 0.0])
        h_line = Line([-3.9, 6.42, 0.0], [3.9, 6.42, 0.0], stroke_color=BLUE_NEON, stroke_width=1.5, stroke_opacity=0.6)

        prog_track = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], stroke_color=SLATE_DIM, stroke_width=4.0, stroke_opacity=0.35)
        prog_val = ValueTracker(0.0)
        prog_fill = make_redraw(lambda: Line(
            [-3.8, -6.95, 0.0],
            [-3.8 + 7.6 * max(0.005, min(1.0, prog_val.get_value())), -6.95, 0.0],
            stroke_color=CYAN_NEON,
            stroke_width=5.0,
        ))
        self.add(header, h_line, prog_track, prog_fill)

        def _contour_2d(trajs_spec: list, progress: float):
            grp = VGroup()
            cx, cy = 0.0, 0.25
            sx, sy = 1.32, 2.25
            # Draw elliptical contour levels of L(u,v) = 0.14*u^2 + 2.2*v^2
            for level in (0.12, 0.35, 0.75, 1.35, 2.1):
                rx = math.sqrt(level / A_COEF) * sx
                ry = math.sqrt(level / B_COEF) * sy
                if rx < 4.1 and ry < 3.4:
                    grp.add(Ellipse(width=2 * rx, height=2 * ry, stroke_color=BLUE_NEON, stroke_width=1.4, stroke_opacity=0.38).move_to([cx, cy, 0.0]))
            grp.add(Dot([cx, cy, 0.0], radius=0.11, color=EMERALD_NEON))
            grp.add(Text("Tâm tối ưu", font=FONT_SANS, font_size=17, color=EMERALD_NEON, weight=BOLD).move_to([cx + 0.95, cy - 0.32, 0.0]))

            for pts_uv, col, lbl in trajs_spec:
                k_f = progress * (len(pts_uv) - 1)
                k_i = int(min(len(pts_uv) - 1, math.floor(k_f)))
                scr = [np.array([cx + u * sx, cy + v * sy, 0.0]) for (u, v) in pts_uv[:k_i + 1]]
                if k_i < len(pts_uv) - 1:
                    fr = k_f - k_i
                    u_c = pts_uv[k_i][0] * (1 - fr) + pts_uv[k_i + 1][0] * fr
                    v_c = pts_uv[k_i][1] * (1 - fr) + pts_uv[k_i + 1][1] * fr
                    scr.append(np.array([cx + u_c * sx, cy + v_c * sy, 0.0]))
                if len(scr) >= 2:
                    vm = VMobject(stroke_color=col, stroke_width=3.6)
                    vm.set_points_as_corners(scr)
                    grp.add(vm)
                grp.add(Dot(scr[-1], radius=0.12, color=col))

            # Legend badges
            leg = VGroup()
            for _, col, lbl in trajs_spec:
                b = RoundedRectangle(width=2.3, height=0.62, corner_radius=0.12, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=col, stroke_width=1.8)
                t = Text(lbl, font=FONT_SANS, font_size=19, color=col, weight=BOLD)
                leg.add(VGroup(b, t))
            leg.arrange(RIGHT, buff=0.30).move_to([0.0, -3.55, 0.0])
            grp.add(leg)
            return grp

        # BEAT 1: SGD Zig-Zag (11.0s)
        mark("beat1_zigzag")
        cap = make_caption_pair("SGD dao động zíc zắc trên thung lũng hẹp!", "Một tốc độ học không thể vừa cả dốc đứng lẫn đáy phẳng", RED_NEON)
        form = make_formula_pill("SGD:  w ← w − η · g_t   (nảy qua lại 2 vách)", ROSE_NEON)
        p1 = ValueTracker(0.0)
        m1 = make_redraw(lambda: _contour_2d([(TRAJ_SGD, RED_NEON, "SGD")], p1.get_value()))
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(m1), run_time=1.2)
        play_t(p1.animate.set_value(1.0), prog_val.animate.set_value(0.20), run_time=8.6, rate_func=linear)
        wait_t(1.2)

        # BEAT 2: Momentum (11.8s)
        mark("beat2_momentum")
        cap2 = make_caption_pair("Momentum: tích lũy quán tính bậc nhất m_t", "Triệt tiêu dao động ngang, cộng dồn lực dọc thung lũng", ORANGE_NEON)
        form2 = make_formula_pill("m_t = β₁·m_{t-1} + (1 − β₁)·g_t", ORANGE_NEON)
        p2 = ValueTracker(0.0)
        m2 = make_redraw(lambda: _contour_2d([(TRAJ_SGD, RED_NEON, "SGD"), (TRAJ_MOM, ORANGE_NEON, "Momentum")], p2.get_value()))
        play_t(FadeOut(m1), ReplacementTransform(cap, cap2), ReplacementTransform(form, form2), FadeIn(m2), run_time=1.0)
        cap, form = cap2, form2
        play_t(p2.animate.set_value(1.0), prog_val.animate.set_value(0.41), run_time=9.4, rate_func=linear)
        wait_t(1.4)

        # BEAT 3: Adam Adaptive Scaling (12.5s)
        mark("beat3_adaptive")
        cap3 = make_caption_pair("Adam: thêm phương sai bậc hai v_t tự cân chỉnh", "Chiều dốc chia nhỏ bước, chiều phẳng nới rộng bước!", CYAN_NEON)
        form3 = make_formula_pill("w ← w − η · m̂_t / (√v̂_t + ε)", CYAN_NEON)
        p3 = ValueTracker(0.0)
        m3 = make_redraw(lambda: _contour_2d([(TRAJ_SGD, RED_NEON, "SGD"), (TRAJ_MOM, ORANGE_NEON, "Momentum"), (TRAJ_ADAM, CYAN_NEON, "Adam")], p3.get_value()))
        play_t(FadeOut(m2), ReplacementTransform(cap, cap3), ReplacementTransform(form, form3), FadeIn(m3), run_time=1.0)
        cap, form = cap3, form3
        play_t(p3.animate.set_value(1.0), prog_val.animate.set_value(0.63), run_time=10.1, rate_func=linear)
        wait_t(1.4)

        # BEAT 4: 3D Isometric Ravine Race (9.6s)
        mark("beat4_3d_race")
        cap4 = make_caption_pair("Cuộc đua trên thung lũng 3D Isometric", "Adam lướt thẳng xuống đáy khi SGD còn đang nảy!", GOLD_NEON)
        form4 = make_formula_pill("L(u, v) = 0.14·u² + 2.20·v²   (độ điều kiện ≈ 16)", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_ravine():
            s = p4.get_value()
            grp = VGroup()
            az = -0.60 + 0.30 * s
            el = 0.52
            sc = 1.15
            cx, cy = 0.0, -0.75

            us = np.linspace(-2.5, 2.5, 11)
            vs = np.linspace(-1.05, 1.05, 9)
            for vv in vs:
                pts = [iso_project(u0, vv * 1.4, min(2.3, loss_fn(u0, vv)), az, el, sc, cx, cy) for u0 in np.linspace(-2.5, 2.5, 18)]
                c = VMobject(stroke_color=BLUE_NEON, stroke_width=1.3, stroke_opacity=0.38)
                c.set_points_as_corners(pts)
                grp.add(c)
            for uu in us:
                pts = [iso_project(uu, v0 * 1.4, min(2.3, loss_fn(uu, v0)), az, el, sc, cx, cy) for v0 in np.linspace(-1.05, 1.05, 13)]
                c = VMobject(stroke_color=BLUE_NEON, stroke_width=1.3, stroke_opacity=0.38)
                c.set_points_as_corners(pts)
                grp.add(c)

            pmin = iso_project(0.0, 0.0, 0.0, az, el, sc, cx, cy)
            grp.add(Dot(pmin, radius=0.11, color=EMERALD_NEON))

            for traj, col in ((TRAJ_SGD, RED_NEON), (TRAJ_ADAM, CYAN_NEON)):
                k_i = int(min(len(traj) - 1, math.floor(s * (len(traj) - 1))))
                pts = [iso_project(u0, v0 * 1.4, min(2.3, loss_fn(u0, v0)) + 0.08, az, el, sc, cx, cy) for (u0, v0) in traj[:k_i + 1]]
                if len(pts) >= 2:
                    vm = VMobject(stroke_color=col, stroke_width=3.8)
                    vm.set_points_as_corners(pts)
                    grp.add(vm)
                grp.add(Dot(pts[-1], radius=0.13, color=col))

            step_n = int(round(s * 28))
            b_sgd = RoundedRectangle(width=3.6, height=0.72, corner_radius=0.12, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=RED_NEON, stroke_width=1.8).move_to([-1.9, 3.65, 0.0])
            t_sgd = Text(f"SGD L={loss_fn(*TRAJ_SGD[step_n]):.2f}", font=FONT_MONO, font_size=19, color=ROSE_NEON, weight=BOLD).move_to(b_sgd.get_center())
            b_ad = RoundedRectangle(width=3.6, height=0.72, corner_radius=0.12, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=CYAN_NEON, stroke_width=1.8).move_to([1.9, 3.65, 0.0])
            t_ad = Text(f"Adam L={loss_fn(*TRAJ_ADAM[step_n]):.3f}", font=FONT_MONO, font_size=19, color=CYAN_NEON, weight=BOLD).move_to(b_ad.get_center())
            grp.add(b_sgd, t_sgd, b_ad, t_ad)
            return grp

        m4 = make_redraw(_build_3d_ravine)
        play_t(FadeOut(m3), ReplacementTransform(cap, cap4), ReplacementTransform(form, form4), FadeIn(m4), run_time=1.0)
        cap, form = cap4, form4
        play_t(p4.animate.set_value(1.0), prog_val.animate.set_value(0.82), run_time=7.6, rate_func=smooth)
        wait_t(1.0)

        # BEAT 5: AdamW Decoupled Weight Decay (11.7s)
        mark("beat5_adamw")
        cap5 = make_caption_pair("AdamW: tách Weight Decay khỏi mẫu số √v̂_t", "Bộ tối ưu mặc định cho hầu hết mô hình học sâu hiện đại", EMERALD_NEON)
        form5 = make_formula_pill("AdamW:  w ← w − η·m̂/(√v̂+ε) − η·λ·w", GOLD_NEON)

        card = RoundedRectangle(width=7.8, height=4.6, corner_radius=0.24, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        bullets = VGroup(
            Text("1. Momentum m_t: mượt hóa hướng đi", font=FONT_SANS, font_size=24, color=ORANGE_NEON, weight=BOLD),
            Text("2. Adaptive √v_t: tốc độ học riêng từng trọng số", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD),
            Text("3. AdamW: tách −ηλw ra ngoài chuẩn hóa √v_t", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD),
            Text("→ Hội tụ nhanh, điều chuẩn chuẩn xác cho LLM/ViT", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.42)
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
            run_time=2.8,
        )
        wait_t(8.9)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/adamw_isometric_valley.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
