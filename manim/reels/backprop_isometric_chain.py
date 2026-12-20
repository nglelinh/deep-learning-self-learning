"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Backpropagation & Gradient Descent.

Uses exact scalar network math (x=2.0, w1=0.5, w2=1.5, y=2.0 -> y_hat=1.5, L=0.125;
chain rule dL/dw2=-0.5, dL/dw1=-1.5; step eta=0.1 -> w1=0.65, w2=1.55, L=0.00011)
and a 3D isometric neon loss bowl with live gradient descent trajectory.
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

# Exact verified math
X_IN = 2.0
W1_0, W2_0 = 0.5, 1.5
Y_TRUE = 2.0
H_VAL = W1_0 * X_IN            # 1.0
Y_HAT_0 = W2_0 * H_VAL         # 1.5
LOSS_0 = 0.5 * (Y_HAT_0 - Y_TRUE) ** 2  # 0.125
DL_DY = Y_HAT_0 - Y_TRUE       # -0.5
DL_DW2 = DL_DY * H_VAL         # -0.5
DL_DH = DL_DY * W2_0           # -0.75
DL_DW1 = DL_DH * X_IN          # -1.5
ETA = 0.1
W1_1 = W1_0 - ETA * DL_DW1     # 0.65
W2_1 = W2_0 - ETA * DL_DW2     # 1.55
Y_HAT_1 = W2_1 * (W1_1 * X_IN) # 2.015
LOSS_1 = 0.5 * (Y_HAT_1 - Y_TRUE) ** 2  # 0.0001125

assert abs(LOSS_0 - 0.125) < 1e-9
assert abs(DL_DW1 - (-1.5)) < 1e-9
assert abs(LOSS_1 - 0.0001125) < 1e-9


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


def iso_project(x: float, y: float, z: float, tilt: float, azim: float,
                elev: float, scale: float, cx: float, cy: float) -> np.ndarray:
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    x1 = ca * x - sa * y
    y1 = sa * x + ca * y
    px3 = x1
    py3 = se * y1 + ce * z
    px = (1.0 - tilt) * x + tilt * px3
    py = (1.0 - tilt) * y + tilt * py3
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


class BackpropIsometricChain(Scene):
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

        # Subtle background dots
        rng = np.random.default_rng(7)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=BLUE_NEON, fill_opacity=rng.uniform(0.10, 0.26)))
        self.add(bg_dots)

        # Persistent header + progress bar
        header = Text("Backpropagation & Gradient Descent", font=FONT_TITLE, font_size=31, color=CYAN_NEON, weight=BOLD)
        if header.width > 8.3:
            header.scale_to_fit_width(8.3)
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

        # ===================================================================
        # BEAT 1: Hook — Multi-layer neon neural network pulsing (10.5s)
        # ===================================================================
        mark("beat1_hook")
        cap = make_caption_pair("Hàng tỷ trọng số học cách tự sửa lỗi?", "Tín hiệu ngược dẫn đường cho từng liên kết", GOLD_NEON)
        form = make_formula_pill("Mục tiêu:  min L(w)  qua  ∂L / ∂w", CYAN_NEON)

        # Build 4-layer stylized neon MLP
        layer_x = [-3.0, -1.0, 1.0, 3.0]
        layer_counts = [3, 5, 5, 2]
        nodes_pos = []
        for lx, cnt in zip(layer_x, layer_counts):
            ys = np.linspace(-2.1, 2.1, cnt) if cnt > 1 else [0.0]
            nodes_pos.append([np.array([lx, float(y) + 0.15, 0.0]) for y in ys])

        pulse_t = ValueTracker(0.0)  # 0..1 forward, 1..2 backward

        def _build_mlp():
            p = pulse_t.get_value()
            grp = VGroup()
            # Edges
            for l in range(len(nodes_pos) - 1):
                for p1 in nodes_pos[l]:
                    for p2 in nodes_pos[l + 1]:
                        if p <= 1.0:
                            wave_x = -3.2 + 6.4 * p
                            mid_x = 0.5 * (p1[0] + p2[0])
                            dist = abs(mid_x - wave_x)
                            lit = max(0.0, 1.0 - dist / 1.4)
                            col = interpolate_color(ManimColor(SLATE_DIM), ManimColor(CYAN_NEON), lit)
                            op = 0.18 + 0.65 * lit
                            sw = 1.2 + 1.8 * lit
                        else:
                            q = p - 1.0
                            wave_x = 3.2 - 6.4 * q
                            mid_x = 0.5 * (p1[0] + p2[0])
                            dist = abs(mid_x - wave_x)
                            lit = max(0.0, 1.0 - dist / 1.4)
                            col = interpolate_color(ManimColor(SLATE_DIM), ManimColor(RED_NEON), lit)
                            op = 0.18 + 0.72 * lit
                            sw = 1.2 + 2.2 * lit
                        grp.add(Line(p1, p2, stroke_color=col, stroke_width=sw, stroke_opacity=op))
            # Nodes
            for l, layer in enumerate(nodes_pos):
                for pt in layer:
                    if p <= 1.0:
                        wave_x = -3.2 + 6.4 * p
                        lit = max(0.0, 1.0 - abs(pt[0] - wave_x) / 1.2)
                        scol = CYAN_NEON if lit > 0.25 else BLUE_NEON
                    else:
                        q = p - 1.0
                        wave_x = 3.2 - 6.4 * q
                        lit = max(0.0, 1.0 - abs(pt[0] - wave_x) / 1.2)
                        scol = ROSE_NEON if lit > 0.25 else PURPLE_NEON
                    grp.add(Circle(radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95,
                                   stroke_color=scol, stroke_width=2.2 + 1.6 * lit).move_to(pt))
            # Direction badge
            if p <= 1.0:
                btxt = Text("Lượt xuôi: tính dự đoán ŷ →", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD)
            else:
                btxt = Text("← Lượt ngược: truyền gradient ∂L/∂w", font=FONT_SANS, font_size=22, color=ROSE_NEON, weight=BOLD)
            btxt.move_to([0.0, -3.15, 0.0])
            grp.add(btxt)
            return grp

        mlp_mob = make_redraw(_build_mlp)
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(mlp_mob), run_time=1.3)
        play_t(pulse_t.animate.set_value(1.0), prog_val.animate.set_value(0.10), run_time=4.0, rate_func=linear)
        play_t(pulse_t.animate.set_value(2.0), prog_val.animate.set_value(0.20), run_time=4.2, rate_func=linear)
        wait_t(1.0)

        # ===================================================================
        # BEAT 2: Forward Pass Computation Graph (10.6s)
        # ===================================================================
        mark("beat2_forward")
        cap2 = make_caption_pair("Lượt xuôi: tính dự đoán & sai số L", "x = 2.0  →  h = 1.0  →  ŷ = 1.5  (nhãn y = 2.0)", EMERALD_NEON)
        form2 = make_formula_pill("L = ½(ŷ − y)² = ½(1.5 − 2.0)² = 0.125", EMERALD_NEON)

        fwd_prog = ValueTracker(0.0)  # 0..4
        node_xs = [-3.1, -1.05, 1.05, 3.1]
        node_y = 0.85

        def _build_graph(mode: str, val: float):
            grp = VGroup()
            labels_top = ["x", "h = w₁x", "ŷ = w₂h", "Loss L"]
            vals_mid = ["2.0", "1.0", "1.5", "0.125"]
            cols = [EMERALD_NEON, CYAN_NEON, PURPLE_NEON, GOLD_NEON]
            edge_lbls = ["× w₁=0.5", "× w₂=1.5", "y=2.0"]

            # Edges forward
            for i in range(3):
                p1 = np.array([node_xs[i] + 0.72, node_y, 0.0])
                p2 = np.array([node_xs[i + 1] - 0.72, node_y, 0.0])
                lit = 1.0 if mode == "back" else max(0.0, min(1.0, val - i))
                ecol = CYAN_NEON if lit > 0.1 else SLATE_DIM
                grp.add(Arrow(p1, p2, buff=0.04, color=ecol, stroke_width=2.6 + 1.2 * lit, max_tip_length_to_length_ratio=0.28))
                el = Text(edge_lbls[i], font=FONT_MONO, font_size=16, color=ORANGE_NEON if i < 2 else GOLD_NEON, weight=BOLD)
                el.move_to([(node_xs[i] + node_xs[i + 1]) * 0.5, node_y + 0.92, 0.0])
                grp.add(el)
                if mode == "fwd" and 0.02 < (val - i) < 0.98:
                    frac = val - i
                    grp.add(Dot(p1 + frac * (p2 - p1), radius=0.11, color=GOLD_NEON))

            # Nodes
            for i in range(4):
                reached = True if mode == "back" else (val >= i - 0.05)
                sc = cols[i] if reached else SLATE_DIM
                box = RoundedRectangle(width=1.42, height=1.18, corner_radius=0.18,
                                       fill_color=NAVY_CARD, fill_opacity=0.96, stroke_color=sc, stroke_width=2.6)
                box.move_to([node_xs[i], node_y, 0.0])
                t_top = Text(labels_top[i], font=FONT_MONO, font_size=16, color=WHITE_SOFT).move_to([node_xs[i], node_y + 0.30, 0.0])
                t_val = Text(vals_mid[i] if reached else "?", font=FONT_MONO, font_size=22, color=sc, weight=BOLD).move_to([node_xs[i], node_y - 0.20, 0.0])
                grp.add(box, t_top, t_val)

            if mode == "fwd":
                step_i = int(min(3, max(0, math.floor(val))))
                notes = [
                    "Đầu vào x = 2.0 đi vào tầng thứ nhất",
                    "Nhân w₁ = 0.5  →  h = 1.0",
                    "Nhân w₂ = 1.5  →  dự đoán ŷ = 1.5",
                    "Lệch −0.5 so với y = 2.0  →  L = 0.125",
                ]
                nt = Text(notes[step_i], font=FONT_SANS, font_size=22, color=WHITE_SOFT, weight=BOLD)
                nt.move_to([0.0, -1.65, 0.0])
                grp.add(nt)
            else:
                # Backward red curved chain-rule arrows below nodes
                back_steps = [
                    (3, 2, "∂L/∂ŷ = −0.50", "∂L/∂w₂ = −0.50"),
                    (2, 1, "× w₂ (1.5) → −0.75", "∂L/∂h = −0.75"),
                    (1, 0, "× x (2.0) → −1.50", "∂L/∂w₁ = −1.50"),
                ]
                for idx, (s_from, s_to, edge_t, res_t) in enumerate(back_steps):
                    prog_b = max(0.0, min(1.0, val - idx))
                    if prog_b > 0.02:
                        p_start = np.array([node_xs[s_from], node_y - 0.68, 0.0])
                        p_end = np.array([node_xs[s_to], node_y - 0.68, 0.0])
                        ca = CurvedArrow(p_start, p_end, angle=-0.55, color=RED_NEON, stroke_width=3.2)
                        grp.add(ca)
                        lbl = Text(edge_t, font=FONT_MONO, font_size=15, color=ROSE_NEON, weight=BOLD)
                        lbl.move_to([(node_xs[s_from] + node_xs[s_to]) * 0.5, node_y - 1.52 - 0.12 * (idx % 2), 0.0])
                        grp.add(lbl)

                # Gradient readout cards below
                cards = VGroup()
                if val >= 0.7:
                    c1 = RoundedRectangle(width=3.55, height=0.88, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.0)
                    t1 = Text("∂L/∂w₂ = −0.50", font=FONT_MONO, font_size=21, color=ROSE_NEON, weight=BOLD)
                    cards.add(VGroup(c1, t1))
                if val >= 2.2:
                    c2 = RoundedRectangle(width=3.55, height=0.88, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=RED_NEON, stroke_width=2.2)
                    t2 = Text("∂L/∂w₁ = −1.50", font=FONT_MONO, font_size=21, color=RED_NEON, weight=BOLD)
                    cards.add(VGroup(c2, t2))
                if len(cards) > 0:
                    cards.arrange(RIGHT, buff=0.35).move_to([0.0, -2.55, 0.0])
                    grp.add(cards)

                if val >= 2.5:
                    hint = Text("w₁ nhạy gấp 3 lần w₂ → cần tăng w₁ mạnh hơn!", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD)
                    hint.move_to([0.0, -3.65, 0.0])
                    grp.add(hint)
            return grp

        fwd_mob = make_redraw(lambda: _build_graph("fwd", fwd_prog.get_value()))
        play_t(
            FadeOut(mlp_mob),
            ReplacementTransform(cap, cap2),
            ReplacementTransform(form, form2),
            FadeIn(fwd_mob),
            run_time=1.0,
        )
        cap, form = cap2, form2
        play_t(fwd_prog.animate.set_value(3.95), prog_val.animate.set_value(0.40), run_time=8.4, rate_func=linear)
        wait_t(1.2)

        # ===================================================================
        # BEAT 3: Backward Pass — Chain Rule Wave (10.2s)
        # ===================================================================
        mark("beat3_backward")
        cap3 = make_caption_pair("Lượt ngược: Quy tắc dây chuyền", "Nhân đạo hàm cục bộ từ Loss L về từng trọng số", RED_NEON)
        form3 = make_formula_pill("∂L/∂w₁ = (∂L/∂ŷ)·(∂ŷ/∂h)·(∂h/∂w₁) = −1.50", ROSE_NEON)

        bwd_prog = ValueTracker(0.0)  # 0..3
        bwd_mob = make_redraw(lambda: _build_graph("back", bwd_prog.get_value()))
        play_t(
            FadeOut(fwd_mob),
            ReplacementTransform(cap, cap3),
            ReplacementTransform(form, form3),
            FadeIn(bwd_mob),
            run_time=0.9,
        )
        cap, form = cap3, form3
        play_t(bwd_prog.animate.set_value(3.0), prog_val.animate.set_value(0.60), run_time=8.1, rate_func=smooth)
        wait_t(1.2)

        # ===================================================================
        # BEAT 4: 3D Isometric Loss Landscape & Gradient Descent (9.6s)
        # ===================================================================
        mark("beat4_3d_descent")
        cap4 = make_caption_pair("Trượt xuống đáy mặt cong mất mát 3D", "Bước ngược chiều gradient: w ← w − η·∇L", ORANGE_NEON)
        form4 = make_formula_pill("w₁: 0.50 → 0.65   |   w₂: 1.50 → 1.55   (η = 0.1)", ORANGE_NEON)

        # Precompute gradient descent trajectory on smooth convex bowl L(u,v) = 0.38*u^2 + 0.55*v^2
        # starting at (-1.55, 1.35) down to (0, 0)
        traj = []
        u, v = -1.55, 1.35
        for _ in range(28):
            z = 0.36 * u * u + 0.52 * v * v
            traj.append((u, v, z))
            u -= 0.16 * (0.72 * u)
            v -= 0.16 * (1.04 * v)
        traj.append((0.0, 0.0, 0.0))

        surf_prog = ValueTracker(0.0)  # 0..1

        def _build_3d_bowl():
            s = surf_prog.get_value()
            grp = VGroup()
            az = -0.62 + 0.35 * s
            el = 0.56
            sc = 1.65
            cx, cy = 0.0, -0.55

            grid_vals = np.linspace(-1.7, 1.7, 11)
            # Wireframe surface mesh
            for gv in grid_vals:
                pts_u = [iso_project(u0, gv, 0.36 * u0 * u0 + 0.52 * gv * gv, 1.0, az, el, sc, cx, cy) for u0 in np.linspace(-1.7, 1.7, 15)]
                pts_v = [iso_project(gv, v0, 0.36 * gv * gv + 0.52 * v0 * v0, 1.0, az, el, sc, cx, cy) for v0 in np.linspace(-1.7, 1.7, 15)]
                for pts in (pts_u, pts_v):
                    curve = VMobject(stroke_color=BLUE_NEON, stroke_width=1.4, stroke_opacity=0.42)
                    curve.set_points_as_corners(pts)
                    grp.add(curve)

            # Minimum star at (0, 0, 0)
            p_min = iso_project(0.0, 0.0, 0.0, 1.0, az, el, sc, cx, cy)
            grp.add(Dot(p_min, radius=0.12, color=EMERALD_NEON))
            grp.add(Text("Đáy L min", font=FONT_SANS, font_size=18, color=EMERALD_NEON, weight=BOLD).next_to(p_min, DOWN, buff=0.14))

            # Trajectory up to current progress
            k_f = s * (len(traj) - 1)
            k_i = int(min(len(traj) - 1, math.floor(k_f)))
            t_pts = [iso_project(tx, ty, tz + 0.06, 1.0, az, el, sc, cx, cy) for (tx, ty, tz) in traj[:k_i + 1]]
            if k_i < len(traj) - 1:
                frac = k_f - k_i
                u_c = traj[k_i][0] * (1 - frac) + traj[k_i + 1][0] * frac
                v_c = traj[k_i][1] * (1 - frac) + traj[k_i + 1][1] * frac
                z_c = 0.36 * u_c * u_c + 0.52 * v_c * v_c
                p_cur = iso_project(u_c, v_c, z_c + 0.06, 1.0, az, el, sc, cx, cy)
                t_pts.append(p_cur)
            else:
                u_c, v_c, z_c = traj[-1]
                p_cur = t_pts[-1]

            if len(t_pts) >= 2:
                path_mob = VMobject(stroke_color=GOLD_NEON, stroke_width=4.0)
                path_mob.set_points_as_corners(t_pts)
                grp.add(path_mob)

            # Gradient arrow (-grad)
            if math.hypot(u_c, v_c) > 0.15:
                gu, gv = -0.72 * u_c, -1.04 * v_c
                gn = math.hypot(gu, gv)
                p_tip = iso_project(u_c + 0.45 * gu / gn, v_c + 0.45 * gv / gn, z_c + 0.06, 1.0, az, el, sc, cx, cy)
                grp.add(Arrow(p_cur, p_tip, buff=0.0, color=RED_NEON, stroke_width=3.6, max_tip_length_to_length_ratio=0.35))

            grp.add(Dot(p_cur, radius=0.14, color=ORANGE_NEON))
            grp.add(Circle(radius=0.22, stroke_color=GOLD_NEON, stroke_width=2.0).move_to(p_cur))

            # Axis labels
            p_w1 = iso_project(1.95, -1.7, 0.0, 1.0, az, el, sc, cx, cy)
            p_w2 = iso_project(-1.7, 1.95, 0.0, 1.0, az, el, sc, cx, cy)
            grp.add(Text("w₁", font=FONT_MONO, font_size=22, color=CYAN_NEON, weight=BOLD).move_to(p_w1))
            grp.add(Text("w₂", font=FONT_MONO, font_size=22, color=PURPLE_NEON, weight=BOLD).move_to(p_w2))

            # Live Loss badge
            loss_disp = LOSS_0 * ((1.0 - s) ** 2.6) + LOSS_1
            bd = RoundedRectangle(width=3.7, height=0.76, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=GOLD_NEON, stroke_width=1.8).move_to([0.0, 3.65, 0.0])
            bt = Text(f"Loss L = {loss_disp:.4f}", font=FONT_MONO, font_size=22, color=GOLD_NEON, weight=BOLD).move_to(bd.get_center())
            grp.add(bd, bt)
            return grp

        bowl_mob = make_redraw(_build_3d_bowl)
        play_t(
            FadeOut(bwd_mob),
            ReplacementTransform(cap, cap4),
            ReplacementTransform(form, form4),
            FadeIn(bowl_mob),
            run_time=1.0,
        )
        cap, form = cap4, form4
        play_t(surf_prog.animate.set_value(1.0), prog_val.animate.set_value(0.82), run_time=7.6, rate_func=smooth)
        wait_t(1.0)

        # ===================================================================
        # BEAT 5: Summary Card & Result (12.2s)
        # ===================================================================
        mark("beat5_summary")
        cap5 = make_caption_pair("Một bước cập nhật: sai số giảm 99.9%!", "Chu trình huấn luyện cốt lõi của mọi mạng học sâu", CYAN_NEON)
        form5 = make_formula_pill("w_mới  =  w_cũ  −  η · (∂L / ∂w)", GOLD_NEON)

        card = RoundedRectangle(width=7.8, height=4.6, corner_radius=0.24,
                                fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        bullets = VGroup(
            Text("1. Lượt xuôi: tính ŷ và hàm mất mát L", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD),
            Text("2. Lượt ngược: nhân đạo hàm theo dây chuyền", font=FONT_SANS, font_size=24, color=ROSE_NEON, weight=BOLD),
            Text("3. Gradient Descent: bước ngược chiều ∇L", font=FONT_SANS, font_size=24, color=ORANGE_NEON, weight=BOLD),
            Text("Kết quả: L giảm 0.125 → 0.00011 sau 1 bước!", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.42)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_t(
            FadeOut(bowl_mob),
            ReplacementTransform(cap, cap5),
            ReplacementTransform(form, form5),
            FadeIn(card),
            LaggedStart(*[FadeIn(b, shift=RIGHT * 0.25) for b in bullets], lag_ratio=0.35),
            prog_val.animate.set_value(1.0),
            run_time=3.2,
        )
        wait_t(9.0)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/backprop_isometric_chain.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
