"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Positional Encoding in Transformers.

Computes exact Vaswani et al. sinusoidal encodings PE(pos, 2i) = sin(pos / 10000^(2i/d)),
PE(pos, 2i+1) = cos(pos / 10000^(2i/d)), builds a 3D isometric sinusoidal fingerprint
surface across positions and dimensions, and animates the 2D rotation-matrix shift property
R(omega * k) that enables relative-distance awareness (leading to RoPE).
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

# Exact sinusoidal Positional Encoding math
D_MODEL = 8
N_POS = 8
PE = np.zeros((N_POS, D_MODEL), dtype=np.float64)
FREQS = np.array([1.0 / (10000.0 ** (2 * i / D_MODEL)) for i in range(D_MODEL // 2)], dtype=np.float64)
for pos in range(N_POS):
    for i in range(D_MODEL // 2):
        PE[pos, 2 * i] = math.sin(pos * FREQS[i])
        PE[pos, 2 * i + 1] = math.cos(pos * FREQS[i])

# Verify exact rotation property: PE(pos+k) = R(omega*k) @ PE(pos)
k_test = 3
ang_test = k_test * FREQS[0]
R_test = np.array([[math.cos(ang_test), math.sin(ang_test)], [-math.sin(ang_test), math.cos(ang_test)]])
v0 = np.array([PE[2, 0], PE[2, 1]])
v_rot = R_test @ v0
assert np.allclose(v_rot, [PE[2 + k_test, 0], PE[2 + k_test, 1]], atol=1e-9)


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


class PosEncIsometricSinusoid(Scene):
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

        rng = np.random.default_rng(31)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=PURPLE_NEON, fill_opacity=rng.uniform(0.10, 0.25)))
        self.add(bg_dots)

        header = Text("Positional Encoding (Transformer)", font=FONT_TITLE, font_size=31, color=CYAN_NEON, weight=BOLD)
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

        # ===================================================================
        # BEAT 1: Hook — Permutation Invariance (11.3s)
        # ===================================================================
        mark("beat1_hook")
        cap = make_caption_pair("Self-Attention không biết thứ tự từ!", "Không có vị trí → hai câu đảo nghĩa giống hệt nhau", RED_NEON)
        form = make_formula_pill("X_input  =  Token Embedding  +  Positional Encoding", CYAN_NEON)

        swap_t = ValueTracker(0.0)  # 0..1

        def _build_swap():
            s = swap_t.get_value()
            grp = VGroup()
            # Row 1: Mèo đuổi chuột
            y1 = 1.65
            y2 = -1.15
            xs = [-2.55, 0.0, 2.55]
            w1 = ["Mèo", "đuổi", "chuột"]
            c1 = [GOLD_NEON, CYAN_NEON, ROSE_NEON]
            for i, (w, c) in enumerate(zip(w1, c1)):
                bx = RoundedRectangle(width=2.05, height=0.95, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=c, stroke_width=2.4).move_to([xs[i], y1, 0.0])
                tx = Text(w, font=FONT_SANS, font_size=26, color=c, weight=BOLD).move_to(bx.get_center())
                grp.add(bx, tx)

            # Row 2: swaps Mèo <-> chuột smoothly as s goes 0 -> 1
            x_meo = xs[0] * (1.0 - s) + xs[2] * s
            x_chuot = xs[2] * (1.0 - s) + xs[0] * s
            arc_y = 0.65 * math.sin(math.pi * s)
            row2_items = [
                ("Mèo", GOLD_NEON, x_meo, y2 + arc_y),
                ("đuổi", CYAN_NEON, xs[1], y2),
                ("chuột", ROSE_NEON, x_chuot, y2 - arc_y),
            ]
            for w, c, rx, ry in row2_items:
                bx = RoundedRectangle(width=2.05, height=0.95, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=c, stroke_width=2.4).move_to([rx, ry, 0.0])
                tx = Text(w, font=FONT_SANS, font_size=26, color=c, weight=BOLD).move_to(bx.get_center())
                grp.add(bx, tx)

            eq = Text("= Attention y hệt nhau! (nếu thiếu PE)", font=FONT_SANS, font_size=22, color=ROSE_NEON if s > 0.5 else SLATE_DIM, weight=BOLD)
            eq.move_to([0.0, -3.15, 0.0])
            grp.add(eq)
            if s > 0.5:
                grp.add(Text("≠ Nghĩa hoàn toàn trái ngược!", font=FONT_SANS, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.85, 0.0]))
            return grp

        swap_mob = make_redraw(_build_swap)
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(swap_mob), run_time=1.3)
        play_t(swap_t.animate.set_value(1.0), prog_val.animate.set_value(0.20), run_time=8.5, rate_func=smooth)
        wait_t(1.5)

        # ===================================================================
        # BEAT 2: Multi-Frequency Sine/Cosine Waves (11.7s)
        # ===================================================================
        mark("beat2_waves")
        cap2 = make_caption_pair("Sóng Sin / Cosin đa tần số như đồng hồ", "Chiều đầu quay nhanh (kim giây), chiều sau chậm (kim giờ)", CYAN_NEON)
        form2 = make_formula_pill("PE(pos, 2i) = sin(pos / 10000^(2i/d))", CYAN_NEON)

        scan_pos = ValueTracker(0.0)  # 0..7

        def _build_waves():
            sp = scan_pos.get_value()
            grp = VGroup()
            wave_ys = [2.45, 0.85, -0.75, -2.35]
            wave_cols = [CYAN_NEON, EMERALD_NEON, ORANGE_NEON, PURPLE_NEON]
            wave_lbls = ["i=0 (nhanh)", "i=1 (vừa)", "i=2 (chậm)", "i=3 (rất chậm)"]
            # Visual frequencies scaled clearly so all 4 waves show distinct periods over pos in [0, 7]
            vis_omegas = [1.85, 0.85, 0.38, 0.16]

            x_left, x_right = -3.15, 3.25
            for idx, (wy, col, lbl, om) in enumerate(zip(wave_ys, wave_cols, wave_lbls, vis_omegas)):
                grp.add(Line([x_left, wy, 0.0], [x_right, wy, 0.0], stroke_color=SLATE_DIM, stroke_width=1.2, stroke_opacity=0.4))
                pts = []
                for k in range(70):
                    p = 7.0 * k / 69.0
                    xv = x_left + (x_right - x_left) * (p / 7.0)
                    yv = wy + 0.50 * math.sin(om * p)
                    pts.append([xv, yv, 0.0])
                c = VMobject(stroke_color=col, stroke_width=3.0)
                c.set_points_smoothly(pts)
                grp.add(c)
                grp.add(Text(lbl, font=FONT_MONO, font_size=15, color=col, weight=BOLD).move_to([x_left + 0.95, wy + 0.66, 0.0]))
                # Dot at scan_pos
                sx = x_left + (x_right - x_left) * (sp / 7.0)
                sy = wy + 0.50 * math.sin(om * sp)
                grp.add(Dot([sx, sy, 0.0], radius=0.11, color=GOLD_NEON))

            # Vertical scan line
            sx = x_left + (x_right - x_left) * (sp / 7.0)
            grp.add(DashedLine([sx, -3.1, 0.0], [sx, 3.2, 0.0], color=GOLD_NEON, stroke_width=2.0, stroke_opacity=0.8))
            p_int = int(min(7, max(0, round(sp))))
            grp.add(Text(f"Vị trí pos = {p_int}", font=FONT_MONO, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.65, 0.0]))
            return grp

        waves_mob = make_redraw(_build_waves)
        play_t(
            FadeOut(swap_mob),
            ReplacementTransform(cap, cap2),
            ReplacementTransform(form, form2),
            FadeIn(waves_mob),
            run_time=1.0,
        )
        cap, form = cap2, form2
        play_t(scan_pos.animate.set_value(7.0), prog_val.animate.set_value(0.40), run_time=9.4, rate_func=linear)
        wait_t(1.3)

        # ===================================================================
        # BEAT 3: 3D Isometric Sinusoidal Fingerprint Matrix (10.4s)
        # ===================================================================
        mark("beat3_3d_matrix")
        cap3 = make_caption_pair("Ma trận vân tay vị trí 3D Isometric", "Mỗi hàng pos là một mã sóng duy nhất trong không gian", PURPLE_NEON)
        form3 = make_formula_pill("Mọi vị trí pos ∈ {0..T−1} có vector PE riêng biệt", PURPLE_NEON)

        mat_t = ValueTracker(0.0)  # 0..1

        def _build_3d_pe():
            m = mat_t.get_value()
            grp = VGroup()
            az = -0.68 + 0.42 * m
            el = 0.56
            sc = 1.02
            cx, cy = 0.0, -0.35
            active_pos = int(min(N_POS - 1, math.floor(m * N_POS)))

            # Draw 8x8 sinusoidal height pillars / ribbons in 3D isometric
            vis_omegas = [1.85, 1.85, 0.85, 0.85, 0.38, 0.38, 0.16, 0.16]
            for pos in range(N_POS):
                is_hi = (pos == active_pos)
                pts = []
                for d in range(D_MODEL):
                    val = math.sin(pos * vis_omegas[d]) if d % 2 == 0 else math.cos(pos * vis_omegas[d])
                    x3 = (d - 3.5) * 0.68
                    y3 = (pos - 3.5) * 0.68
                    z3 = val * 0.85
                    p_base = iso_project(x3, y3, 0.0, az, el, sc, cx, cy)
                    p_top = iso_project(x3, y3, z3, az, el, sc, cx, cy)
                    pts.append(p_top)
                    col = GOLD_NEON if is_hi else (CYAN_NEON if val >= 0 else ROSE_NEON)
                    op = 0.95 if is_hi else 0.45
                    grp.add(Line(p_base, p_top, stroke_color=col, stroke_width=4.2 if is_hi else 2.2, stroke_opacity=op))
                    grp.add(Dot(p_top, radius=0.075 if is_hi else 0.045, color=col, fill_opacity=op))
                ribbon = VMobject(stroke_color=GOLD_NEON if is_hi else BLUE_NEON, stroke_width=3.2 if is_hi else 1.4, stroke_opacity=0.95 if is_hi else 0.45)
                ribbon.set_points_smoothly(pts)
                grp.add(ribbon)

            p_pos = iso_project(-3.1, 2.8, 0.0, az, el, sc, cx, cy)
            p_dim = iso_project(3.0, -3.1, 0.0, az, el, sc, cx, cy)
            grp.add(Text("Vị trí pos", font=FONT_SANS, font_size=19, color=GOLD_NEON, weight=BOLD).move_to(p_pos))
            grp.add(Text("Chiều d", font=FONT_SANS, font_size=19, color=CYAN_NEON, weight=BOLD).move_to(p_dim))

            bd = RoundedRectangle(width=5.4, height=0.72, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=GOLD_NEON, stroke_width=1.8).move_to([0.0, 3.65, 0.0])
            bt = Text(f"Vân tay vị trí  pos = {active_pos}", font=FONT_MONO, font_size=21, color=GOLD_NEON, weight=BOLD).move_to(bd.get_center())
            grp.add(bd, bt)
            return grp

        mat_mob = make_redraw(_build_3d_pe)
        play_t(
            FadeOut(waves_mob),
            ReplacementTransform(cap, cap3),
            ReplacementTransform(form, form3),
            FadeIn(mat_mob),
            run_time=1.0,
        )
        cap, form = cap3, form3
        play_t(mat_t.animate.set_value(0.99), prog_val.animate.set_value(0.60), run_time=8.2, rate_func=linear)
        wait_t(1.2)

        # ===================================================================
        # BEAT 4: 2D Rotation Matrix & Relative Distance (12.6s)
        # ===================================================================
        mark("beat4_rotation")
        cap4 = make_caption_pair("Dịch k bước = Xoay góc cố định ω·k", "Attention đọc trực tiếp khoảng cách tương đối Δ = k", EMERALD_NEON)
        form4 = make_formula_pill("PE(pos + k)  =  R(ω · k) · PE(pos)", EMERALD_NEON)

        rot_k = ValueTracker(0.0)  # 0..3 steps

        def _build_rot():
            k = rot_k.get_value()
            grp = VGroup()
            center = np.array([0.0, 0.35, 0.0])
            rad = 2.35
            # Unit circle
            grp.add(Circle(radius=rad, stroke_color=BLUE_NEON, stroke_width=2.2, stroke_opacity=0.65).move_to(center))
            grp.add(Line(center + LEFT * 2.8, center + RIGHT * 2.8, stroke_color=SLATE_DIM, stroke_width=1.3, stroke_opacity=0.5))
            grp.add(Line(center + DOWN * 2.8, center + UP * 2.8, stroke_color=SLATE_DIM, stroke_width=1.3, stroke_opacity=0.5))
            grp.add(Text("cos", font=FONT_MONO, font_size=19, color=SLATE_DIM).move_to(center + RIGHT * 3.15))
            grp.add(Text("sin", font=FONT_MONO, font_size=19, color=SLATE_DIM).move_to(center + UP * 3.05))

            a0 = 0.45
            ak = a0 + k * 0.65
            p0 = center + rad * np.array([math.cos(a0), math.sin(a0), 0.0])
            pk = center + rad * np.array([math.cos(ak), math.sin(ak), 0.0])

            grp.add(Arrow(center, p0, buff=0.0, color=CYAN_NEON, stroke_width=3.6, max_tip_length_to_length_ratio=0.16))
            grp.add(Dot(p0, radius=0.11, color=CYAN_NEON))
            grp.add(Text("PE(pos)", font=FONT_MONO, font_size=19, color=CYAN_NEON, weight=BOLD).next_to(p0, RIGHT, buff=0.14))

            grp.add(Arrow(center, pk, buff=0.0, color=GOLD_NEON, stroke_width=4.0, max_tip_length_to_length_ratio=0.16))
            grp.add(Dot(pk, radius=0.12, color=GOLD_NEON))
            grp.add(Text(f"PE(pos+{k:.1f})", font=FONT_MONO, font_size=19, color=GOLD_NEON, weight=BOLD).next_to(pk, UP if math.sin(ak) > 0 else DOWN, buff=0.14))

            if k > 0.08:
                arc = Arc(radius=1.05, start_angle=a0, angle=ak - a0, color=EMERALD_NEON, stroke_width=3.4).move_arc_center_to(center)
                grp.add(arc)
                amid = 0.5 * (a0 + ak)
                grp.add(Text(f"ω·k", font=FONT_MONO, font_size=21, color=EMERALD_NEON, weight=BOLD).move_to(center + 1.48 * np.array([math.cos(amid), math.sin(amid), 0.0])))

            note = Text("Tích vô hướng chỉ phụ thuộc khoảng cách k!", font=FONT_SANS, font_size=22, color=EMERALD_NEON, weight=BOLD).move_to([0.0, -3.55, 0.0])
            grp.add(note)
            return grp

        rot_mob = make_redraw(_build_rot)
        play_t(
            FadeOut(mat_mob),
            ReplacementTransform(cap, cap4),
            ReplacementTransform(form, form4),
            FadeIn(rot_mob),
            run_time=1.0,
        )
        cap, form = cap4, form4
        play_t(rot_k.animate.set_value(3.0), prog_val.animate.set_value(0.80), run_time=10.2, rate_func=smooth)
        wait_t(1.4)

        # ===================================================================
        # BEAT 5: Summary — From Sinusoid to RoPE (12.0s)
        # ===================================================================
        mark("beat5_summary")
        cap5 = make_caption_pair("Từ Sinusoid cổ điển đến RoPE hiện đại", "Đưa trật tự chuỗi vào sức mạnh song song của Attention", GOLD_NEON)
        form5 = make_formula_pill("Sinusoid (cộng vào X)  →  RoPE (xoay trực tiếp Q, K)", GOLD_NEON)

        card = RoundedRectangle(width=7.8, height=4.6, corner_radius=0.24, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        bullets = VGroup(
            Text("1. Attention vốn bất biến với hoán vị từ", font=FONT_SANS, font_size=24, color=ROSE_NEON, weight=BOLD),
            Text("2. Sóng sin/cos đa tần số tạo vân tay duy nhất", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD),
            Text("3. Dịch k bước = xoay góc ω·k giữ khoảng cách", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD),
            Text("4. RoPE xoay thẳng Q, K — chuẩn mực của LLM", font=FONT_SANS, font_size=24, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.42)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_t(
            FadeOut(rot_mob),
            ReplacementTransform(cap, cap5),
            ReplacementTransform(form, form5),
            FadeIn(card),
            LaggedStart(*[FadeIn(b, shift=RIGHT * 0.25) for b in bullets], lag_ratio=0.35),
            prog_val.animate.set_value(1.0),
            run_time=3.0,
        )
        wait_t(9.0)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/posenc_isometric_sinusoid.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
