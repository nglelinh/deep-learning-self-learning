"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining LSTM & Gate Mechanics.

Visualizes why vanilla RNNs forget long-range tokens, how LSTM separates an
additive cell-state conveyor belt C_t controlled by Forget (f_t), Input (i_t),
and Output (o_t) gates, and shows the 3D isometric additive gradient highway.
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

# Exact numerical check: f_t = 0.90, i_t = 0.80, c_tilde = 0.75, c_prev = 1.0
F_EX, I_EX, CT_EX, CPREV_EX = 0.90, 0.80, 0.75, 1.0
CNEXT_EX = F_EX * CPREV_EX + I_EX * CT_EX
assert abs(CNEXT_EX - 1.50) < 1e-9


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


class LSTMIsometricGates(Scene):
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

        # Starfield backdrop
        rng = np.random.default_rng(111)
        stars = VGroup()
        for _ in range(42):
            sx = float(rng.uniform(-4.3, 4.3))
            sy = float(rng.uniform(-7.6, 7.6))
            stars.add(Dot([sx, sy, 0.0], radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        # Persistent header + progress bar
        header = Text("LSTM & Cơ chế Ba Cổng", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 49.0
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Vanilla RNN forgets early tokens (8.5s) ──
        mark("beat1_rnn_forget")
        cap = make_caption_pair(
            "RNN thường: ký ức đầu câu nhanh chóng tắt lịm!",
            "Nhân dồn ma trận W_h & hàm tanh qua mỗi bước thời gian",
            ROSE_NEON,
        )
        pill = make_pill("h_t = tanh(W_h·h_{t-1} + W_x·x_t)  →  0.55^t → 0", ROSE_NEON)
        p1 = ValueTracker(0.0)

        def _build_rnn_decay():
            grp = VGroup()
            prog = p1.get_value()
            xs = [-3.0, -1.5, 0.0, 1.5, 3.0]
            vals = [1.00, 0.55, 0.30, 0.16, 0.09]
            labels = ["t=1", "t=2", "t=3", "t=4", "t=5"]
            n_show = max(1, min(5, int(1 + prog * 4.5)))
            for i in range(5):
                alpha = 1.0 if i < n_show else 0.18
                strength = vals[i]
                col = interpolate_color(ManimColor(SLATE_DIM), ManimColor(ROSE_NEON), strength)
                box = RoundedRectangle(
                    width=1.05, height=1.05, corner_radius=0.14,
                    fill_color=NAVY_CARD, fill_opacity=0.92 * alpha,
                    stroke_color=col, stroke_width=2.6 * alpha,
                ).move_to([xs[i], 1.15, 0.0])
                lbl = Text(labels[i], font=FONT_MONO, font_size=18, color=WHITE_SOFT, fill_opacity=alpha).move_to(box.get_center())
                grp.add(box, lbl)
                # Bar chart of surviving memory below
                bh = 2.6 * strength * (1.0 if i < n_show else 0.05)
                bar = Rectangle(
                    width=0.68, height=max(0.06, bh),
                    fill_color=col, fill_opacity=0.82 * alpha,
                    stroke_color=col, stroke_width=1.2,
                ).move_to([xs[i], -2.65 + max(0.06, bh) / 2.0, 0.0])
                pct = Text(f"{int(round(strength * 100))}%", font=FONT_MONO, font_size=17, color=col, fill_opacity=alpha).move_to([xs[i], -2.65 + bh + 0.30, 0.0])
                grp.add(bar, pct)
                if i < 4 and i + 1 < n_show:
                    arr = Arrow([xs[i] + 0.54, 1.15, 0.0], [xs[i + 1] - 0.54, 1.15, 0.0], buff=0.04, color=ROSE_NEON, stroke_width=2.4, max_tip_length_to_length_ratio=0.35)
                    grp.add(arr)
            base_line = Line([-3.65, -2.65, 0.0], [3.65, -2.65, 0.0], color=SLATE_DIM, stroke_width=1.8)
            sub_lbl = Text("Tín hiệu từ từ đầu câu còn sót lại", font=FONT_SANS, font_size=20, color=ROSE_NEON).move_to([0.0, -3.25, 0.0])
            grp.add(base_line, sub_lbl)
            return grp

        m1 = make_redraw(_build_rnn_decay)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(7.3), run_time=6.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(8.5), run_time=0.6)

        # ── BEAT 2: Cell State Conveyor Belt C_t (8.5s) ──
        mark("beat2_cell_conveyor")
        cap = make_caption_pair(
            "LSTM: tách riêng băng chuyền trạng thái ô C_t",
            "Ký ức dài hạn trôi thẳng qua phép nhân & cộng tuyến tính",
            EMERALD_NEON,
        )
        pill = make_pill("C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t   (băng chuyền cộng tính)", EMERALD_NEON)
        p2 = ValueTracker(0.0)

        def _build_conveyor():
            grp = VGroup()
            prog = p2.get_value()
            # Main cell block
            cell_bg = RoundedRectangle(
                width=7.4, height=5.0, corner_radius=0.30,
                fill_color=NAVY_CARD, fill_opacity=0.82,
                stroke_color=BLUE_NEON, stroke_width=2.2,
            ).move_to([0.0, 0.25, 0.0])
            grp.add(cell_bg)

            # Top conveyor rail C_{t-1} -> C_t
            rail_y = 1.95
            rail = Arrow([-3.45, rail_y, 0.0], [3.45, rail_y, 0.0], buff=0.0, color=EMERALD_NEON, stroke_width=6.0, max_tip_length_to_length_ratio=0.08)
            rail_glow = Line([-3.45, rail_y, 0.0], [3.20, rail_y, 0.0], color=EMERALD_NEON, stroke_width=13.0, stroke_opacity=0.22)
            c_in = Text("C_{t-1}", font=FONT_MONO, font_size=22, color=EMERALD_NEON, weight=BOLD).move_to([-3.0, rail_y + 0.50, 0.0])
            c_out = Text("C_t", font=FONT_MONO, font_size=22, color=EMERALD_NEON, weight=BOLD).move_to([3.0, rail_y + 0.50, 0.0])
            grp.add(rail_glow, rail, c_in, c_out)

            # Multiply and Add nodes on conveyor
            mul_c = Circle(radius=0.34, fill_color=NAVY_BG, fill_opacity=1.0, stroke_color=ORANGE_NEON, stroke_width=2.8).move_to([-1.2, rail_y, 0.0])
            mul_t = Text("×", font=FONT_MONO, font_size=28, color=ORANGE_NEON, weight=BOLD).move_to(mul_c.get_center())
            add_c = Circle(radius=0.34, fill_color=NAVY_BG, fill_opacity=1.0, stroke_color=CYAN_NEON, stroke_width=2.8).move_to([1.2, rail_y, 0.0])
            add_t = Text("+", font=FONT_MONO, font_size=28, color=CYAN_NEON, weight=BOLD).move_to(add_c.get_center())
            grp.add(mul_c, mul_t, add_c, add_t)

            # Moving memory packet glowing along the rail
            px = -3.1 + 6.1 * (prog % 1.0)
            pkt_glow = Dot([px, rail_y, 0.0], radius=0.28, color=GOLD_NEON, fill_opacity=0.28)
            pkt = Dot([px, rail_y, 0.0], radius=0.14, color=GOLD_NEON)
            grp.add(pkt_glow, pkt)

            # Hidden state bottom rail h_{t-1} -> h_t
            h_y = -1.45
            h_line = Line([-3.45, h_y, 0.0], [3.45, h_y, 0.0], color=PURPLE_NEON, stroke_width=3.0, stroke_opacity=0.85)
            h_in = Text("h_{t-1}, x_t", font=FONT_MONO, font_size=19, color=PURPLE_NEON, weight=BOLD).move_to([-2.4, h_y - 0.45, 0.0])
            h_out = Text("h_t", font=FONT_MONO, font_size=21, color=PURPLE_NEON, weight=BOLD).move_to([3.0, h_y - 0.45, 0.0])
            grp.add(h_line, h_in, h_out)

            # Vertical feed lines
            grp.add(Line([-1.2, h_y, 0.0], [-1.2, rail_y - 0.34, 0.0], color=ORANGE_NEON, stroke_width=2.2))
            grp.add(Line([1.2, h_y, 0.0], [1.2, rail_y - 0.34, 0.0], color=CYAN_NEON, stroke_width=2.2))

            tag = make_pill("Không có hàm tanh chặn trên đường C_t → ký ức bền vững!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(tag)
            return grp

        m2 = make_redraw(_build_conveyor)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(9.3), run_time=0.8)
        play_dt(p2.animate.set_value(2.0), prog_t.animate.set_value(15.8), run_time=6.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(17.0), run_time=0.6)

        # ── BEAT 3: Three Smart Gates (Forget, Input, Output) (12.6s) ──
        mark("beat3_three_gates")
        cap = make_caption_pair(
            "Ba cổng thông minh điều tiết dòng ký ức",
            "Cổng Quên f_t · Cổng Vào i_t · Cổng Ra o_t ∈ (0, 1)",
            CYAN_NEON,
        )
        pill = make_pill("f_t, i_t, o_t = σ(W·[h_{t-1}, x_t] + b)   |   h_t = o_t ⊙ tanh(C_t)", CYAN_NEON)
        p3 = ValueTracker(0.0)

        def _build_gates():
            grp = VGroup()
            prog = p3.get_value()
            # Active stage 0: Forget, 1: Input, 2: Output
            stage = 0 if prog < 0.34 else (1 if prog < 0.68 else 2)
            gates = [
                ("1. Cổng Quên (f_t)", "f_t = 0.90  →  Giữ 90% ký ức cũ", ORANGE_NEON, 0.90, 2.05),
                ("2. Cổng Vào (i_t)", "i_t = 0.80  →  Ghi thêm 0.80 × C̃_t", CYAN_NEON, 0.80, 0.05),
                ("3. Cổng Ra (o_t)", "o_t = 0.72  →  Xuất h_t = o_t ⊙ tanh(C_t)", PURPLE_NEON, 0.72, -1.95),
            ]
            for idx, (title, desc, col, val, gy) in enumerate(gates):
                is_act = (idx == stage)
                alpha = 1.0 if idx <= stage else 0.35
                sw = 3.2 if is_act else 1.8
                card = RoundedRectangle(
                    width=7.6, height=1.60, corner_radius=0.20,
                    fill_color=NAVY_CARD, fill_opacity=0.95 * alpha,
                    stroke_color=col, stroke_width=sw,
                ).move_to([0.0, gy, 0.0])
                t_hd = Text(title, font=FONT_SANS, font_size=22, color=col, weight=BOLD, fill_opacity=alpha).move_to([-1.65, gy + 0.36, 0.0])
                t_ds = Text(desc, font=FONT_MONO, font_size=17, color=WHITE_SOFT, fill_opacity=alpha).move_to([-0.25, gy - 0.30, 0.0])
                if t_ds.width > 6.8:
                    t_ds.scale_to_fit_width(6.8)
                # Valve openness bar on right
                vb_bg = RoundedRectangle(width=1.8, height=0.28, corner_radius=0.08, fill_color=SLATE_DIM, fill_opacity=0.28, stroke_width=0).move_to([2.55, gy + 0.36, 0.0])
                local_fill = val if idx < stage else (val * min(1.0, ((prog - idx * 0.33) / 0.25)) if is_act else 0.08)
                vb_w = max(0.08, 1.8 * max(0.0, min(1.0, local_fill)))
                vb_fg = RoundedRectangle(width=vb_w, height=0.28, corner_radius=0.08, fill_color=col, fill_opacity=0.90 * alpha, stroke_width=0).align_to(vb_bg, LEFT).set_y(gy + 0.36)
                grp.add(card, t_hd, t_ds, vb_bg, vb_fg)

            num_bar = make_pill(f"Ví dụ số: C_t = 0.90×1.0 + 0.80×0.75 = {CNEXT_EX:.2f}", GOLD_NEON, y=-3.65, width=7.6, height=0.72, font=FONT_MONO, font_size=19)
            grp.add(num_bar)
            return grp

        m3 = make_redraw(_build_gates)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(17.8), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(28.4), run_time=10.6, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(29.6), run_time=0.6)

        # ── BEAT 4: 3D Isometric Cell-State Gradient Highway (9.9s) ──
        mark("beat4_3d_highway")
        cap = make_caption_pair(
            "Đường cao tốc Gradient 3D Isometric qua C_t",
            "Đạo hàm chảy thẳng ngược hàng trăm bước nhờ cổng quên f_t ≈ 1",
            GOLD_NEON,
        )
        pill = make_pill("∂C_t / ∂C_{t-1} ≈ f_t   (khi f_t ≈ 1 → gradient giữ nguyên!)", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_lstm():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.58 + 0.26 * math.sin(prog * math.pi)
            elev = 0.44
            scale = 1.05
            cx, cy = 0.0, -0.35

            n_steps = 6
            xs = np.linspace(-2.5, 2.5, n_steps)
            top_pts = []
            bot_pts = []
            for i, xv in enumerate(xs):
                # Isometric vertical cell slice
                corners = [
                    iso_project(xv, -0.85, -1.0, azim, elev, scale, cx, cy),
                    iso_project(xv, 0.85, -1.0, azim, elev, scale, cx, cy),
                    iso_project(xv, 0.85, 1.0, azim, elev, scale, cx, cy),
                    iso_project(xv, -0.85, 1.0, azim, elev, scale, cx, cy),
                ]
                poly = Polygon(*corners, fill_color=BLUE_NEON, fill_opacity=0.22, stroke_color=CYAN_NEON, stroke_width=2.0)
                lbl = Text(f"t{i+1}", font=FONT_MONO, font_size=16, color=WHITE_SOFT).move_to(
                    iso_project(xv, 0.0, -1.42, azim, elev, scale, cx, cy)
                )
                grp.add(poly, lbl)
                top_pts.append(iso_project(xv, 0.0, 1.38, azim, elev, scale, cx, cy))
                bot_pts.append(iso_project(xv, 0.0, -0.25, azim, elev, scale, cx, cy))

            # Top C_t highway (bright emerald)
            for i in range(n_steps - 1):
                grp.add(Line(top_pts[i], top_pts[i + 1], color=EMERALD_NEON, stroke_width=5.0))
                grp.add(Line(top_pts[i], top_pts[i + 1], color=EMERALD_NEON, stroke_width=11.0, stroke_opacity=0.22))
                # Bottom h_t path (dim purple)
                grp.add(Line(bot_pts[i], bot_pts[i + 1], color=PURPLE_NEON, stroke_width=2.2, stroke_opacity=0.50))

            # Glowing backward gradient pulse flowing from t6 -> t1 along C_t
            pulse_s = 1.0 - (prog * 1.6 % 1.0)
            seg_f = pulse_s * (n_steps - 1)
            idx = min(n_steps - 2, int(seg_f))
            frac = seg_f - idx
            p_pos = top_pts[idx] * (1.0 - frac) + top_pts[idx + 1] * frac
            grp.add(Dot(p_pos, radius=0.26, color=GOLD_NEON, fill_opacity=0.32))
            grp.add(Dot(p_pos, radius=0.13, color=GOLD_NEON))
            grp.add(Text("← ∂L/∂C_t", font=FONT_MONO, font_size=18, color=GOLD_NEON, weight=BOLD).move_to(p_pos + np.array([0.0, 0.42, 0.0])))

            badge = make_pill("Băng chuyền C_t: Gradient xuyên chuỗi không suy hao!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_lstm)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(30.4), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(38.3), run_time=7.9, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(39.5), run_time=0.6)

        # ── BEAT 5: Summary Card (9.5s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Cột mốc vàng của mô hình hóa chuỗi dài",
            "Từ dịch máy, nhận dạng giọng nói đến phân tích chuỗi thời gian",
            CYAN_NEON,
        )
        pill = make_pill("C_t = f_t⊙C_{t-1} + i_t⊙C̃_t  |  h_t = o_t⊙tanh(C_t)", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Tách riêng trạng thái ô C_t khỏi trạng thái ẩn h_t", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("2. Ba cổng f_t, i_t, o_t học cách quên, ghi và xuất", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("3. Phép cập nhật cộng tính ngăn Gradient tắt lịm", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("4. Nền tảng của BiLSTM, GRU & Seq2Seq kinh điển", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(40.3), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(5.9)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "lstm_isometric_gates.json").write_text(json.dumps(tl, indent=2) + "\n")
