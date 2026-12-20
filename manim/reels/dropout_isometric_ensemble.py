"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Dropout & Regularization.

Shows overfitting vs generalization, Bernoulli random neuron masking (p=0.5),
Inverted Dropout scaling by 1/(1-p) to preserve expected activation E[y],
and a 3D isometric stack of sampled subnetworks illustrating the 2^N weight-sharing
ensemble interpretation. Ghost-free redraws and Unicode-only Text (no LaTeX).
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

# Exact Inverted Dropout expectation check
H_RAW = np.array([0.8, 1.2, 0.6, 1.4], dtype=np.float64)
P_DROP = 0.5
MASK = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
H_INV = H_RAW * MASK / (1.0 - P_DROP)
assert abs(float(np.mean(H_RAW)) - 1.0) < 1e-9
assert abs(float(np.sum(H_INV)) - 2.8) < 1e-9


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


class DropoutIsometricEnsemble(Scene):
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

        rng = np.random.default_rng(91)
        bg_dots = VGroup()
        for _ in range(34):
            p = [rng.uniform(-4.3, 4.3), rng.uniform(-7.4, 7.4), 0.0]
            bg_dots.add(Dot(p, radius=rng.uniform(0.015, 0.032), color=PURPLE_NEON, fill_opacity=rng.uniform(0.10, 0.24)))
        self.add(bg_dots)

        header = Text("Dropout & Regularization", font=FONT_TITLE, font_size=33, color=CYAN_NEON, weight=BOLD)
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

        # BEAT 1: Overfitting curve (Train vs Val Loss) (9.0s)
        mark("beat1_overfit")
        cap = make_caption_pair("Mạng lớn dễ học vẹt (Overfitting)!", "Lỗi Train giảm sâu nhưng lỗi Validation lại tăng ngược", RED_NEON)
        form = make_formula_pill("Hiện tượng đồng thích nghi (Co-adaptation) giữa các neuron", ROSE_NEON)

        p1 = ValueTracker(0.0)

        def _build_overfit():
            s = p1.get_value()
            grp = VGroup()
            ox, oy = -3.1, -2.2
            w, h = 6.2, 4.6
            grp.add(Line([ox, oy, 0.0], [ox + w, oy, 0.0], stroke_color=WHITE_SOFT, stroke_width=2.0, stroke_opacity=0.6))
            grp.add(Line([ox, oy, 0.0], [ox, oy + h, 0.0], stroke_color=WHITE_SOFT, stroke_width=2.0, stroke_opacity=0.6))
            grp.add(Text("Epoch →", font=FONT_SANS, font_size=18, color=SLATE_DIM).move_to([0.0, oy - 0.45, 0.0]))
            grp.add(Text("Loss", font=FONT_SANS, font_size=18, color=SLATE_DIM).move_to([ox + 0.45, oy + h + 0.25, 0.0]))

            n_pts = max(2, int(round(2 + 40 * s)))
            xs = np.linspace(0.0, 1.0, 42)[:n_pts]
            pts_tr = [[ox + x * w, oy + h * (0.08 + 0.80 * math.exp(-3.5 * x)), 0.0] for x in xs]
            pts_va = [[ox + x * w, oy + h * (0.28 + 0.62 * math.exp(-4.0 * x) + 0.55 * max(0.0, x - 0.38) ** 1.6), 0.0] for x in xs]

            ctr = VMobject(stroke_color=CYAN_NEON, stroke_width=3.6)
            ctr.set_points_smoothly(pts_tr)
            cva = VMobject(stroke_color=RED_NEON, stroke_width=3.6)
            cva.set_points_smoothly(pts_va)
            grp.add(ctr, cva)

            grp.add(Text("Val Loss (tăng ngược!)", font=FONT_SANS, font_size=20, color=ROSE_NEON, weight=BOLD).move_to([1.3, oy + h * 0.72, 0.0]))
            grp.add(Text("Train Loss (học vẹt)", font=FONT_SANS, font_size=20, color=CYAN_NEON, weight=BOLD).move_to([1.3, oy + h * 0.22, 0.0]))
            return grp

        m1 = make_redraw(_build_overfit)
        play_t(FadeIn(cap, shift=DOWN * 0.2), FadeIn(form, shift=UP * 0.2), FadeIn(m1), run_time=1.2)
        play_t(p1.animate.set_value(1.0), prog_val.animate.set_value(0.18), run_time=6.6, rate_func=smooth)
        wait_t(1.2)

        # BEAT 2: Random Bernoulli Masking (8.5s)
        mark("beat2_mask")
        cap2 = make_caption_pair("Dropout: tắt ngẫu nhiên p% neuron mỗi bước", "Mặt nạ m ~ Bernoulli(1 − p) ép mọi neuron tự lập", ORANGE_NEON)
        form2 = make_formula_pill("h̃ = m ⊙ h     với  m_i ~ Bernoulli(1 − p)", ORANGE_NEON)

        masks = [
            [1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0],
            [1, 1, 0, 1, 0],
            [0, 1, 0, 1, 1],
        ]
        step_t = ValueTracker(0.0)

        def _build_mask_net():
            idx = int(min(len(masks) - 1, math.floor(step_t.get_value())))
            msk = masks[idx]
            grp = VGroup()
            xs = [-2.8, 0.0, 2.8]
            ys_in = [-1.6, 0.0, 1.6]
            ys_h = [-2.4, -1.2, 0.0, 1.2, 2.4]
            ys_out = [-1.0, 1.0]

            # Edges
            for yi in ys_in:
                for hi, yh in enumerate(ys_h):
                    alive = msk[hi] == 1
                    grp.add(Line([xs[0], yi, 0.0], [xs[1], yh, 0.0], stroke_color=CYAN_NEON if alive else SLATE_DIM,
                                 stroke_width=2.2 if alive else 0.9, stroke_opacity=0.65 if alive else 0.14))
            for hi, yh in enumerate(ys_h):
                alive = msk[hi] == 1
                for yo in ys_out:
                    grp.add(Line([xs[1], yh, 0.0], [xs[2], yo, 0.0], stroke_color=EMERALD_NEON if alive else SLATE_DIM,
                                 stroke_width=2.2 if alive else 0.9, stroke_opacity=0.65 if alive else 0.14))

            # Nodes
            for yi in ys_in:
                grp.add(Circle(radius=0.30, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=BLUE_NEON, stroke_width=2.4).move_to([xs[0], yi, 0.0]))
            for hi, yh in enumerate(ys_h):
                alive = msk[hi] == 1
                c = Circle(radius=0.34, fill_color=NAVY_CARD, fill_opacity=0.96, stroke_color=GOLD_NEON if alive else RED_NEON, stroke_width=2.8 if alive else 1.8).move_to([xs[1], yh, 0.0])
                grp.add(c)
                if not alive:
                    x1 = Line([xs[1] - 0.22, yh - 0.22, 0.0], [xs[1] + 0.22, yh + 0.22, 0.0], stroke_color=RED_NEON, stroke_width=3.2)
                    x2 = Line([xs[1] - 0.22, yh + 0.22, 0.0], [xs[1] + 0.22, yh - 0.22, 0.0], stroke_color=RED_NEON, stroke_width=3.2)
                    grp.add(x1, x2)
            for yo in ys_out:
                grp.add(Circle(radius=0.30, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.4).move_to([xs[2], yo, 0.0]))

            grp.add(Text(f"Bước huấn luyện #{idx + 1}  (tắt ngẫu nhiên p = 50%)", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.55, 0.0]))
            return grp

        m2 = make_redraw(_build_mask_net)
        play_t(FadeOut(m1), ReplacementTransform(cap, cap2), ReplacementTransform(form, form2), FadeIn(m2), run_time=1.0)
        cap, form = cap2, form2
        play_t(step_t.animate.set_value(3.95), prog_val.animate.set_value(0.38), run_time=6.4, rate_func=linear)
        wait_t(1.1)

        # BEAT 3: Inverted Dropout Scaling 1/(1-p) (11.4s)
        mark("beat3_inverted")
        cap3 = make_caption_pair("Inverted Dropout: chia cho (1 − p) lúc train", "Giữ nguyên kỳ vọng E[h̃] = h để lúc suy luận không phải sửa!", EMERALD_NEON)
        form3 = make_formula_pill("h̃ = (m ⊙ h) / (1 − p)   →   E[h̃] = h", EMERALD_NEON)

        sc_t = ValueTracker(0.0)  # 0..1

        def _build_inverted():
            s = sc_t.get_value()
            grp = VGroup()
            xs = [-2.4, -0.8, 0.8, 2.4]
            ay = -1.65
            grp.add(Line([-3.4, ay, 0.0], [3.4, ay, 0.0], stroke_color=WHITE_SOFT, stroke_width=2.0, stroke_opacity=0.6))
            for i, (bx, raw_v, mk) in enumerate(zip(xs, H_RAW, MASK)):
                if mk == 0:
                    val = raw_v * (1.0 - min(1.0, s * 2.0))
                    col = RED_NEON
                else:
                    boost = 1.0 + max(0.0, (s - 0.4) / 0.6) * 1.0  # scales x2 for p=0.5
                    val = raw_v * boost
                    col = EMERALD_NEON if s > 0.4 else CYAN_NEON
                bh = max(0.06, val * 1.45)
                r = Rectangle(width=0.95, height=bh, fill_color=col, fill_opacity=0.82, stroke_color=WHITE_SOFT, stroke_width=1.4).move_to([bx, ay + bh * 0.5, 0.0])
                grp.add(r)
                vt = Text(f"{val:.1f}", font=FONT_MONO, font_size=20, color=WHITE_SOFT, weight=BOLD).move_to([bx, ay + bh + 0.30, 0.0])
                grp.add(vt)
            cur_sum = float(np.sum([H_RAW[i] * (1.0 - min(1.0, s * 2.0)) if MASK[i] == 0 else H_RAW[i] * (1.0 + max(0.0, (s - 0.4) / 0.6)) for i in range(4)]))
            bd = RoundedRectangle(width=7.8, height=0.80, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.0).move_to([0.0, 3.35, 0.0])
            bt = Text(f"Tổng kích hoạt ≈ {cur_sum:.1f}   (nhân 1/(1−p) = ×2)", font=FONT_MONO, font_size=19, color=GOLD_NEON, weight=BOLD)
            if bt.width > 7.2: bt.scale_to_fit_width(7.2)
            bt.move_to(bd.get_center())
            grp.add(bd, bt)
            grp.add(Text("Khi suy luận (Eval): bật 100% neuron, giữ nguyên trọng số!", font=FONT_SANS, font_size=20, color=CYAN_NEON, weight=BOLD).move_to([0.0, -3.25, 0.0]))
            return grp

        m3 = make_redraw(_build_inverted)
        play_t(FadeOut(m2), ReplacementTransform(cap, cap3), ReplacementTransform(form, form3), FadeIn(m3), run_time=1.0)
        cap, form = cap3, form3
        play_t(sc_t.animate.set_value(1.0), prog_val.animate.set_value(0.60), run_time=9.0, rate_func=smooth)
        wait_t(1.4)

        # BEAT 4: 3D Isometric 2^N Subnetwork Ensemble (11.5s)
        mark("beat4_3d_ensemble")
        cap4 = make_caption_pair("Tổ hợp hội đồng 2^N mạng con 3D Isometric", "Mỗi bước huấn luyện 1 mạng con, chia sẻ chung bộ trọng số", PURPLE_NEON)
        form4 = make_formula_pill("Dropout ≈ Trung bình tổ hợp 2^N mạng con cùng trọng số", PURPLE_NEON)

        ens_t = ValueTracker(0.0)

        def _build_3d_ens():
            s = ens_t.get_value()
            grp = VGroup()
            az = -0.62 + 0.25 * s
            el = 0.52
            sc = 1.05
            cx, cy = 0.0, -0.35
            n_planes = 5
            zs = np.linspace(-2.0, 2.0, n_planes)
            hi_p = int(min(n_planes - 1, math.floor(s * n_planes)))
            plane_masks = [
                [1, 0, 1, 1],
                [0, 1, 1, 0],
                [1, 1, 0, 1],
                [0, 1, 0, 1],
                [1, 0, 1, 0],
            ]

            for pi, z0 in enumerate(zs):
                is_hi = (pi == hi_p)
                c1 = iso_project(-2.2, -1.1, z0, az, el, sc, cx, cy)
                c2 = iso_project(2.2, -1.1, z0, az, el, sc, cx, cy)
                c3 = iso_project(2.2, 1.1, z0, az, el, sc, cx, cy)
                c4 = iso_project(-2.2, 1.1, z0, az, el, sc, cx, cy)
                grp.add(Polygon(c1, c2, c3, c4, fill_color=PURPLE_NEON if is_hi else NAVY_CARD,
                                fill_opacity=0.28 if is_hi else 0.14,
                                stroke_color=GOLD_NEON if is_hi else BLUE_NEON, stroke_width=2.2 if is_hi else 1.1))
                pm = plane_masks[pi]
                for ni, x_n in enumerate([-1.35, -0.45, 0.45, 1.35]):
                    pt = iso_project(x_n, 0.0, z0, az, el, sc, cx, cy)
                    alive = pm[ni] == 1
                    col = CYAN_NEON if (alive and is_hi) else (EMERALD_NEON if alive else RED_NEON)
                    grp.add(Dot(pt, radius=0.11 if is_hi else 0.07, color=col, fill_opacity=0.95 if is_hi else 0.45))

            bd = RoundedRectangle(width=6.2, height=0.72, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=1.8).move_to([0.0, 3.65, 0.0])
            bt = Text(f"Mạng con #{hi_p + 1} trong số 2^N tổ hợp", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD).move_to(bd.get_center())
            grp.add(bd, bt)
            return grp

        m4 = make_redraw(_build_3d_ens)
        play_t(FadeOut(m3), ReplacementTransform(cap, cap4), ReplacementTransform(form, form4), FadeIn(m4), run_time=1.0)
        cap, form = cap4, form4
        play_t(ens_t.animate.set_value(0.99), prog_val.animate.set_value(0.82), run_time=9.2, rate_func=linear)
        wait_t(1.3)

        # BEAT 5: Summary (8.4s)
        mark("beat5_summary")
        cap5 = make_caption_pair("Vũ khí chống học vẹt gọn mà hiệu quả", "Mỗi neuron tự lập → tổng quát hóa vượt trội", GOLD_NEON)
        form5 = make_formula_pill("Train: tắt p% & chia (1−p)  |  Eval: bật 100%", CYAN_NEON)

        card = RoundedRectangle(width=7.8, height=4.3, corner_radius=0.24, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        bullets = VGroup(
            Text("1. Phá vỡ sự dựa dẫm chéo (Co-adaptation)", font=FONT_SANS, font_size=24, color=ORANGE_NEON, weight=BOLD),
            Text("2. Inverted Dropout giữ nguyên kỳ vọng E[h̃]", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD),
            Text("3. Xấp xỉ tổ hợp 2^N mạng con chia sẻ trọng số", font=FONT_SANS, font_size=24, color=PURPLE_NEON, weight=BOLD),
            Text("4. Rất mạnh cho tầng FC / Attention (p = 0.1–0.5)", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD),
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
        wait_t(5.9)

        tl["end"] = round(t_clock[0], 3)
        out_json = Path("manim/reels/timelines/dropout_isometric_ensemble.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(tl, indent=2), encoding="utf-8")
