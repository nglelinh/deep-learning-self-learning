"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Word Embeddings (Word2Vec).

Contrasts sparse orthogonal one-hot vectors against dense distributional
embeddings, animates Skip-Gram center-to-context prediction, and visualizes
the 3D isometric semantic parallelogram: King - Man + Woman = Queen.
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

# Exact vector analogy sanity check: King - Man + Woman = Queen
V_MAN = np.array([-1.2, -0.7, -0.6])
V_WOMAN = np.array([1.2, -0.7, -0.6])
V_KING = np.array([-1.2, 0.9, 1.0])
V_QUEEN = V_KING - V_MAN + V_WOMAN
assert np.allclose(V_QUEEN, np.array([1.2, 0.9, 1.0]))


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


class WordEmbIsometricVector(Scene):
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

        rng = np.random.default_rng(151)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Word Embeddings & Word2Vec", font=FONT_TITLE, font_size=36, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 47.2
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: One-hot sparsity & orthogonality (9.9s) ──
        mark("beat1_onehot")
        cap = make_caption_pair(
            "One-hot: vector thưa khổng lồ & vô nghĩa hình học!",
            "Mọi cặp từ đều vuông góc nhau: cos(Mèo, Cún) = 0",
            ROSE_NEON,
        )
        pill = make_pill("e_mèo · e_cún = 0   (không hề biết Mèo gần Cún!)", ROSE_NEON)
        p1 = ValueTracker(0.0)

        def _build_onehot():
            grp = VGroup()
            prog = p1.get_value()
            rows = [
                ("Mèo", [1, 0, 0, 0, 0, 0], CYAN_NEON, 1.95),
                ("Cún", [0, 1, 0, 0, 0, 0], EMERALD_NEON, 0.45),
                ("Xe",  [0, 0, 0, 0, 1, 0], ORANGE_NEON, -1.05),
            ]
            for r_idx, (word, bits, col, ry) in enumerate(rows):
                alpha = 1.0 if prog >= r_idx * 0.25 else 0.15
                grp.add(Text(word, font=FONT_SANS, font_size=22, color=col, weight=BOLD, fill_opacity=alpha).move_to([-3.2, ry, 0.0]))
                for k, b in enumerate(bits):
                    bx = -1.75 + k * 0.92
                    box = RoundedRectangle(
                        width=0.72, height=0.72, corner_radius=0.10,
                        fill_color=col if b == 1 else NAVY_CARD,
                        fill_opacity=(0.35 if b == 1 else 0.90) * alpha,
                        stroke_color=col if b == 1 else SLATE_DIM,
                        stroke_width=2.4 if b == 1 else 1.2,
                    ).move_to([bx, ry, 0.0])
                    bt = Text(str(b), font=FONT_MONO, font_size=20, color=WHITE_SOFT if b == 1 else SLATE_DIM, weight=BOLD, fill_opacity=alpha).move_to(box.get_center())
                    grp.add(box, bt)
            note = make_pill("Từ điển V = 50.000 từ → 49.999 số 0 lãng phí!", ROSE_NEON, y=-2.85, width=7.5, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m1 = make_redraw(_build_onehot)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(8.7), run_time=7.9, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(9.9), run_time=0.6)

        # ── BEAT 2: Distributional Hypothesis Clustering (8.7s) ──
        mark("beat2_distributional")
        cap = make_caption_pair(
            "Word Embeddings: nén từ vào không gian liên tục ℝ^d",
            "Các từ chung ngữ cảnh tự động tụ về cùng một cụm!",
            EMERALD_NEON,
        )
        pill = make_pill("e_w ∈ ℝ^d  (d = 300 ≪ V)   |   cos(Mèo, Cún) ≈ 0.86", EMERALD_NEON)
        p2 = ValueTracker(0.0)

        def _build_clusters():
            grp = VGroup()
            prog = p2.get_value()
            plane = RoundedRectangle(width=7.4, height=4.6, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.88, stroke_color=BLUE_NEON, stroke_width=1.8).move_to([0.0, 0.25, 0.0])
            grp.add(plane)

            words = [
                ("Mèo",  (-2.5,  1.8), (-2.1,  1.35), CYAN_NEON),
                ("Cún",  ( 2.4, -1.2), (-1.4,  0.65), CYAN_NEON),
                ("Hổ",   (-0.5, -1.5), (-2.5,  0.30), CYAN_NEON),
                ("Vua",  (-2.2, -1.3), ( 1.8,  1.45), GOLD_NEON),
                ("Hoàng hậu", (0.2, 1.7), (2.2, 0.55), GOLD_NEON),
                ("Ô tô", ( 2.5,  1.6), ( 0.2, -1.25), ORANGE_NEON),
                ("Tàu",  (-1.8,  0.2), (-0.8, -1.45), ORANGE_NEON),
            ]
            for name, p0, p1_pt, col in words:
                x = p0[0] * (1.0 - prog) + p1_pt[0] * prog
                y = p0[1] * (1.0 - prog) + p1_pt[1] * prog
                grp.add(Dot([x, y, 0.0], radius=0.14, color=col))
                grp.add(Text(name, font=FONT_SANS, font_size=18, color=col, weight=BOLD).move_to([x, y - 0.34, 0.0]))

            note = make_pill("Nguyên lý phân bố: Ngữ cảnh giống nhau → Vector gần nhau!", EMERALD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m2 = make_redraw(_build_clusters)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(10.7), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(17.4), run_time=6.7, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(18.6), run_time=0.6)

        # ── BEAT 3: Word2Vec Skip-Gram Sliding Window (9.6s) ──
        mark("beat3_skipgram")
        cap = make_caption_pair(
            "Skip-Gram: dùng từ trung tâm đoán từ xung quanh",
            "Tối đa hóa xác suất P(từ ngữ cảnh | từ trung tâm)",
            CYAN_NEON,
        )
        pill = make_pill("P(w_o | w_c) = exp(u_o^T v_c) / Σ_k exp(u_k^T v_c)", CYAN_NEON)
        p3 = ValueTracker(0.0)

        def _build_sg():
            grp = VGroup()
            prog = p3.get_value()
            tokens = ["Chú", "mèo", "nhỏ", "ngủ", "ngon"]
            xs = [-2.9, -1.45, 0.0, 1.45, 2.9]
            center_idx = 2  # "nhỏ"
            for i, tok in enumerate(tokens):
                is_c = (i == center_idx)
                is_ctx = (abs(i - center_idx) in [1, 2])
                col = GOLD_NEON if is_c else (CYAN_NEON if is_ctx else SLATE_DIM)
                box = RoundedRectangle(width=1.22, height=0.95, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=3.0 if is_c else 2.0).move_to([xs[i], 1.35, 0.0])
                bt = Text(tok, font=FONT_SANS, font_size=21, color=col, weight=BOLD).move_to(box.get_center())
                grp.add(box, bt)

            # Curved prediction arcs from center token -> context tokens
            ctx_list = [1, 3, 0, 4]
            n_arcs = max(1, min(4, int(1 + prog * 3.8)))
            for k in range(n_arcs):
                ti = ctx_list[k]
                arc = CurvedArrow([xs[center_idx], 0.82, 0.0], [xs[ti], 0.82, 0.0], angle=-0.55 if ti < center_idx else 0.55, color=EMERALD_NEON, stroke_width=2.6)
                grp.add(arc)

            info = make_pill("Cửa sổ ngữ cảnh m = 2: kéo u_o lại gần v_c mỗi bước SGD!", GOLD_NEON, y=-2.55, width=7.6, height=0.74, font=FONT_SANS, font_size=19)
            grp.add(info)
            return grp

        m3 = make_redraw(_build_sg)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(19.4), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(27.0), run_time=7.6, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(28.2), run_time=0.6)

        # ── BEAT 4: 3D Isometric Semantic Analogy (King - Man + Woman = Queen) (9.8s) ──
        mark("beat4_3d_analogy")
        cap = make_caption_pair(
            "Đại số Ngữ nghĩa trong Không gian 3D Isometric",
            "Vua − Nam + Nữ ≈ Hoàng hậu (vector giới tính song song!)",
            GOLD_NEON,
        )
        pill = make_pill("v(Vua) − v(Nam) + v(Nữ)  ≈  v(Hoàng hậu)", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_analogy():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.58 + 0.42 * math.sin(prog * math.pi)
            elev = 0.42
            scale = 1.45
            cx, cy = 0.0, -0.35

            # 3D reference axes
            origin = iso_project(0, 0, 0, azim, elev, scale, cx, cy)
            for vec, col in [((1.8, 0, 0), SLATE_DIM), ((0, 1.8, 0), SLATE_DIM), ((0, 0, 1.8), SLATE_DIM)]:
                end = iso_project(*vec, azim, elev, scale, cx, cy)
                grp.add(Line(origin, end, color=col, stroke_width=1.4, stroke_opacity=0.45))

            p_man = iso_project(*V_MAN, azim, elev, scale, cx, cy)
            p_wom = iso_project(*V_WOMAN, azim, elev, scale, cx, cy)
            p_kng = iso_project(*V_KING, azim, elev, scale, cx, cy)
            p_qnn = iso_project(*V_QUEEN, azim, elev, scale, cx, cy)

            # Parallelogram edges
            grp.add(Arrow(p_man, p_wom, buff=0.14, color=PURPLE_NEON, stroke_width=3.2))
            grp.add(DashedLine(p_man, p_kng, color=CYAN_NEON, stroke_width=2.0, stroke_opacity=0.65))
            grp.add(DashedLine(p_wom, p_qnn, color=CYAN_NEON, stroke_width=2.0, stroke_opacity=0.65))

            # Animated gender shift arrow from King -> Queen
            s = min(1.0, prog * 1.35)
            cur_end = p_kng * (1.0 - s) + p_qnn * s
            if s > 0.05:
                grp.add(Arrow(p_kng, cur_end, buff=0.10, color=GOLD_NEON, stroke_width=4.0))

            for pt, name, col, off in [
                (p_man, "Nam", CYAN_NEON, np.array([-0.55, -0.35, 0.0])),
                (p_wom, "Nữ", PURPLE_NEON, np.array([0.50, -0.35, 0.0])),
                (p_kng, "Vua", EMERALD_NEON, np.array([-0.55, 0.35, 0.0])),
                (p_qnn, "Hoàng hậu", GOLD_NEON, np.array([0.15, 0.42, 0.0])),
            ]:
                grp.add(Dot(pt, radius=0.15, color=col))
                grp.add(Text(name, font=FONT_SANS, font_size=19, color=col, weight=BOLD).move_to(pt + off))

            badge = make_pill("Hướng song song mã hóa trực tiếp khái niệm ngữ nghĩa!", GOLD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_analogy)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(29.0), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(36.8), run_time=7.8, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(38.0), run_time=0.6)

        # ── BEAT 5: Summary Card (9.2s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Biến ngôn ngữ tự nhiên thành Đại số Tuyến tính",
            "Tầng nhập liệu bắt buộc của Word2Vec, GloVe, BERT & mọi LLM",
            CYAN_NEON,
        )
        pill = make_pill("Embedding Matrix E ∈ ℝ^{V × d}: Từ vựng → Không gian nghĩa", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Thay vector one-hot thưa bằng vector dày đặc ℝ^d", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. Từ chung ngữ cảnh hội tụ gần nhau theo cosin", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("3. Skip-Gram học không cần nhãn từ kho văn bản lớn", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("4. Phép cộng trừ vector biểu diễn quan hệ ngữ nghĩa", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(38.8), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.65), run_time=0.65)
        wait_dt(5.8)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "wordemb_isometric_vector.json").write_text(json.dumps(tl, indent=2) + "\n")
