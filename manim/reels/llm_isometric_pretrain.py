"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining LLM Pretraining & BPE Tokenization.

Visualizes BPE subword merge steps, autoregressive Next-Token Prediction with
cross-entropy loss, parallel causal triangular masking, and a 3D isometric
vocabulary probability distribution pushed upward by the gradient (p - t).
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

# Exact softmax + cross-entropy gradient check: dL/dz = p - t
LOGITS_EX = np.array([1.0, 2.5, 0.5, -0.5])
PROBS_EX = np.exp(LOGITS_EX) / np.sum(np.exp(LOGITS_EX))
GRAD_EX = PROBS_EX - np.array([0.0, 1.0, 0.0, 0.0])
assert abs(np.sum(GRAD_EX)) < 1e-9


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


class LLMIsometricPretrain(Scene):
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

        rng = np.random.default_rng(211)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("LLM Pretraining & Tokenization", font=FONT_TITLE, font_size=34, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 54.0
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: BPE Subword Merge (12.0s) ──
        mark("beat1_bpe")
        cap = make_caption_pair(
            "BPE Tokenization: Gộp dần cặp ký tự phổ biến nhất",
            "Cân bằng từ điển vừa gọn (~100k token) vừa xử lý mọi từ hiếm",
            CYAN_NEON,
        )
        pill = make_pill("Văn bản  →  [ 'Trans', 'form', 'er', 's' ]  →  [ 8291, 678, 263, 82 ]", CYAN_NEON)
        p1 = ValueTracker(0.0)

        def _build_bpe():
            grp = VGroup()
            prog = p1.get_value()
            stages = [
                ("Bước 0 (Ký tự):", ["l", "e", "a", "r", "n", "i", "n", "g"], 2.05, SLATE_DIM, 0.0),
                ("Bước 1 (Gộp 'in'):", ["l", "e", "a", "r", "n", "in", "g"], 0.45, CYAN_NEON, 0.32),
                ("Bước 2 (Subword):", ["learn", "ing"], -1.15, EMERALD_NEON, 0.65),
            ]
            for title, toks, ry, col, th in stages:
                a = 1.0 if prog >= th else 0.16
                grp.add(Text(title, font=FONT_SANS, font_size=18, color=col, weight=BOLD, fill_opacity=a).move_to([0.0, ry + 0.58, 0.0]))
                n = len(toks)
                bw = min(1.8, 6.8 / n - 0.12)
                start_x = -((n - 1) * (bw + 0.12)) / 2.0
                for k, tok in enumerate(toks):
                    bx = start_x + k * (bw + 0.12)
                    box = RoundedRectangle(width=bw, height=0.68, corner_radius=0.12, fill_color=NAVY_CARD, fill_opacity=0.95 * a, stroke_color=col, stroke_width=2.0).move_to([bx, ry - 0.10, 0.0])
                    bt = Text(tok, font=FONT_MONO, font_size=19, color=WHITE_SOFT, weight=BOLD, fill_opacity=a).move_to(box.get_center())
                    grp.add(box, bt)

            note = make_pill("BPE tách từ mới thành mảnh quen thuộc → Không bao giờ bị OOV!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m1 = make_redraw(_build_bpe)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(10.8), run_time=10.0, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(12.0), run_time=0.6)

        # ── BEAT 2: Next-Token Prediction (10.4s) ──
        mark("beat2_ntp")
        cap = make_caption_pair(
            "Mục tiêu Tiền huấn luyện: Dự đoán Token kế tiếp",
            "Tối đa xác suất P(x_t | x_1, ..., x_{t-1}) bằng Cross-Entropy",
            EMERALD_NEON,
        )
        pill = make_pill("L = −(1/T) Σ_t log P_θ( x_t | x_{<t} )   (Next-Token Prediction)", EMERALD_NEON)
        p2 = ValueTracker(0.0)

        def _build_ntp():
            grp = VGroup()
            prog = p2.get_value()
            prefix = ["Trí", "tuệ", "nhân"]
            xs = [-2.55, -0.95, 0.65]
            for i, tok in enumerate(prefix):
                box = RoundedRectangle(width=1.4, height=0.95, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([xs[i], 1.55, 0.0])
                bt = Text(tok, font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD).move_to(box.get_center())
                grp.add(box, bt)

            # Target box
            tgt = RoundedRectangle(width=1.55, height=0.95, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=3.0).move_to([2.45, 1.55, 0.0])
            tgt_t = Text("tạo" if prog > 0.55 else "?", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD).move_to(tgt.get_center())
            grp.add(tgt, tgt_t, Arrow([1.38, 1.55, 0.0], [1.65, 1.55, 0.0], buff=0.04, color=GOLD_NEON, stroke_width=2.8))

            # Probability bars below
            cands = [("tạo", 0.78, EMERALD_NEON), ("dân", 0.12, SLATE_DIM), ("vật", 0.06, SLATE_DIM), ("loại", 0.04, SLATE_DIM)]
            for idx, (w, prob, col) in enumerate(cands):
                by = -0.15 - idx * 0.72
                bw = 4.6 * prob * min(1.0, prog * 1.6)
                grp.add(Text(w, font=FONT_SANS, font_size=19, color=col, weight=BOLD).move_to([-2.8, by, 0.0]))
                bar = Rectangle(width=max(0.06, bw), height=0.42, fill_color=col, fill_opacity=0.85, stroke_width=0).move_to([-2.0 + max(0.06, bw) / 2.0, by, 0.0])
                grp.add(bar, Text(f"{int(round(prob * 100))}%", font=FONT_MONO, font_size=17, color=col, weight=BOLD).move_to([-1.6 + bw, by, 0.0]))
            return grp

        m2 = make_redraw(_build_ntp)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(12.8), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(21.2), run_time=8.4, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(22.4), run_time=0.6)

        # ── BEAT 3: Parallel Causal Mask Matrix (9.4s) ──
        mark("beat3_causal")
        cap = make_caption_pair(
            "Mặt nạ Nhân quả: Huấn luyện song song cả nghìn vị trí",
            "Mỗi token chỉ nhìn quá khứ (tam giác dưới), cấm nhìn tương lai (−∞)",
            PURPLE_NEON,
        )
        pill = make_pill("Mask_ij = 0 nếu j ≤ i   |   Mask_ij = −∞ nếu j > i", PURPLE_NEON)
        p3 = ValueTracker(0.0)

        def _build_mask():
            grp = VGroup()
            prog = p3.get_value()
            N = 5
            cell = 0.88
            lit_rows = max(1, min(N, int(1 + prog * N)))
            for r in range(N):
                for c in range(N):
                    gx = -1.76 + c * cell
                    gy = 1.95 - r * cell
                    allowed = (c <= r)
                    is_lit = (r < lit_rows)
                    col = EMERALD_NEON if (allowed and is_lit) else (ROSE_NEON if (not allowed and is_lit) else SLATE_DIM)
                    sq = Square(side_length=cell - 0.08, fill_color=col, fill_opacity=0.25 if allowed else 0.10, stroke_color=col, stroke_width=2.0 if is_lit else 1.0).move_to([gx, gy, 0.0])
                    lbl = Text("✓" if allowed else "−∞", font=FONT_MONO, font_size=18, color=col, weight=BOLD).move_to(sq.get_center())
                    grp.add(sq, lbl)
            note = make_pill("1 lượt Forward = T ví dụ huấn luyện song song trên GPU!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m3 = make_redraw(_build_mask)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(23.2), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(30.6), run_time=7.4, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(31.8), run_time=0.6)

        # ── BEAT 4: 3D Isometric Vocabulary Probability Towers & (p - t) Gradient (11.4s) ──
        mark("beat4_3d_probs")
        cap = make_caption_pair(
            "Gradient ∂L/∂z = p − t trên Phân phối Từ điển 3D",
            "Đẩy cột xác suất token đúng lên 1 · Ép mọi token sai xuống 0",
            GOLD_NEON,
        )
        pill = make_pill("∂L / ∂z = softmax(z) − one_hot(y) = p − t", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_probs():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.58 + 0.25 * math.sin(prog * math.pi)
            elev = 0.44
            scale = 1.05
            cx, cy = 0.0, -0.85

            # 4x4 vocabulary grid of 3D isometric probability pillars
            for r in range(4):
                for c in range(4):
                    is_tgt = (r == 1 and c == 2)
                    x = (c - 1.5) * 1.0
                    y = (r - 1.5) * 1.0
                    h = (0.45 + 2.35 * prog) if is_tgt else (0.55 * (1.0 - 0.65 * prog) + 0.08 * ((r + c) % 3))
                    col = GOLD_NEON if is_tgt else CYAN_NEON
                    base = iso_project(x, y, 0.0, azim, elev, scale, cx, cy)
                    top = iso_project(x, y, h, azim, elev, scale, cx, cy)
                    grp.add(Line(base, top, color=col, stroke_width=14.0 if is_tgt else 8.0, stroke_opacity=0.90 if is_tgt else 0.45))
                    grp.add(Dot(top, radius=0.12 if is_tgt else 0.07, color=col))
                    if is_tgt:
                        grp.add(Text("p_đúng ↑", font=FONT_MONO, font_size=18, color=GOLD_NEON, weight=BOLD).move_to(top + np.array([0.0, 0.42, 0.0])))

            badge = make_pill("Công thức gradient siêu đẹp: chỉ cần lấy xác suất trừ nhãn!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_probs)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(32.6), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(42.0), run_time=9.4, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(43.2), run_time=0.6)

        # ── BEAT 5: Summary Card (10.8s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Quy luật Mở rộng: Từ đoán từ đến Trí tuệ Tổng quát",
            "Nền móng tiền huấn luyện của GPT, Gemini, Claude & Llama",
            CYAN_NEON,
        )
        pill = make_pill("BPE Token + Causal Mask + Next-Token Loss = Base LLM", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. BPE gộp ký tự phổ biến thành từ điển subword gọn nhẹ", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. Mục tiêu duy nhất: dự đoán xác suất token kế tiếp", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("3. Mặt nạ nhân quả mở khóa huấn luyện song song cực nhanh", font=FONT_SANS, font_size=21, color=PURPLE_NEON, weight=BOLD),
            Text("4. Gradient p − t tinh gọn trên hàng nghìn tỷ token văn bản", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(44.0), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(7.2)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "llm_isometric_pretrain.json").write_text(json.dumps(tl, indent=2) + "\n")
