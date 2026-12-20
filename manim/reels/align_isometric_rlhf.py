"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining LLM Alignment (SFT, RLHF & DPO).

Visualizes why base LLMs need post-training, the 3-stage pipeline (Pretrain ->
SFT -> Preference Optimization), RLHF Reward Model + PPO with KL penalty, and
a 3D isometric DPO log-ratio surface lifting chosen responses over rejected ones.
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

# Exact DPO Bradley-Terry loss check: beta=0.1, margin=+2.0 => -log(sigmoid(0.2))
DPO_MARGIN = 0.1 * 2.0
DPO_LOSS_EX = -math.log(1.0 / (1.0 + math.exp(-DPO_MARGIN)))
assert 0.59 < DPO_LOSS_EX < 0.61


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


class AlignIsometricRLHF(Scene):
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

        rng = np.random.default_rng(221)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Căn Chỉnh LLM: SFT, RLHF & DPO", font=FONT_TITLE, font_size=33, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 56.0
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Base LLM vs Aligned Assistant (9.7s) ──
        mark("beat1_base_llm")
        cap = make_caption_pair(
            "Base LLM: Giỏi nối chữ nhưng chưa biết làm trợ lý!",
            "Hỏi 1 câu → Nó tự viết tiếp thêm loạt câu hỏi thay vì trả lời",
            ROSE_NEON,
        )
        pill = make_pill("Pretrain = Tri thức rộng  |  Alignment = Hữu ích & An toàn", ROSE_NEON)
        p1 = ValueTracker(0.0)

        def _build_base():
            grp = VGroup()
            prog = p1.get_value()
            c1 = RoundedRectangle(width=7.5, height=1.85, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.5).move_to([0.0, 1.55, 0.0])
            c1_h = Text("Base Model (Chưa căn chỉnh)", font=FONT_SANS, font_size=21, color=ROSE_NEON, weight=BOLD).move_to([0.0, 2.02, 0.0])
            c1_d = Text("Prompt: 'Giải thích lực hấp dẫn' → 'Câu 2: Giải thích điện từ...'", font=FONT_SANS, font_size=18, color=WHITE_SOFT).move_to([0.0, 1.12, 0.0])
            if c1_d.width > 7.0:
                c1_d.scale_to_fit_width(7.0)

            a2 = 1.0 if prog > 0.40 else 0.20
            c2 = RoundedRectangle(width=7.5, height=1.85, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95 * a2, stroke_color=EMERALD_NEON, stroke_width=2.5 * a2).move_to([0.0, -0.95, 0.0])
            c2_h = Text("Aligned Assistant (Sau hậu huấn luyện)", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD, fill_opacity=a2).move_to([0.0, -0.48, 0.0])
            c2_d = Text("Trả lời trực diện, rõ ràng, trung thực và từ chối yêu cầu độc hại!", font=FONT_SANS, font_size=18, color=WHITE_SOFT, fill_opacity=a2).move_to([0.0, -1.38, 0.0])
            if c2_d.width > 7.0:
                c2_d.scale_to_fit_width(7.0)

            grp.add(c1, c1_h, c1_d, c2, c2_h, c2_d)
            return grp

        m1 = make_redraw(_build_base)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(8.5), run_time=7.7, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(9.7), run_time=0.6)

        # ── BEAT 2: Stage 1 — SFT (Supervised Fine-Tuning) (10.4s) ──
        mark("beat2_sft")
        cap = make_caption_pair(
            "Bước 1 — SFT: Bắt chước cặp Hỏi–Đáp chuẩn từ chuyên gia",
            "Dạy mô hình định dạng hội thoại và cách tuân theo chỉ dẫn",
            CYAN_NEON,
        )
        pill = make_pill("L_SFT = −Σ_{t∈trả_lời} log π_θ( y_t | x, y_{<t} )", CYAN_NEON)
        p2 = ValueTracker(0.0)

        def _build_sft():
            grp = VGroup()
            prog = p2.get_value()
            steps = [
                ("1. Base Model (Hàng nghìn tỷ token thô)", SLATE_DIM, 2.05, 0.0),
                ("2. SFT (Hàng chục nghìn cặp Prompt–Response mẫu)", CYAN_NEON, 0.25, 0.30),
                ("3. Preference Optimization (RLHF / DPO)", GOLD_NEON, -1.55, 0.65),
            ]
            for idx, (txt, col, sy, th) in enumerate(steps):
                a = 1.0 if prog >= th else 0.20
                box = RoundedRectangle(width=7.5, height=1.15, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95 * a, stroke_color=col, stroke_width=2.8 if idx == 1 else 2.0).move_to([0.0, sy, 0.0])
                t = Text(txt, font=FONT_SANS, font_size=19, color=col, weight=BOLD, fill_opacity=a)
                if t.width > 7.0:
                    t.scale_to_fit_width(7.0)
                t.move_to(box.get_center())
                grp.add(box, t)
                if idx < 2:
                    grp.add(Arrow([0.0, sy - 0.60, 0.0], [0.0, sy - 1.18, 0.0], buff=0.04, color=col, stroke_width=2.4))
            note = make_pill("SFT mở khóa kỹ năng hội thoại nhưng chưa biết phân biệt tốt/xấu!", CYAN_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m2 = make_redraw(_build_sft)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(10.5), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(18.9), run_time=8.4, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(20.1), run_time=0.6)

        # ── BEAT 3: Stage 2 — RLHF (Reward Model + PPO + KL Penalty) (12.2s) ──
        mark("beat3_rlhf")
        cap = make_caption_pair(
            "Bước 2 — RLHF: Mô hình Phần thưởng + PPO phạt KL",
            "Tối đa điểm thưởng r_φ(x, y) nhưng giữ gần mô hình gốc π_ref",
            ORANGE_NEON,
        )
        pill = make_pill("max_π  E[ r_φ(x, y) − β · D_KL( π_θ(·|x) || π_ref(·|x) ) ]", ORANGE_NEON)
        p3 = ValueTracker(0.0)

        def _build_rlhf():
            grp = VGroup()
            prog = p3.get_value()
            pi_box = RoundedRectangle(width=2.5, height=1.2, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.6).move_to([-2.3, 1.55, 0.0])
            pi_t = Text("Policy π_θ", font=FONT_MONO, font_size=20, color=CYAN_NEON, weight=BOLD).move_to(pi_box.get_center())

            rm_box = RoundedRectangle(width=2.9, height=1.2, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.6).move_to([2.1, 1.55, 0.0])
            rm_t = Text("Reward r_φ", font=FONT_MONO, font_size=20, color=GOLD_NEON, weight=BOLD).move_to(rm_box.get_center())

            ref_box = RoundedRectangle(width=2.8, height=1.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.4).move_to([-2.2, -1.25, 0.0])
            ref_t = Text("Ref π_ref", font=FONT_MONO, font_size=20, color=PURPLE_NEON, weight=BOLD).move_to(ref_box.get_center())

            kl_box = RoundedRectangle(width=2.9, height=1.1, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ROSE_NEON, stroke_width=2.4).move_to([2.1, -1.25, 0.0])
            kl_t = Text("−β·KL Penalty", font=FONT_MONO, font_size=19, color=ROSE_NEON, weight=BOLD).move_to(kl_box.get_center())

            grp.add(
                pi_box, pi_t, rm_box, rm_t, ref_box, ref_t, kl_box, kl_t,
                Arrow(pi_box.get_right(), rm_box.get_left(), buff=0.08, color=CYAN_NEON),
                Arrow(ref_box.get_right(), kl_box.get_left(), buff=0.08, color=PURPLE_NEON),
                CurvedArrow(rm_box.get_bottom(), pi_box.get_bottom() + RIGHT * 0.2, angle=-0.55, color=ORANGE_NEON, stroke_width=2.6),
            )
            grp.add(Text("PPO Update", font=FONT_MONO, font_size=17, color=ORANGE_NEON, weight=BOLD).move_to([0.0, 0.25, 0.0]))

            note = make_pill("Phạt KL ngăn mô hình 'gian lận điểm thưởng' (Reward Hacking)!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m3 = make_redraw(_build_rlhf)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(20.9), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(31.1), run_time=10.2, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(32.3), run_time=0.6)

        # ── BEAT 4: 3D Isometric DPO Direct Preference Optimization (12.2s) ──
        mark("beat4_3d_dpo")
        cap = make_caption_pair(
            "DPO 3D Isometric: Tối ưu Sở thích Trực tiếp không cần RM",
            "Nâng tỷ số log-xác suất câu Tốt (y_w) · Hạ câu Kém (y_l)",
            GOLD_NEON,
        )
        pill = make_pill("L_DPO = −log σ( β·log[π(y_w)/π_ref(y_w)] − β·log[π(y_l)/π_ref(y_l)] )", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_dpo():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.58 + 0.28 * math.sin(prog * math.pi)
            elev = 0.44
            scale = 1.15
            cx, cy = 0.0, -0.55

            # 3D reference base plane z=0 (pi_ref)
            base_c = [
                iso_project(-2.1, -1.3, 0.0, azim, elev, scale, cx, cy),
                iso_project(2.1, -1.3, 0.0, azim, elev, scale, cx, cy),
                iso_project(2.1, 1.3, 0.0, azim, elev, scale, cx, cy),
                iso_project(-2.1, 1.3, 0.0, azim, elev, scale, cx, cy),
            ]
            grp.add(Polygon(*base_c, fill_color=NAVY_CARD, fill_opacity=0.60, stroke_color=PURPLE_NEON, stroke_width=2.0))
            grp.add(Text("Mặt chuẩn π_ref", font=FONT_MONO, font_size=16, color=PURPLE_NEON).move_to(iso_project(0.0, -1.65, 0.0, azim, elev, scale, cx, cy)))

            # Chosen pillar rising up (+z) on left
            h_win = 0.35 + 1.95 * prog
            w_b = iso_project(-1.05, 0.0, 0.0, azim, elev, scale, cx, cy)
            w_t = iso_project(-1.05, 0.0, h_win, azim, elev, scale, cx, cy)
            grp.add(Line(w_b, w_t, color=EMERALD_NEON, stroke_width=18.0))
            grp.add(Dot(w_t, radius=0.16, color=EMERALD_NEON))
            grp.add(Text("y_w (Ưa thích) ↑", font=FONT_SANS, font_size=18, color=EMERALD_NEON, weight=BOLD).move_to(w_t + np.array([0.0, 0.45, 0.0])))

            # Rejected pillar dropping down (-z) on right
            h_los = -0.35 - 1.35 * prog
            l_b = iso_project(1.05, 0.0, 0.0, azim, elev, scale, cx, cy)
            l_t = iso_project(1.05, 0.0, h_los, azim, elev, scale, cx, cy)
            grp.add(Line(l_b, l_t, color=ROSE_NEON, stroke_width=18.0))
            grp.add(Dot(l_t, radius=0.16, color=ROSE_NEON))
            grp.add(Text("y_l (Từ chối) ↓", font=FONT_SANS, font_size=18, color=ROSE_NEON, weight=BOLD).move_to(l_t + np.array([0.0, -0.45, 0.0])))

            badge = make_pill("DPO đơn giản, ổn định, thay thế PPO trong nhiều LLM hiện đại!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_dpo)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(33.1), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(43.3), run_time=10.2, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(44.5), run_time=0.6)

        # ── BEAT 5: Summary Card (11.5s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Hành trình biến Base LLM thành Trợ lý Đáng tin cậy",
            "Pretraining → SFT → RLHF / DPO (Hữu ích · Trung thực · An toàn)",
            CYAN_NEON,
        )
        pill = make_pill("Alignment = Căn chỉnh hành vi AI theo giá trị con người!", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Base Model có tri thức nhưng chưa biết tuân theo chỉ dẫn", font=FONT_SANS, font_size=21, color=ROSE_NEON, weight=BOLD),
            Text("2. SFT dạy định dạng hội thoại từ câu trả lời mẫu chuẩn", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("3. RLHF dùng Reward Model + PPO kèm phạt phân kỳ KL", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("4. DPO tối ưu trực tiếp cặp (y_w, y_l) gọn nhẹ & ổn định", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(45.3), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(7.9)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "align_isometric_rlhf.json").write_text(json.dumps(tl, indent=2) + "\n")
