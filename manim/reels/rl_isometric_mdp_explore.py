"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining RL Fundamentals: MDP & Exploration.

Visualizes the Agent-Environment feedback loop, Markov Decision Process & discount factor gamma,
Exploration vs Exploitation (epsilon-greedy), and a 3D isometric Q-Learning value hill rising
from the goal state across the grid. Ghost-free redraws, Unicode-only Text (no LaTeX).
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

# Discounted return sanity check: gamma = 0.9, constant reward 1 => 1 / (1 - 0.9) = 10.0
assert abs(1.0 / (1.0 - 0.9) - 10.0) < 1e-9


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
    )
    lbl = Text(text, font=font, font_size=font_size, color=accent)
    if lbl.width > width - 0.55:
        lbl.scale_to_fit_width(width - 0.55)
    lbl.move_to(box.get_center())
    return VGroup(box, lbl).move_to([0.0, y, 0.0])


def make_iso_col(x0, x1, y0, y1, z1, az, elev, sc, cx, cy, col):
    def p(x, y, z):
        return iso_project(x, y, z, az, elev, sc, cx, cy)
    top = Polygon(p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1),
                  fill_color=col, fill_opacity=0.68, stroke_color=col, stroke_width=1.6)
    front = Polygon(p(x0, y0, 0), p(x1, y0, 0), p(x1, y0, z1), p(x0, y0, z1),
                    fill_color=col, fill_opacity=0.42, stroke_color=col, stroke_width=1.3)
    side = Polygon(p(x1, y0, 0), p(x1, y1, 0), p(x1, y1, z1), p(x1, y0, z1),
                   fill_color=col, fill_opacity=0.30, stroke_color=col, stroke_width=1.3)
    return VGroup(front, side, top)


class RLIsometricMDPExplore(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 60.9

        rng = np.random.default_rng(29)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("Học Tăng Cường: MDP & Q-Learning", font=FONT_TITLE, font_size=35, color=CYAN_NEON, weight=BOLD)
        if header.width > 8.2:
            header.scale_to_fit_width(8.2)
        header.move_to([0.0, 6.78, 0.0])
        self.add(header)

        prog_t = ValueTracker(0.0)
        prog_track = Line([-3.8, -7.0, 0.0], [3.8, -7.0, 0.0], color=SLATE_DIM, stroke_width=3.0, stroke_opacity=0.35)
        prog_bar = make_redraw(lambda: Line(
            [-3.8, -7.0, 0.0],
            [-3.8 + 7.6 * min(1.0, max(0.001, prog_t.get_value())), -7.0, 0.0],
            color=CYAN_NEON, stroke_width=4.5,
        ))
        self.add(prog_track, prog_bar)

        def advance(dt: float):
            nonlocal t_cur
            t_cur += dt
            self.play(prog_t.animate.set_value(min(1.0, t_cur / total_dur)), run_time=dt, rate_func=linear)

        # =====================================================================
        # BEAT 1: Agent-Environment Loop (0.0 -> 12.0s)
        # =====================================================================
        tl["beat1_agent_env"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Tự học qua Thử và Sai: Vòng lặp Tác tử – Môi trường",
            "Quan sát trạng thái s_t → Hành động a_t → Nhận thưởng r_t",
            CYAN_NEON,
        )
        pill1 = make_pill("(s_t, a_t)  →  Môi trường  →  (r_{t+1}, s_{t+1})", CYAN_NEON)

        ag = RoundedRectangle(width=3.2, height=1.35, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.6).move_to([0.0, 2.0, 0.0])
        ag_t = Text("Tác tử (Agent)", font=FONT_SANS, font_size=24, color=CYAN_NEON, weight=BOLD).move_to(ag.get_center())
        env = RoundedRectangle(width=3.6, height=1.35, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.6).move_to([0.0, -1.6, 0.0])
        env_t = Text("Môi trường (Env)", font=FONT_SANS, font_size=24, color=EMERALD_NEON, weight=BOLD).move_to(env.get_center())

        arr_r = CurvedArrow(ag.get_right(), env.get_right(), angle=-1.1, color=GOLD_NEON, stroke_width=3.5)
        lbl_r = Text("Hành động a_t", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD).move_to([2.95, 0.2, 0.0])
        arr_l = CurvedArrow(env.get_left(), ag.get_left(), angle=-1.1, color=PURPLE_NEON, stroke_width=3.5)
        lbl_l = Text("Trạng thái s_{t+1}\n& Thưởng r_{t+1}", font=FONT_SANS, font_size=20, color=PURPLE_NEON, weight=BOLD).move_to([-2.9, 0.2, 0.0])

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(ag), FadeIn(ag_t), FadeIn(env), FadeIn(env_t), run_time=1.1)
        t_cur += 1.1
        self.play(Create(arr_r), FadeIn(lbl_r), Create(arr_l), FadeIn(lbl_l), run_time=1.6)
        t_cur += 1.6
        prog_t.set_value(t_cur / total_dur)
        advance(8.7)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(ag), FadeOut(ag_t), FadeOut(env), FadeOut(env_t),
                  FadeOut(arr_r), FadeOut(lbl_r), FadeOut(arr_l), FadeOut(lbl_l), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: MDP & Discount Factor gamma (12.0 -> 25.0s)
        # =====================================================================
        tl["beat2_mdp_gamma"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Hệ số chiết khấu γ ∈ [0, 1]: Tầm nhìn ngắn hay dài hạn?",
            "Tổng thưởng chiết khấu G_t = r₁ + γ·r₂ + γ²·r₃ + ...",
            GOLD_NEON,
        )
        pill2 = make_pill("G_t = Σ_{k=0}^∞ γ^k · r_{t+k+1}   (γ=0: Thiển cận | γ→1: Tầm nhìn xa)", GOLD_NEON)

        c1 = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ORANGE_NEON, stroke_width=2.3).move_to([0.0, 1.55, 0.0])
        t1 = VGroup(
            Text("γ = 0.1  (Thiển cận — Short-sighted)", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("Chỉ quan tâm phần thưởng ngay lập tức, bỏ qua đích lớn phía sau", font=FONT_SANS, font_size=19, color=WHITE_SOFT),
        ).arrange(DOWN, buff=0.18).move_to(c1.get_center())
        if t1.width > 6.9:
            t1.scale_to_fit_width(6.9)

        c2 = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.3).move_to([0.0, -1.05, 0.0])
        t2 = VGroup(
            Text("γ = 0.99  (Tầm nhìn xa — Far-sighted)", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("Biết hy sinh lợi ích nhỏ hiện tại để đạt thắng lợi cuối ván!", font=FONT_SANS, font_size=19, color=WHITE_SOFT),
        ).arrange(DOWN, buff=0.18).move_to(c2.get_center())
        if t2.width > 6.9:
            t2.scale_to_fit_width(6.9)

        self.play(FadeIn(cap2), FadeIn(pill2), FadeIn(c1), FadeIn(t1), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(4.2)
        self.play(FadeIn(c2), FadeIn(t2), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(5.8)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(c1), FadeOut(t1), FadeOut(c2), FadeOut(t2), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: Exploration vs Exploitation (25.0 -> 37.1s)
        # =====================================================================
        tl["beat3_explore_exploit"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "Khám phá (Explore) vs Khai thác (Exploit)",
            "Chiến lược ε-greedy: 90% đi đường tốt nhất · 10% thử đường mới!",
            PURPLE_NEON,
        )
        pill3 = make_pill("Với xác suất 1−ε: argmax_a Q(s,a)   |   Với xác suất ε: Thử ngẫu nhiên", PURPLE_NEON)

        b_left = RoundedRectangle(width=3.5, height=3.1, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([-2.0, 0.35, 0.0])
        t_left = VGroup(
            Text("Khai thác (1 − ε)", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
            Text("90%", font=FONT_MONO, font_size=40, color=WHITE_SOFT, weight=BOLD),
            Text("Chọn hành động có\nđiểm Q cao nhất đã biết", font=FONT_SANS, font_size=19, color=SLATE_DIM),
        ).arrange(DOWN, buff=0.25).move_to(b_left.get_center())

        b_right = RoundedRectangle(width=3.5, height=3.1, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=GOLD_NEON, stroke_width=2.4).move_to([2.0, 0.35, 0.0])
        t_right = VGroup(
            Text("Khám phá (ε)", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("10%", font=FONT_MONO, font_size=40, color=GOLD_NEON, weight=BOLD),
            Text("Thử hướng đi mới\nđể tìm kho báu lớn hơn", font=FONT_SANS, font_size=19, color=SLATE_DIM),
        ).arrange(DOWN, buff=0.25).move_to(b_right.get_center())

        self.play(FadeIn(cap3), FadeIn(pill3), FadeIn(b_left), FadeIn(t_left), run_time=1.2)
        t_cur += 1.2
        self.play(FadeIn(b_right), FadeIn(t_right), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(9.1)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(b_left), FadeOut(t_left), FadeOut(b_right), FadeOut(t_right), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Q-Learning Value Hill (37.1 -> 49.6s)
        # =====================================================================
        tl["beat4_3d_qgrid"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "Lưới Giá trị Q-Learning 3D Isometric: Lan truyền từ Đích",
            "Từng ô cập nhật theo Bellman → Tạo đồi dẫn đường tối ưu!",
            EMERALD_NEON,
        )
        pill4 = make_pill("Q(s,a) ← Q(s,a) + α · [ r + γ · max Q(s',a') − Q(s,a) ]", EMERALD_NEON)
        top_badge = make_pill("Cột càng cao → Càng gần đích thưởng lớn!", GOLD_NEON, y=3.65, width=7.4, height=0.68, font=FONT_SANS, font_size=21)

        azim_t = ValueTracker(-0.55)
        rise_t = ValueTracker(0.0)

        def build_3d_qgrid():
            az = azim_t.get_value()
            r_prog = rise_t.get_value()
            elev = 0.50
            sc = 0.90
            cx3, cy3 = 0.0, -1.05
            grp = VGroup()

            # 4x4 grid with goal at (3, 3)
            for gx in range(4):
                for gy in range(4):
                    dist = (3 - gx) + (3 - gy)
                    max_h = 2.45 * (0.76 ** dist)
                    # Wave propagation from goal outward
                    wave = max(0.0, min(1.0, r_prog * 2.2 - dist * 0.18))
                    h = 0.08 + max_h * wave
                    x0 = -1.8 + gx * 0.92
                    y0 = -1.8 + gy * 0.92
                    col = GOLD_NEON if (gx == 3 and gy == 3) else interpolate_color(ManimColor(BLUE_NEON), ManimColor(EMERALD_NEON), max(0.0, 1.0 - dist / 6.0))
                    grp.add(make_iso_col(x0, x0 + 0.78, y0, y0 + 0.78, h, az, elev, sc, cx3, cy3, col))

            g_pt = iso_project(1.35, 1.35, 2.75 * max(0.2, r_prog), az, elev, sc, cx3, cy3)
            grp.add(Text("Đích (+10)", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD).move_to(g_pt + [0.0, 0.45, 0.0]))
            return grp

        q3d = make_redraw(build_3d_qgrid)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(q3d), run_time=1.0)
        t_cur += 1.0
        self.play(rise_t.animate.set_value(1.0), azim_t.animate.set_value(0.15), run_time=6.4, rate_func=smooth)
        t_cur += 6.4
        prog_t.set_value(t_cur / total_dur)
        self.play(azim_t.animate.set_value(0.65), run_time=4.5, rate_func=smooth)
        t_cur += 4.5
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(q3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (49.6 -> 60.9s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Nền móng của Trí tuệ Ra quyết định Tuần tự",
            "Từ trò chơi cờ vây, robot tự hành đến căn chỉnh RLHF cho LLM",
            CYAN_NEON,
        )
        pill5 = make_pill("MDP + Chiết khấu γ + ε-greedy + Q-Learning = Nền tảng RL", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Tác tử học qua tương tác (s, a, r, s') không cần nhãn", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
            Text("2. Hệ số γ cân bằng giữa thưởng ngắn hạn & tầm nhìn xa", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("3. ε-greedy dung hòa Khám phá mới và Khai thác tối ưu", font=FONT_SANS, font_size=23, color=PURPLE_NEON, weight=BOLD),
            Text("4. Q-Learning lan truyền giá trị Bellman tạo chính sách tối ưu", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to(card.get_center())
        if items.width > 7.1:
            items.scale_to_fit_width(7.1)

        self.play(FadeIn(cap5), FadeIn(pill5), FadeIn(card), LaggedStart(*[FadeIn(it, shift=RIGHT * 0.25) for it in items], lag_ratio=0.2), run_time=1.8)
        t_cur += 1.8
        prog_t.set_value(t_cur / total_dur)
        advance(max(0.5, total_dur - t_cur))

        tl["end"] = round(t_cur, 2)
        out_dir = Path(__file__).resolve().parent / "timelines"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "rl_isometric_mdp_explore.json").write_text(json.dumps(tl, indent=2) + "\n")
