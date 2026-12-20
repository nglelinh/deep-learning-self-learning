"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Deep RL (DQN & Bellman).

Visualizes the Agent-Environment MDP loop, the Bellman optimality equation with
discount factor gamma, DQN architecture with Experience Replay & Target Network,
and a 3D isometric value-surface wave propagating backward from the goal tile.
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

# Exact Bellman backup check: r=1.0, gamma=0.9, max_a' Q(s', a') = 8.0 => y = 8.2
GAMMA_EX = 0.90
Y_TARGET_EX = 1.0 + GAMMA_EX * 8.0
assert abs(Y_TARGET_EX - 8.20) < 1e-9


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


class DeepRLIsometricBellman(Scene):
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

        rng = np.random.default_rng(171)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Deep RL & Phương trình Bellman", font=FONT_TITLE, font_size=34, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 51.0
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Agent-Environment MDP Loop (9.3s) ──
        mark("beat1_mdp_loop")
        cap = make_caption_pair(
            "Vòng lặp Học Tăng Cường (MDP)",
            "Tác tử hành động a_t → Môi trường trả thưởng r_t & s_{t+1}",
            CYAN_NEON,
        )
        pill = make_pill("MDP = (S, A, P, R, γ)   |   Tối đa tổng thưởng tương lai", CYAN_NEON)
        p1 = ValueTracker(0.0)

        def _build_mdp():
            grp = VGroup()
            prog = p1.get_value()
            ag = RoundedRectangle(width=3.4, height=1.35, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.8).move_to([0.0, 2.05, 0.0])
            ag_t = Text("Tác tử (Agent)", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD).move_to(ag.get_center())
            env = RoundedRectangle(width=3.8, height=1.35, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.8).move_to([0.0, -1.65, 0.0])
            env_t = Text("Môi trường (Env)", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD).move_to(env.get_center())

            right_arc = CurvedArrow(ag.get_right(), env.get_right(), angle=-1.2, color=ORANGE_NEON, stroke_width=3.0)
            left_arc = CurvedArrow(env.get_left(), ag.get_left(), angle=-1.2, color=GOLD_NEON, stroke_width=3.0)
            lbl_r = Text("Hành động a_t", font=FONT_SANS, font_size=19, color=ORANGE_NEON, weight=BOLD).move_to([2.95, 0.20, 0.0])
            lbl_l = Text("s_{t+1}, r_t", font=FONT_MONO, font_size=19, color=GOLD_NEON, weight=BOLD).move_to([-2.95, 0.20, 0.0])
            grp.add(ag, ag_t, env, env_t, right_arc, left_arc, lbl_r, lbl_l)

            # Moving glowing token orbiting the MDP loop
            ang = prog * 2.0 * math.pi
            px = 2.15 * math.cos(ang)
            py = 0.20 + 1.85 * math.sin(ang)
            grp.add(Dot([px, py, 0.0], radius=0.14, color=GOLD_NEON))
            return grp

        m1 = make_redraw(_build_mdp)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(2.0), prog_t.animate.set_value(8.1), run_time=7.3, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(9.3), run_time=0.6)

        # ── BEAT 2: Bellman Optimality Equation (9.1s) ──
        mark("beat2_bellman")
        cap = make_caption_pair(
            "Phương trình Bellman: Giá trị hôm nay = Thưởng + Tương lai",
            "Hệ số chiết khấu γ ∈ (0, 1) cân bằng thưởng gần & xa",
            GOLD_NEON,
        )
        pill = make_pill("Q*(s, a) = r + γ · max_{a'} Q*(s', a')", GOLD_NEON)
        p2 = ValueTracker(0.0)

        def _build_bellman():
            grp = VGroup()
            prog = p2.get_value()
            # Visual tree: s --(a, r=1.0)--> s' --(a1:8.0, a2:4.5, a3:2.0)
            s_node = Circle(radius=0.52, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=3.0).move_to([-2.5, 0.65, 0.0])
            s_lbl = Text("s", font=FONT_MONO, font_size=26, color=CYAN_NEON, weight=BOLD).move_to(s_node.get_center())
            sp_node = Circle(radius=0.52, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=3.0).move_to([0.2, 0.65, 0.0])
            sp_lbl = Text("s'", font=FONT_MONO, font_size=26, color=EMERALD_NEON, weight=BOLD).move_to(sp_node.get_center())
            a_arr = Arrow(s_node.get_right(), sp_node.get_left(), buff=0.08, color=ORANGE_NEON, stroke_width=3.0)
            r_lbl = Text("r = 1.0", font=FONT_MONO, font_size=19, color=ORANGE_NEON, weight=BOLD).move_to([-1.15, 1.15, 0.0])
            grp.add(s_node, s_lbl, sp_node, sp_lbl, a_arr, r_lbl)

            branches = [
                ("Q = 8.0 (max!)", 2.25, GOLD_NEON, True),
                ("Q = 4.5", 0.65, SLATE_DIM, False),
                ("Q = 2.0", -0.95, SLATE_DIM, False),
            ]
            for txt, by, col, is_max in branches:
                arr = Arrow(sp_node.get_right(), [2.0, by, 0.0], buff=0.08, color=col, stroke_width=3.2 if is_max else 1.8)
                t = Text(txt, font=FONT_MONO, font_size=18, color=col, weight=BOLD if is_max else NORMAL).move_to([2.95, by, 0.0])
                grp.add(arr, t)

            if prog > 0.35:
                calc = make_pill(f"y = 1.0 + 0.9 × 8.0 = {Y_TARGET_EX:.1f}", GOLD_NEON, y=-2.85, width=7.2, height=0.76, font=FONT_MONO, font_size=22)
                grp.add(calc)
            return grp

        m2 = make_redraw(_build_bellman)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(10.1), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(17.2), run_time=7.1, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(18.4), run_time=0.6)

        # ── BEAT 3: DQN Stability Tricks (Replay Buffer + Target Net) (10.5s) ──
        mark("beat3_dqn")
        cap = make_caption_pair(
            "Deep Q-Network (DQN): Hai trụ cột giữ ổn định",
            "Bộ nhớ hồi tưởng phá tương quan · Mạng mục tiêu cố định y",
            PURPLE_NEON,
        )
        pill = make_pill("L(θ) = E[ ( r + γ·max Q(s',a'; θ⁻) − Q(s,a; θ) )² ]", PURPLE_NEON)
        p3 = ValueTracker(0.0)

        def _build_dqn():
            grp = VGroup()
            prog = p3.get_value()
            c1 = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.6).move_to([0.0, 1.75, 0.0])
            c1_h = Text("1. Experience Replay Buffer D", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD).move_to([0.0, 2.15, 0.0])
            c1_d = Text("Lưu (s, a, r, s') rồi lấy mẫu ngẫu nhiên → phá tương quan chuỗi", font=FONT_SANS, font_size=18, color=WHITE_SOFT).move_to([0.0, 1.35, 0.0])
            if c1_d.width > 7.0:
                c1_d.scale_to_fit_width(7.0)

            a2 = 1.0 if prog > 0.35 else 0.22
            c2 = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95 * a2, stroke_color=PURPLE_NEON, stroke_width=2.6 * a2).move_to([0.0, -0.55, 0.0])
            c2_h = Text("2. Target Network Q(· ; θ⁻)", font=FONT_SANS, font_size=22, color=PURPLE_NEON, weight=BOLD, fill_opacity=a2).move_to([0.0, -0.15, 0.0])
            c2_d = Text("Đóng băng trọng số mục tiêu θ⁻ vài trăm bước → tránh đuổi bóng", font=FONT_SANS, font_size=18, color=WHITE_SOFT, fill_opacity=a2).move_to([0.0, -0.95, 0.0])
            if c2_d.width > 7.0:
                c2_d.scale_to_fit_width(7.0)

            grp.add(c1, c1_h, c1_d, c2, c2_h, c2_d)
            tag = make_pill("Nhờ 2 cơ chế này, DQN vượt trình người chơi trên Atari!", EMERALD_NEON, y=-2.95, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(tag)
            return grp

        m3 = make_redraw(_build_dqn)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(19.2), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(27.7), run_time=8.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(28.9), run_time=0.6)

        # ── BEAT 4: 3D Isometric Bellman Value-Surface Wave (10.7s) ──
        mark("beat4_3d_wave")
        cap = make_caption_pair(
            "Sóng cập nhật Bellman trên Bề mặt Giá trị 3D",
            "Giá trị Q lan ngược từ Đích (+10) tạo dốc dẫn lối cho Tác tử!",
            GOLD_NEON,
        )
        pill = make_pill("Chính sách tối ưu π*(s) = argmax_a Q*(s, a)  (leo dốc giá trị)", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_val():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.62 + 0.30 * math.sin(prog * math.pi)
            elev = 0.45
            scale = 1.05
            cx, cy = 0.0, -0.55

            # 5x5 grid with goal at (4, 4); Bellman wave rises over prog
            N = 5
            pts_grid = []
            for i in range(N):
                row = []
                for j in range(N):
                    dist = (4 - i) + (4 - j)
                    wave = max(0.0, min(1.0, (prog * 9.0 - dist * 0.85) / 2.2))
                    h = 2.2 * (0.78 ** dist) * wave
                    x = (i - 2.0) * 0.95
                    y = (j - 2.0) * 0.95
                    row.append(iso_project(x, y, h, azim, elev, scale, cx, cy))
                pts_grid.append(row)

            for i in range(N):
                for j in range(N):
                    if i + 1 < N:
                        grp.add(Line(pts_grid[i][j], pts_grid[i + 1][j], color=CYAN_NEON, stroke_width=1.8, stroke_opacity=0.65))
                    if j + 1 < N:
                        grp.add(Line(pts_grid[i][j], pts_grid[i][j + 1], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65))

            # Optimal agent path climbing from (0,0) -> (4,4)
            path_cells = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]
            n_step = max(1, min(len(path_cells), int(1 + prog * len(path_cells))))
            p_pts = [pts_grid[r][c] for r, c in path_cells[:n_step]]
            if len(p_pts) >= 2:
                grp.add(VMobject(color=GOLD_NEON, stroke_width=4.0).set_points_as_corners(p_pts))
            grp.add(Dot(p_pts[-1], radius=0.15, color=GOLD_NEON))
            grp.add(Dot(pts_grid[4][4], radius=0.18, color=EMERALD_NEON))
            grp.add(Text("Đích +10", font=FONT_MONO, font_size=17, color=EMERALD_NEON, weight=BOLD).move_to(pts_grid[4][4] + np.array([0.0, 0.42, 0.0])))

            badge = make_pill("Mỗi bước Bellman nâng dần địa hình giá trị Q*(s, a)!", EMERALD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_val)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(29.7), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(38.4), run_time=8.7, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(39.6), run_time=0.6)

        # ── BEAT 5: Summary Card (11.4s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Biến Phần thưởng thành Chiến lược Tối ưu",
            "Từ DQN, AlphaGo cho tới PPO & RLHF căn chỉnh LLM",
            CYAN_NEON,
        )
        pill = make_pill("Deep RL = Học qua thử-sai tối ưu tổng thưởng chiết khấu", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Tác tử tương tác môi trường theo vòng lặp MDP", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. Bellman nối thưởng hiện tại với giá trị tương lai γQ*", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
            Text("3. DQN ổn định nhờ Replay Buffer & Target Network", font=FONT_SANS, font_size=21, color=PURPLE_NEON, weight=BOLD),
            Text("4. Cốt lõi của Robot tự hành, AlphaGo & RLHF/PPO", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(40.4), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(7.8)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "deeprl_isometric_bellman.json").write_text(json.dumps(tl, indent=2) + "\n")
