"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Graph Neural Networks (GNN).

Visualizes irregular graphs vs Euclidean grids, local neighborhood message
passing (Aggregate + Update), permutation-invariant degree-normalized GCN
aggregation, and a 3D isometric K-hop stacked graph showing receptive-field
growth and over-smoothing risk.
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

# Exact degree-normalized GCN message check for node v (deg=3) with 3 neighbors (deg=2)
DEG_V, DEG_U = 4.0, 3.0  # with self-loop
W_NORM = 1.0 / math.sqrt(DEG_V * DEG_U)
assert abs(W_NORM - 1.0 / math.sqrt(12.0)) < 1e-9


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


class GNNIsometricMessage(Scene):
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

        rng = np.random.default_rng(141)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Graph Neural Networks (GNN)", font=FONT_TITLE, font_size=36, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 52.7
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # Shared graph topology
        NODES = [
            np.array([0.0, 0.25, 0.0]),    # 0: center target v
            np.array([-2.1, 1.55, 0.0]),   # 1
            np.array([2.0, 1.45, 0.0]),    # 2
            np.array([-1.9, -1.35, 0.0]),  # 3
            np.array([2.1, -1.20, 0.0]),   # 4
            np.array([0.0, 2.55, 0.0]),    # 5 (2-hop)
        ]
        EDGES = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 5), (1, 3), (2, 4)]

        # ── BEAT 1: Regular Grid vs Irregular Graph (11.2s) ──
        mark("beat1_graph_vs_grid")
        cap = make_caption_pair(
            "Dữ liệu thế giới thực không phải lúc nào cũng là lưới!",
            "Ảnh là lưới đều · Phân tử & mạng xã hội là đồ thị G = (V, E)",
            CYAN_NEON,
        )
        pill = make_pill("Đồ thị G = (V, E): số hàng xóm mỗi đỉnh thay đổi tùy ý!", CYAN_NEON)
        p1 = ValueTracker(0.0)

        def _build_compare():
            grp = VGroup()
            prog = p1.get_value()
            # Left card: 3x3 regular grid
            lcard = RoundedRectangle(width=3.5, height=4.1, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.90, stroke_color=SLATE_DIM, stroke_width=1.8).move_to([-2.0, 0.25, 0.0])
            lhd = Text("Lưới ảnh (CNN)", font=FONT_SANS, font_size=20, color=SLATE_DIM, weight=BOLD).move_to([-2.0, 1.85, 0.0])
            grp.add(lcard, lhd)
            for r in range(3):
                for c in range(3):
                    gx = -2.85 + c * 0.85
                    gy = 0.85 - r * 0.85
                    grp.add(Square(side_length=0.62, fill_color=BLUE_NEON, fill_opacity=0.20, stroke_color=SLATE_DIM, stroke_width=1.5).move_to([gx, gy, 0.0]))

            # Right card: irregular graph
            rcard = RoundedRectangle(width=3.5, height=4.1, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.94, stroke_color=CYAN_NEON, stroke_width=2.4).move_to([2.0, 0.25, 0.0])
            rhd = Text("Đồ thị (GNN)", font=FONT_SANS, font_size=20, color=CYAN_NEON, weight=BOLD).move_to([2.0, 1.85, 0.0])
            grp.add(rcard, rhd)

            g_pts = [
                np.array([2.0, 0.05, 0.0]),
                np.array([1.05, 0.85, 0.0]),
                np.array([2.95, 0.70, 0.0]),
                np.array([1.25, -0.95, 0.0]),
                np.array([2.80, -0.85, 0.0]),
            ]
            g_edg = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (3, 4)]
            for u, v in g_edg:
                grp.add(Line(g_pts[u], g_pts[v], color=CYAN_NEON, stroke_width=2.0, stroke_opacity=0.70))
            for i, pt in enumerate(g_pts):
                pulse = 1.0 + 0.22 * math.sin(prog * 4 * math.pi + i)
                col = GOLD_NEON if i == 0 else EMERALD_NEON
                grp.add(Dot(pt, radius=0.18 * pulse, color=col))

            note = make_pill("Không có trên-dưới-trái-phải cố định để trượt kernel CNN!", ORANGE_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m1 = make_redraw(_build_compare)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(10.0), run_time=9.2, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(11.2), run_time=0.6)

        # ── BEAT 2: Message Passing (Aggregate + Update) (10.7s) ──
        mark("beat2_message_passing")
        cap = make_caption_pair(
            "Truyền thông điệp: Thu thập, Gom & Cập nhật",
            "Mỗi đỉnh v gom đặc trưng từ các hàng xóm u ∈ N(v)",
            EMERALD_NEON,
        )
        pill = make_pill("m_v = AGG({ h_u : u ∈ N(v) })  →  h'_v = UPDATE(h_v, m_v)", EMERALD_NEON)
        p2 = ValueTracker(0.0)

        def _build_mp():
            grp = VGroup()
            prog = p2.get_value()
            for u, v in EDGES:
                is_inc = (u == 0 or v == 0)
                grp.add(Line(NODES[u], NODES[v], color=CYAN_NEON if is_inc else SLATE_DIM,
                             stroke_width=2.8 if is_inc else 1.5, stroke_opacity=0.85 if is_inc else 0.35))

            # Animated message packets flowing from neighbors 1,2,3,4 -> center 0
            s = (prog * 2.0) % 1.0
            for nb in [1, 2, 3, 4]:
                pos = NODES[nb] * (1.0 - s) + NODES[0] * s
                grp.add(Dot(pos, radius=0.14, color=GOLD_NEON))

            for i, pt in enumerate(NODES):
                col = GOLD_NEON if i == 0 else (EMERALD_NEON if i in [1, 2, 3, 4] else SLATE_DIM)
                r = 0.42 if i == 0 else 0.32
                circ = Circle(radius=r, fill_color=NAVY_CARD, fill_opacity=0.96, stroke_color=col, stroke_width=3.0 if i == 0 else 2.2).move_to(pt)
                lbl = Text("v" if i == 0 else f"u{i}", font=FONT_MONO, font_size=20 if i == 0 else 17, color=col, weight=BOLD).move_to(pt)
                grp.add(circ, lbl)

            note = make_pill("Mỗi đỉnh tự cập nhật từ vòng hàng xóm trực tiếp 1-hop!", GOLD_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m2 = make_redraw(_build_mp)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(12.0), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(20.7), run_time=8.7, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(21.9), run_time=0.6)

        # ── BEAT 3: Permutation Invariance & GCN Normalization (9.8s) ──
        mark("beat3_perm_invariance")
        cap = make_caption_pair(
            "Phép gom đối xứng: Bất biến với thứ tự đỉnh!",
            "Chuẩn hóa theo bậc √(d_v · d_u) tránh đỉnh bậc cao áp đảo",
            PURPLE_NEON,
        )
        pill = make_pill("h'_v = σ( Σ_{u∈N(v)∪{v}}  (1/√(d_v·d_u)) · W·h_u )", PURPLE_NEON)
        p3 = ValueTracker(0.0)

        def _build_perm():
            grp = VGroup()
            prog = p3.get_value()
            # Two orderings of the same 4 neighbors yielding identical sum
            ord1 = ["u1", "u2", "u3", "u4"]
            ord2 = ["u3", "u1", "u4", "u2"]
            cols = {"u1": CYAN_NEON, "u2": EMERALD_NEON, "u3": ORANGE_NEON, "u4": PURPLE_NEON}

            for row_idx, (title, order, ry) in enumerate([
                ("Thứ tự A:", ord1, 1.85),
                ("Hoán vị B:", ord2, -0.35),
            ]):
                alpha = 1.0 if (row_idx == 0 or prog > 0.30) else 0.20
                grp.add(Text(title, font=FONT_SANS, font_size=20, color=WHITE_SOFT, weight=BOLD, fill_opacity=alpha).move_to([-3.1, ry, 0.0]))
                for k, name in enumerate(order):
                    bx = -1.35 + k * 1.35
                    box = RoundedRectangle(width=1.0, height=0.85, corner_radius=0.14, fill_color=NAVY_CARD, fill_opacity=0.95 * alpha, stroke_color=cols[name], stroke_width=2.4 * alpha).move_to([bx, ry, 0.0])
                    bt = Text(name, font=FONT_MONO, font_size=20, color=cols[name], weight=BOLD, fill_opacity=alpha).move_to(box.get_center())
                    grp.add(box, bt)
                    if k < 3:
                        grp.add(Text("+", font=FONT_MONO, font_size=22, color=WHITE_SOFT, fill_opacity=alpha).move_to([bx + 0.675, ry, 0.0]))

            res_col = GOLD_NEON if prog > 0.55 else SLATE_DIM
            res_box = make_pill("Σ(Thứ tự A) ≡ Σ(Hoán vị B)  →  Bất biến hoàn toàn!", res_col, y=-2.65, width=7.6, height=0.78, font=FONT_SANS, font_size=20)
            grp.add(res_box)
            return grp

        m3 = make_redraw(_build_perm)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(22.7), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(30.5), run_time=7.8, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(31.7), run_time=0.6)

        # ── BEAT 4: 3D Isometric K-Hop Layers & Over-smoothing (11.5s) ──
        mark("beat4_3d_khop")
        cap = make_caption_pair(
            "Xếp chồng K tầng 3D Isometric: Tầm nhìn K bước nhảy",
            "Tầng 1 → 1-hop · Tầng 2 → 2-hop · Quá sâu → Làm mượt quá mức",
            GOLD_NEON,
        )
        pill = make_pill("H^{(l+1)} = σ( D̃^{-1/2} Ã D̃^{-1/2} H^{(l)} W^{(l)} )", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_khop():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.62 + 0.30 * math.sin(prog * math.pi)
            elev = 0.44
            scale = 1.05
            cx, cy = 0.0, -0.30

            # 3 stacked isometric graph planes (l=0, l=1, l=2)
            zs = [-1.55, 0.0, 1.55]
            plane_nodes = [
                (0.0, 0.0), (-1.2, 0.8), (1.2, 0.7), (-1.1, -0.8), (1.2, -0.7), (0.0, 1.35)
            ]
            active_layer = 0 if prog < 0.33 else (1 if prog < 0.66 else 2)
            layer_names = ["Tầng 0 (Gốc)", "Tầng 1 (1-hop)", "Tầng 2 (2-hop)"]
            layer_cols = [SLATE_DIM, CYAN_NEON, GOLD_NEON]

            proj_layers = []
            for li, zv in enumerate(zs):
                is_lit = (li <= active_layer)
                col = layer_cols[li] if is_lit else SLATE_DIM
                # Plane frame
                corners = [
                    iso_project(-1.65, -1.25, zv, azim, elev, scale, cx, cy),
                    iso_project(1.65, -1.25, zv, azim, elev, scale, cx, cy),
                    iso_project(1.65, 1.65, zv, azim, elev, scale, cx, cy),
                    iso_project(-1.65, 1.65, zv, azim, elev, scale, cx, cy),
                ]
                grp.add(Polygon(*corners, fill_color=NAVY_CARD, fill_opacity=0.45, stroke_color=col, stroke_width=2.0 if li == active_layer else 1.2, stroke_opacity=0.85 if is_lit else 0.30))

                pts = [iso_project(nx, ny, zv, azim, elev, scale, cx, cy) for nx, ny in plane_nodes]
                proj_layers.append(pts)
                for u, v in EDGES:
                    grp.add(Line(pts[u], pts[v], color=col, stroke_width=1.6, stroke_opacity=0.70 if is_lit else 0.25))
                for ni, pt in enumerate(pts):
                    # Receptive field highlight grows with layer
                    in_rf = (ni == 0) or (li >= 1 and ni in [1, 2, 3, 4]) or (li >= 2 and ni == 5)
                    ncol = GOLD_NEON if (ni == 0 and is_lit) else (EMERALD_NEON if (in_rf and is_lit) else SLATE_DIM)
                    grp.add(Dot(pt, radius=0.12 if ni == 0 else 0.09, color=ncol))

                lbl_pos = iso_project(2.15, 0.0, zv, azim, elev, scale, cx, cy)
                grp.add(Text(layer_names[li], font=FONT_SANS, font_size=16, color=col, weight=BOLD).move_to([2.95, lbl_pos[1], 0.0]))

            # Vertical message rays rising from layer l -> l+1
            for li in range(min(2, active_layer)):
                for nb in [0, 1, 2, 3, 4]:
                    grp.add(DashedLine(proj_layers[li][nb], proj_layers[li + 1][0], color=GOLD_NEON, stroke_width=1.6, stroke_opacity=0.55))

            badge = make_pill("Thường chỉ dùng 2–4 tầng GNN để tránh Over-smoothing!", ORANGE_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_khop)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(32.5), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(42.0), run_time=9.5, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(43.2), run_time=0.6)

        # ── BEAT 5: Summary Card (9.5s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Học sâu trên cấu trúc kết nối của tự nhiên",
            "Từ AlphaFold dự đoán protein đến gợi ý mạng xã hội",
            CYAN_NEON,
        )
        pill = make_pill("GNN = Truyền thông điệp đối xứng trên đồ thị K-hop", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Hoạt động trên đồ thị bất quy tắc G = (V, E)", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. Mỗi tầng gom thông điệp lân cận rồi cập nhật đỉnh", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("3. Phép gom đối xứng bảo đảm bất biến hoán vị", font=FONT_SANS, font_size=21, color=PURPLE_NEON, weight=BOLD),
            Text("4. Nền tảng của GCN, GraphSAGE, GAT & AlphaFold", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(44.0), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(5.9)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gnn_isometric_message.json").write_text(json.dumps(tl, indent=2) + "\n")
