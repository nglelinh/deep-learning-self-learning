"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Modern LLM Decoder Internals (Pre-RMSNorm & RoPE).

Visualizes the 4 key upgrades over vanilla Transformer (Pre-RMSNorm, RoPE, SwiGLU, GQA),
how RMSNorm skips mean subtraction, how RoPE rotates Q/K pairs so dot-product depends only on
relative distance (m - n), and 3D isometric multi-frequency RoPE clock planes. Ghost-free redraws.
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

# Exact RoPE relative angle check: (R(m*theta)q)^T (R(n*theta)k) = q^T R((n-m)*theta) k
theta_test = 0.35
m_t, n_t = 5, 2
q_v = np.array([1.2, -0.7])
k_v = np.array([0.4, 1.5])
def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
lhs = float((_rot(m_t * theta_test) @ q_v) @ (_rot(n_t * theta_test) @ k_v))
rhs = float(q_v @ (_rot((n_t - m_t) * theta_test) @ k_v))
assert abs(lhs - rhs) < 1e-12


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


class RoPEIsometricDecoder(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 59.9

        rng = np.random.default_rng(30)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("Decoder Hiện Đại: RMSNorm & RoPE", font=FONT_TITLE, font_size=35, color=CYAN_NEON, weight=BOLD)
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
        # BEAT 1: 4 Modern Upgrades over 2017 Transformer (0.0 -> 11.8s)
        # =====================================================================
        tl["beat1_upgrades"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Khối Decoder LLM hiện đại khác gì Transformer 2017?",
            "4 nâng cấp nội tại giúp ổn định & tăng tốc ở quy mô trăm tỷ tham số",
            CYAN_NEON,
        )
        pill1 = make_pill("Pre-RMSNorm  +  RoPE  +  GQA  +  SwiGLU  =  Llama / Gemini / Qwen", CYAN_NEON)

        cards = VGroup()
        specs = [
            ("1. Pre-RMSNorm", "Chuẩn hóa trước, bỏ trừ trung bình → Luồng tắt sạch", CYAN_NEON),
            ("2. RoPE (Rotary)", "Xoay Q & K theo góc vị trí → Mã hóa khoảng cách tương đối", GOLD_NEON),
            ("3. GQA + FlashAttn", "Giảm 8× VRAM KV Cache & tăng tốc I/O trên SRAM GPU", EMERALD_NEON),
            ("4. SwiGLU FFN", "Cổng phi tuyến mượt mà → Chất lượng học vượt ReLU", PURPLE_NEON),
        ]
        for title_s, desc_s, col in specs:
            box = RoundedRectangle(width=7.5, height=1.18, corner_radius=0.18, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=2.1)
            t_a = Text(title_s, font=FONT_SANS, font_size=22, color=col, weight=BOLD)
            t_b = Text(desc_s, font=FONT_SANS, font_size=18, color=WHITE_SOFT)
            inner = VGroup(t_a, t_b).arrange(DOWN, buff=0.10).move_to(box.get_center())
            if inner.width > 6.9:
                inner.scale_to_fit_width(6.9)
            cards.add(VGroup(box, inner))
        cards.arrange(DOWN, buff=0.24).move_to([0.0, 0.35, 0.0])

        self.play(FadeIn(cap1), FadeIn(pill1), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in cards], lag_ratio=0.18), run_time=2.0)
        t_cur += 2.0
        prog_t.set_value(t_cur / total_dur)
        advance(9.2)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(cards), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: Pre-RMSNorm vs LayerNorm (11.8 -> 23.5s)
        # =====================================================================
        tl["beat2_rmsnorm"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Pre-RMSNorm: Bỏ trừ trung bình, bảo vệ luồng Residual!",
            "Chỉ chia căn trung bình bình phương → Nhanh hơn & ít lệch gradient",
            BLUE_NEON,
        )
        pill2 = make_pill("RMSNorm(x) = [ x / √(mean(x²) + ε) ] ⊙ g   (Không cần tính μ!)", BLUE_NEON)

        c_ln = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=SLATE_DIM, stroke_width=2.0).move_to([0.0, 1.55, 0.0])
        t_ln = VGroup(
            Text("Post-LayerNorm (Cũ 2017)", font=FONT_SANS, font_size=22, color=SLATE_DIM, weight=BOLD),
            Text("y = LayerNorm( x + Attn(x) )   ← Cắt ngang đường kết nối tắt!", font=FONT_MONO, font_size=18, color=ROSE_NEON),
        ).arrange(DOWN, buff=0.20).move_to(c_ln.get_center())
        if t_ln.width > 6.9:
            t_ln.scale_to_fit_width(6.9)

        c_rms = RoundedRectangle(width=7.5, height=1.75, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.5).move_to([0.0, -1.05, 0.0])
        t_rms = VGroup(
            Text("Pre-RMSNorm (LLM Hiện đại)", font=FONT_SANS, font_size=22, color=CYAN_NEON, weight=BOLD),
            Text("y = x + Attn( RMSNorm(x) )   ← Đường tắt x hoàn toàn thông suốt!", font=FONT_MONO, font_size=18, color=EMERALD_NEON),
        ).arrange(DOWN, buff=0.20).move_to(c_rms.get_center())
        if t_rms.width > 6.9:
            t_rms.scale_to_fit_width(6.9)

        self.play(FadeIn(cap2), FadeIn(pill2), FadeIn(c_ln), FadeIn(t_ln), run_time=1.2)
        t_cur += 1.2
        self.play(FadeIn(c_rms), FadeIn(t_rms), run_time=1.2)
        t_cur += 1.2
        prog_t.set_value(t_cur / total_dur)
        advance(8.7)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(c_ln), FadeOut(t_ln), FadeOut(c_rms), FadeOut(t_rms), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: RoPE 2D Rotation of Q & K (23.5 -> 36.7s)
        # =====================================================================
        tl["beat3_rope_2d"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "RoPE: Xoay Q và K theo góc tỷ lệ với vị trí token",
            "Tích vô hướng chỉ phụ thuộc khoảng cách tương đối (m − n)!",
            GOLD_NEON,
        )
        pill3 = make_pill("(R_{mθ} q)ᵀ · (R_{nθ} k)  =  qᵀ · R_{(n−m)θ} · k   (Bất biến tịnh tiến!)", GOLD_NEON)

        circ = Circle(radius=2.15, color=SLATE_DIM, stroke_width=2.0).move_to([0.0, 0.35, 0.0])
        ax_x = Line([-2.5, 0.35, 0.0], [2.5, 0.35, 0.0], color=SLATE_DIM, stroke_width=1.4, stroke_opacity=0.5)
        ax_y = Line([0.0, -2.15, 0.0], [0.0, 2.85, 0.0], color=SLATE_DIM, stroke_width=1.4, stroke_opacity=0.5)

        ang_q = 0.55
        ang_k = 1.65
        q_arr = Arrow([0.0, 0.35, 0.0], [2.05 * math.cos(ang_q), 0.35 + 2.05 * math.sin(ang_q), 0.0], buff=0, color=CYAN_NEON, stroke_width=4.5)
        k_arr = Arrow([0.0, 0.35, 0.0], [2.05 * math.cos(ang_k), 0.35 + 2.05 * math.sin(ang_k), 0.0], buff=0, color=GOLD_NEON, stroke_width=4.5)
        q_lbl = Text("R(mθ)·q", font=FONT_MONO, font_size=22, color=CYAN_NEON, weight=BOLD).move_to([2.45, 1.75, 0.0])
        k_lbl = Text("R(nθ)·k", font=FONT_MONO, font_size=22, color=GOLD_NEON, weight=BOLD).move_to([-0.85, 2.65, 0.0])
        arc = Arc(radius=0.85, start_angle=ang_q, angle=ang_k - ang_q, arc_center=[0.0, 0.35, 0.0], color=EMERALD_NEON, stroke_width=4.0)
        arc_lbl = Text("Δ = (n − m)θ", font=FONT_MONO, font_size=21, color=EMERALD_NEON, weight=BOLD).move_to([0.75, 1.55, 0.0])

        self.play(FadeIn(cap3), FadeIn(pill3), Create(circ), FadeIn(ax_x), FadeIn(ax_y), run_time=1.0)
        t_cur += 1.0
        self.play(GrowArrow(q_arr), FadeIn(q_lbl), GrowArrow(k_arr), FadeIn(k_lbl), Create(arc), FadeIn(arc_lbl), run_time=1.6)
        t_cur += 1.6
        prog_t.set_value(t_cur / total_dur)
        advance(10.0)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(circ), FadeOut(ax_x), FadeOut(ax_y),
                  FadeOut(q_arr), FadeOut(q_lbl), FadeOut(k_arr), FadeOut(k_lbl), FadeOut(arc), FadeOut(arc_lbl), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Multi-Frequency RoPE Clock Planes (36.7 -> 51.1s)
        # =====================================================================
        tl["beat4_3d_clocks"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "Đồng hồ RoPE 3D Isometric: Đa tần số đo mọi ngữ cảnh",
            "Kim quay nhanh đo từ kề nhau · Kim quay chậm đo ngữ cảnh 128K!",
            PURPLE_NEON,
        )
        pill4 = make_pill("θ_i = 10000^(−2i/d)   →   Đo đồng thời cự ly gần & cực xa!", PURPLE_NEON)
        top_badge = make_pill("Kết hợp SwiGLU + FlashAttention → Tối đa hiệu suất GPU!", EMERALD_NEON, y=3.65, width=7.5, height=0.68, font=FONT_SANS, font_size=20)

        azim_t = ValueTracker(-0.45)
        pos_t = ValueTracker(0.0)

        def build_3d_clocks():
            az = azim_t.get_value()
            m_pos = pos_t.get_value()  # 0 -> 2*pi
            elev = 0.45
            sc = 0.92
            cx3, cy3 = 0.0, -0.55
            grp = VGroup()

            planes = [
                (-1.2, 2.5, CYAN_NEON, "Tần số cao (Cự ly gần)"),
                (0.2, 1.0, PURPLE_NEON, "Tần số trung bình"),
                (1.6, 0.35, GOLD_NEON, "Tần số thấp (Ngữ cảnh xa)"),
            ]
            angs = np.linspace(0, 2 * math.pi, 36)
            for z_h, freq, col, _ in planes:
                pts = [iso_project(1.45 * math.cos(a), 1.45 * math.sin(a), z_h, az, elev, sc, cx3, cy3) for a in angs]
                grp.add(VMobject(color=col, stroke_width=2.2, stroke_opacity=0.65).set_points_as_corners(pts))
                c_pt = iso_project(0.0, 0.0, z_h, az, elev, sc, cx3, cy3)
                tip_pt = iso_project(1.38 * math.cos(freq * m_pos), 1.38 * math.sin(freq * m_pos), z_h, az, elev, sc, cx3, cy3)
                grp.add(Line(c_pt, tip_pt, color=col, stroke_width=4.2))
                grp.add(Dot(tip_pt, radius=0.10, color=WHITE_SOFT))

            # Central vertical axis
            grp.add(Line(
                iso_project(0, 0, -1.5, az, elev, sc, cx3, cy3),
                iso_project(0, 0, 2.0, az, elev, sc, cx3, cy3),
                color=SLATE_DIM, stroke_width=2.0, stroke_opacity=0.6,
            ))
            grp.add(Text("Mỗi cặp chiều (2i, 2i+1) = 1 mặt đồng hồ xoay", font=FONT_SANS, font_size=20, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.25, 0.0]))
            return grp

        clk3d = make_redraw(build_3d_clocks)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(clk3d), run_time=1.0)
        t_cur += 1.0
        self.play(pos_t.animate.set_value(2.0 * math.pi), azim_t.animate.set_value(0.35), run_time=12.8, rate_func=linear)
        t_cur += 12.8
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(clk3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (51.1 -> 59.9s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Công thức Chuẩn Vàng của Decoder LLM Hiện đại",
            "Gọn nhẹ · Ổn định ở ngữ cảnh dài · Tối ưu phần cứng GPU",
            CYAN_NEON,
        )
        pill5 = make_pill("Pre-RMSNorm + RoPE + SwiGLU + GQA = Chuẩn kiến trúc LLM", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Pre-RMSNorm giữ luồng residual sạch và tính nhanh hơn", font=FONT_SANS, font_size=23, color=CYAN_NEON, weight=BOLD),
            Text("2. RoPE xoay Q/K giúp hiểu trực tiếp khoảng cách tương đối", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("3. SwiGLU thay ReLU cho biểu diễn phi tuyến giàu sức mạnh", font=FONT_SANS, font_size=23, color=PURPLE_NEON, weight=BOLD),
            Text("4. GQA & FlashAttention tăng tốc phục vụ ngữ cảnh cực dài", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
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
        (out_dir / "rope_isometric_decoder.json").write_text(json.dumps(tl, indent=2) + "\n")
