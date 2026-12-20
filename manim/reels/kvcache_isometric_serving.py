"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining LLM Serving: Prefill, Decode & KV Cache.

Visualizes why LLMs read long prompts fast (Prefill, compute-bound) yet stream tokens slower
(Decode, memory-bandwidth-bound), how KV Cache eliminates O(T^2) recomputation, and a 3D
isometric growing PagedAttention KV Cache tensor block. Ghost-free redraws, Unicode-only Text.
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

# GQA 8x KV memory reduction check: 32 Q heads / 4 KV heads = 8.0x
assert abs(32.0 / 4.0 - 8.0) < 1e-9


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


def make_iso_box(x0, x1, y0, y1, z0, z1, az, elev, sc, cx, cy, stroke_col, fill_col, opacity=0.45):
    def p(x, y, z):
        return iso_project(x, y, z, az, elev, sc, cx, cy)
    top = Polygon(p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1),
                  fill_color=fill_col, fill_opacity=opacity + 0.15, stroke_color=stroke_col, stroke_width=1.8)
    front = Polygon(p(x0, y0, z0), p(x1, y0, z0), p(x1, y0, z1), p(x0, y0, z1),
                    fill_color=fill_col, fill_opacity=opacity, stroke_color=stroke_col, stroke_width=1.5)
    side = Polygon(p(x1, y0, z0), p(x1, y1, z0), p(x1, y1, z1), p(x1, y0, z1),
                   fill_color=fill_col, fill_opacity=opacity * 0.8, stroke_color=stroke_col, stroke_width=1.5)
    return VGroup(front, side, top)


class KVCacheIsometricServing(Scene):
    def construct(self):
        tl: dict[str, float] = {}
        t_cur = 0.0
        total_dur = 63.7

        rng = np.random.default_rng(26)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot(
                [rng.uniform(-4.3, 4.3), rng.uniform(-7.5, 7.5), 0.0],
                radius=rng.uniform(0.012, 0.028),
                color=rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT]),
                fill_opacity=rng.uniform(0.18, 0.48),
            ))
        self.add(stars)

        header = Text("LLM Serving: Prefill & KV Cache", font=FONT_TITLE, font_size=36, color=CYAN_NEON, weight=BOLD)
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
        # BEAT 1: Why prompt is fast & tokens stream slower (0.0 -> 11.1s)
        # =====================================================================
        tl["beat1_mystery"] = round(t_cur, 2)
        cap1 = make_caption_pair(
            "Đọc prompt trong chớp mắt · Nhả chữ lại chậm hơn?",
            "Hai pha suy luận LLM có nút thắt phần cứng hoàn toàn khác nhau!",
            CYAN_NEON,
        )
        pill1 = make_pill("TTFT (Prefill song song)  ≠  TPOT (Decode tuần tự từng token)", CYAN_NEON)

        c1 = RoundedRectangle(width=7.5, height=1.8, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=EMERALD_NEON, stroke_width=2.3).move_to([0.0, 1.5, 0.0])
        t1 = VGroup(
            Text("Pha 1 — Prefill (Đọc Prompt 2.000 token)", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("Xử lý SONG SONG 1 lượt → Tận dụng tối đa nhân tính GPU!", font=FONT_SANS, font_size=20, color=WHITE_SOFT),
        ).arrange(DOWN, buff=0.2).move_to(c1.get_center())
        if t1.width > 6.9:
            t1.scale_to_fit_width(6.9)

        c2 = RoundedRectangle(width=7.5, height=1.8, corner_radius=0.22, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=ORANGE_NEON, stroke_width=2.3).move_to([0.0, -1.1, 0.0])
        t2 = VGroup(
            Text("Pha 2 — Decode (Sinh từng chữ trả lời)", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("Tuần tự 1 token/bước → Nghẽn băng thông đọc trọng số VRAM!", font=FONT_SANS, font_size=20, color=WHITE_SOFT),
        ).arrange(DOWN, buff=0.2).move_to(c2.get_center())
        if t2.width > 6.9:
            t2.scale_to_fit_width(6.9)

        self.play(FadeIn(cap1), FadeIn(pill1), FadeIn(c1), FadeIn(t1), run_time=1.1)
        t_cur += 1.1
        self.play(FadeIn(c2), FadeIn(t2), run_time=1.1)
        t_cur += 1.1
        prog_t.set_value(t_cur / total_dur)
        advance(8.3)
        self.play(FadeOut(cap1), FadeOut(pill1), FadeOut(c1), FadeOut(t1), FadeOut(c2), FadeOut(t2), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 2: Compute-bound vs Memory-bandwidth-bound (11.1 -> 24.9s)
        # =====================================================================
        tl["beat2_prefill_decode"] = round(t_cur, 2)
        cap2 = make_caption_pair(
            "Prefill (Compute-bound) vs Decode (Memory-bound)",
            "Đọc lại toàn bộ 14 GB trọng số chỉ để sinh đúng 1 chữ mới!",
            ORANGE_NEON,
        )
        pill2 = make_pill("Prefill: Matrix×Matrix (GEMM)  |  Decode: Matrix×Vector (GEMV)", ORANGE_NEON)

        # Two utilization bar meters
        def make_meter(y_base: float, title: str, gpu_pct: float, mem_pct: float, col: str):
            grp = VGroup()
            grp.add(Text(title, font=FONT_SANS, font_size=23, color=col, weight=BOLD).move_to([0.0, y_base + 1.05, 0.0]))
            for row_i, (lbl, pct, bcol) in enumerate([("GPU Compute", gpu_pct, EMERALD_NEON), ("VRAM Bandwidth", mem_pct, ORANGE_NEON)]):
                ry = y_base + 0.35 - row_i * 0.72
                grp.add(Text(lbl, font=FONT_SANS, font_size=19, color=WHITE_SOFT).move_to([-2.4, ry, 0.0]))
                bg = RoundedRectangle(width=4.0, height=0.38, corner_radius=0.10, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=SLATE_DIM, stroke_width=1.4).move_to([1.1, ry, 0.0])
                fw = max(0.25, 4.0 * pct)
                fg = RoundedRectangle(width=fw, height=0.34, corner_radius=0.09, fill_color=bcol, fill_opacity=0.90, stroke_width=0).move_to([1.1 - 2.0 + fw / 2.0, ry, 0.0])
                pct_t = Text(f"{int(pct * 100)}%", font=FONT_MONO, font_size=18, color=bcol).move_to([3.55, ry, 0.0])
                grp.add(bg, fg, pct_t)
            return grp

        m1 = make_meter(1.75, "Pha Prefill (Song song N token)", 0.92, 0.38, EMERALD_NEON)
        m2 = make_meter(-1.55, "Pha Decode (1 token / bước)", 0.14, 0.96, ORANGE_NEON)

        self.play(FadeIn(cap2), FadeIn(pill2), FadeIn(m1), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(4.2)
        self.play(FadeIn(m2), run_time=1.3)
        t_cur += 1.3
        prog_t.set_value(t_cur / total_dur)
        advance(6.4)
        self.play(FadeOut(cap2), FadeOut(pill2), FadeOut(m1), FadeOut(m2), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 3: KV Cache eliminates O(T^2) recomputation (24.9 -> 39.0s)
        # =====================================================================
        tl["beat3_kvcache"] = round(t_cur, 2)
        cap3 = make_caption_pair(
            "KV Cache: Cất sẵn Key & Value cũ, không tính lại từ đầu!",
            "Giảm độ phức tạp mỗi bước từ O(T²) xuống O(T) cực nhanh",
            GOLD_NEON,
        )
        pill3 = make_pill("K_cache ← [K_old, k_t]   |   V_cache ← [V_old, v_t]", GOLD_NEON)

        toks = ["t₁", "t₂", "t₃", "t₄", "t₅ (Mới)"]
        kv_rows = VGroup()
        for idx, tk in enumerate(toks):
            is_new = idx == 4
            col = GOLD_NEON if is_new else CYAN_NEON
            box = RoundedRectangle(width=1.35 if not is_new else 1.65, height=1.5, corner_radius=0.14,
                                   fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=col, stroke_width=2.5 if is_new else 1.8)
            lbl = VGroup(
                Text(tk, font=FONT_SANS, font_size=19, color=col, weight=BOLD),
                Text("K, V", font=FONT_MONO, font_size=18, color=WHITE_SOFT),
                Text("Tính mới" if is_new else "Đã lưu ✓", font=FONT_SANS, font_size=16, color=GOLD_NEON if is_new else EMERALD_NEON),
            ).arrange(DOWN, buff=0.14).move_to(box.get_center())
            kv_rows.add(VGroup(box, lbl))
        kv_rows.arrange(RIGHT, buff=0.18).move_to([0.0, 0.85, 0.0])
        if kv_rows.width > 8.1:
            kv_rows.scale_to_fit_width(8.1)

        q_box = RoundedRectangle(width=2.6, height=0.9, corner_radius=0.16, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=PURPLE_NEON, stroke_width=2.4).move_to([0.0, -1.65, 0.0])
        q_lbl = Text("Query mới q₅", font=FONT_SANS, font_size=22, color=PURPLE_NEON, weight=BOLD).move_to(q_box.get_center())
        q_arrs = VGroup(*[
            Arrow(q_box.get_top(), kv_rows[i].get_bottom(), buff=0.14, color=PURPLE_NEON if i == 4 else CYAN_NEON, stroke_width=2.4)
            for i in range(5)
        ])

        self.play(FadeIn(cap3), FadeIn(pill3), LaggedStart(*[FadeIn(r, shift=UP * 0.2) for r in kv_rows[:4]], lag_ratio=0.15), run_time=1.6)
        t_cur += 1.6
        self.play(FadeIn(kv_rows[4], shift=LEFT * 0.3), FadeIn(q_box), FadeIn(q_lbl), LaggedStart(*[GrowArrow(a) for a in q_arrs], lag_ratio=0.1), run_time=2.0)
        t_cur += 2.0
        prog_t.set_value(t_cur / total_dur)
        advance(9.9)
        self.play(FadeOut(cap3), FadeOut(pill3), FadeOut(kv_rows), FadeOut(q_box), FadeOut(q_lbl), FadeOut(q_arrs), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 4: 3D Isometric Growing PagedAttention KV Cache (39.0 -> 52.7s)
        # =====================================================================
        tl["beat4_3d_paged"] = round(t_cur, 2)
        cap4 = make_caption_pair(
            "KV Cache 3D Isometric: GQA & PagedAttention tối ưu VRAM",
            "Chia khối KV thành từng trang gọn · Phục vụ gấp nhiều lần người dùng",
            PURPLE_NEON,
        )
        pill4 = make_pill("GQA (32 Q → 4 KV): Giảm 8× VRAM   |   PagedAttention: Chống phân mảnh", PURPLE_NEON)
        top_badge = make_pill("Mỗi trang bộ nhớ lưu 16 token — Nối động không lãng phí RAM!", EMERALD_NEON, y=3.65, width=7.6, height=0.68, font=FONT_SANS, font_size=20)

        azim_t = ValueTracker(-0.55)
        grow_t = ValueTracker(0.25)

        def build_3d_kv():
            az = azim_t.get_value()
            g = grow_t.get_value()  # 0.25 -> 1.0 (1..6 pages)
            elev = 0.48
            sc = 0.92
            cx3, cy3 = 0.0, -0.55
            grp = VGroup()

            n_pages = max(1, min(6, int(round(g * 6))))
            page_colors = [CYAN_NEON, BLUE_NEON, PURPLE_NEON, EMERALD_NEON, GOLD_NEON, ORANGE_NEON]
            for i in range(n_pages):
                x0 = -2.2 + i * 0.78
                x1 = x0 + 0.64
                # K block (back) + V block (front)
                grp.add(make_iso_box(x0, x1, 0.15, 1.05, 0.0, 1.35, az, elev, sc, cx3, cy3, page_colors[i], page_colors[i], 0.35))
                grp.add(make_iso_box(x0, x1, -1.05, -0.15, 0.0, 1.35, az, elev, sc, cx3, cy3, page_colors[i], page_colors[i], 0.45))

            lbl = Text(f"KV Pages: {n_pages}/6 khối (GQA + Paged)", font=FONT_MONO, font_size=20, color=GOLD_NEON, weight=BOLD).move_to([0.0, -3.25, 0.0])
            grp.add(lbl)
            return grp

        kv3d = make_redraw(build_3d_kv)
        self.play(FadeIn(cap4), FadeIn(pill4), FadeIn(top_badge), FadeIn(kv3d), run_time=1.0)
        t_cur += 1.0
        self.play(grow_t.animate.set_value(1.0), azim_t.animate.set_value(0.20), run_time=7.0, rate_func=linear)
        t_cur += 7.0
        prog_t.set_value(t_cur / total_dur)
        self.play(azim_t.animate.set_value(0.65), run_time=5.1, rate_func=smooth)
        t_cur += 5.1
        prog_t.set_value(t_cur / total_dur)
        self.play(FadeOut(cap4), FadeOut(pill4), FadeOut(top_badge), FadeOut(kv3d), run_time=0.6)
        t_cur += 0.6

        # =====================================================================
        # BEAT 5: Summary (52.7 -> 63.7s)
        # =====================================================================
        tl["beat5_summary"] = round(t_cur, 2)
        cap5 = make_caption_pair(
            "Trái tim tăng tốc Phục vụ LLM thực tế",
            "Tối ưu cả Tính toán (Prefill) lẫn Băng thông Bộ nhớ (Decode)",
            CYAN_NEON,
        )
        pill5 = make_pill("KV Cache + GQA + PagedAttention  =  Serving tốc độ cao!", CYAN_NEON)

        card = RoundedRectangle(width=7.7, height=4.5, corner_radius=0.25, fill_color=NAVY_CARD, fill_opacity=0.92, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.25, 0.0])
        items = VGroup(
            Text("1. Prefill xử lý song song toàn prompt (Compute-bound)", font=FONT_SANS, font_size=23, color=EMERALD_NEON, weight=BOLD),
            Text("2. Decode sinh từng chữ, nghẽn băng thông VRAM", font=FONT_SANS, font_size=23, color=ORANGE_NEON, weight=BOLD),
            Text("3. KV Cache tái sử dụng Key/Value cũ, tránh tính O(T²)", font=FONT_SANS, font_size=23, color=GOLD_NEON, weight=BOLD),
            Text("4. GQA & PagedAttention mở rộng lượng người dùng đồng thời", font=FONT_SANS, font_size=23, color=PURPLE_NEON, weight=BOLD),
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
        (out_dir / "kvcache_isometric_serving.json").write_text(json.dumps(tl, indent=2) + "\n")
