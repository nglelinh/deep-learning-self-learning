"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining CNNs with a 16x16 Pixel Diamond Sword.

Follows the "Nếu bạn ... → bạn có ..." visual arc with real 2D convolutions,
4 neon feature maps tilting smoothly from 2D into a 3D isometric tensor stack,
deep ReLU layers shrinking spatially while growing thicker in depth,
1D flattening -> softmax probability bars (sword / pickaxe / axe),
and a seamless fast-rewind loop back to the 16x16 pixel sword.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from manim import *

# ---------------------------------------------------------------------------
# 1. Global 9:16 Vertical Configuration (1080x1920, deep navy theme)
# ---------------------------------------------------------------------------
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
WHITE_SOFT = "#f1f5f9"
SLATE_DIM = "#64748b"

# ---------------------------------------------------------------------------
# 2. Real 16x16 Pixel-Art Diamond Sword & Verified 2D Convolution Math
# ---------------------------------------------------------------------------
# Legend:
# '.' = empty (0.00), 'o' = dark teal outline (0.28), 'd' = deep cyan blade (0.62),
# 'b' = bright diamond cyan (0.94), 'h' = white-cyan gleam (1.00),
# 'g' = teal cross-guard (0.55), 'w' = brown wood hilt (0.42), 'p' = pommel cyan (0.78)
SWORD_ASCII = [
    ".............ooo",
    "............obho",
    "...........obhbo",
    "..........obhbdo",
    ".........obhbdo.",
    "........obhbdo..",
    ".......obhbdo...",
    "..oo..obhbdo....",
    "..ogoobhbdo.....",
    "...ogghbdo......",
    "....ogggo.......",
    "...owoggo.......",
    "..owwogoo.......",
    ".opwwo..........",
    ".oppo...........",
    ".ooo............",
]
assert len(SWORD_ASCII) == 16 and all(len(r) == 16 for r in SWORD_ASCII)

PALETTE_RGB = {
    ".": "#091124",
    "o": "#0f2d3d",
    "d": "#0891b2",
    "b": "#22d3ee",
    "h": "#cffafe",
    "g": "#14b8a6",
    "w": "#92400e",
    "p": "#38bdf8",
}
INTENSITY_MAP = {
    ".": 0.00,
    "o": 0.28,
    "d": 0.62,
    "b": 0.94,
    "h": 1.00,
    "g": 0.55,
    "w": 0.42,
    "p": 0.78,
}

SWORD_I = np.array([[INTENSITY_MAP[ch] for ch in row] for row in SWORD_ASCII], dtype=np.float64)
assert SWORD_I.shape == (16, 16)
assert 0.0 <= SWORD_I.min() and SWORD_I.max() <= 1.0

# 3x3 local patch on the sword hilt/guard (rows 10..12, cols 3..5)
PATCH_R0, PATCH_C0 = 10, 3
PATCH_INT = np.round(SWORD_I[PATCH_R0:PATCH_R0 + 3, PATCH_C0:PATCH_C0 + 3] * 9).astype(int)

# 4 real 3x3 convolution kernels (Orange, Purple, Cyan, Blue)
KERNELS = [
    # K1 (Orange): Diagonal blade detector
    np.array([[0, -1, 2], [-1, 2, -1], [2, -1, 0]], dtype=np.float64),
    # K2 (Purple): Cross-guard / anti-diagonal detector
    np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]], dtype=np.float64),
    # K3 (Cyan): Outline / Laplacian edge detector
    np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64),
    # K4 (Blue): Bright core / smoothing glow detector
    np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 8.0,
]
KERNEL_COLORS = [ORANGE_NEON, PURPLE_NEON, CYAN_NEON, BLUE_NEON]
KERNEL_NAMES = ["F₁ (Cạnh chéo)", "F₂ (Chuôi kiếm)", "F₃ (Viền nổi)", "F₄ (Khối sáng)"]


def conv2d_valid_relu(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    H, W = img.shape
    kH, kW = kernel.shape
    out = np.zeros((H - kH + 1, W - kW + 1), dtype=np.float64)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(img[i:i + kH, j:j + kW] * kernel)
    out = np.maximum(0.0, out)
    mx = float(out.max())
    return out / mx if mx > 1e-8 else out


FEATURE_MAPS = [conv2d_valid_relu(SWORD_I, k) for k in KERNELS]
for fm in FEATURE_MAPS:
    assert fm.shape == (14, 14)

# Softmax classification probabilities (verified sum = 1.0)
LOGITS = np.array([3.6, 0.45, -0.25], dtype=np.float64)
PROBS = np.exp(LOGITS - LOGITS.max())
PROBS = PROBS / PROBS.sum()
assert abs(float(PROBS.sum()) - 1.0) < 1e-9
CLASS_LABELS = ["sword", "pickaxe", "axe"]
CLASS_COLORS = [CYAN_NEON, PURPLE_NEON, ORANGE_NEON]


# ---------------------------------------------------------------------------
# 3. Helpers: Clean Manim 0.22 Cairo Ghost-Free Redraw & 2D->3D Isometric Proj
# ---------------------------------------------------------------------------
def clear_mobject_points(mob: Mobject) -> None:
    """Prevent Cairo 0.22 ghost artifacts when replacing updater children."""
    for sub in mob.get_family():
        if hasattr(sub, "points"):
            sub.points = np.zeros((0, 3))


def make_redraw(builder):
    """Ghost-free dynamic container for Manim 0.22 Cairo."""
    box = VGroup()

    def _upd(m):
        clear_mobject_points(m)
        m.submobjects = []
        built = builder()
        if isinstance(built, (list, tuple)):
            m.add(*built)
        else:
            m.add(built)

    _upd(box)
    box.add_updater(_upd)
    return box


def iso_project(x: float, y: float, z: float, tilt: float = 1.0,
                azim: float = -0.62, elev: float = 0.56,
                scale: float = 1.0, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """Smoothly blend from flat 2D (tilt=0) to 3D isometric (tilt=1)."""
    # 2D flat coordinates
    x2 = cx + x * scale
    y2 = cy + y * scale

    # 3D rotated coordinates (Z is vertical stack axis, X/Y are plane axes)
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    xr = x * ca - y * sa
    yr = x * sa + y * ca
    x3 = cx + xr * scale
    y3 = cy + (yr * se + z * ce) * scale

    px = (1.0 - tilt) * x2 + tilt * x3
    py = (1.0 - tilt) * y2 + tilt * y3
    return np.array([px, py, 0.0])


def make_starfield(seed: int = 19, count: int = 65) -> VGroup:
    rng = np.random.default_rng(seed)
    stars = VGroup()
    for _ in range(count):
        sx = float(rng.uniform(-4.4, 4.4))
        sy = float(rng.uniform(-7.8, 7.8))
        r = float(rng.uniform(0.012, 0.032))
        op = float(rng.uniform(0.12, 0.42))
        col = rng.choice([CYAN_NEON, BLUE_NEON, PURPLE_NEON, WHITE_SOFT])
        stars.add(Dot([sx, sy, 0], radius=r, color=col, fill_opacity=op, stroke_width=0))
    return stars


def make_caption_pair(line1: str, line2: str, accent: str = CYAN_NEON) -> VGroup:
    t1 = Text(line1, font=FONT_SANS, font_size=29, color=WHITE_SOFT)
    t2 = Text(line2, font=FONT_TITLE, font_size=34, color=accent, weight=BOLD)
    for t in (t1, t2):
        if t.width > 8.1:
            t.scale_to_fit_width(8.1)
    grp = VGroup(t1, t2).arrange(DOWN, buff=0.14)
    grp.move_to([0.0, 6.45, 0.0])
    return grp


def make_formula_pill(expr: str, border_color: str = CYAN_NEON) -> VGroup:
    txt = Text(expr, font=FONT_MONO, font_size=26, color=WHITE_SOFT)
    if txt.width > 7.7:
        txt.scale_to_fit_width(7.7)
    pill = RoundedRectangle(
        corner_radius=0.16,
        width=max(txt.width + 0.55, 3.6),
        height=0.68,
        fill_color=NAVY_CARD,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.8,
        stroke_opacity=0.85,
    )
    txt.move_to(pill.get_center())
    grp = VGroup(pill, txt)
    grp.move_to([0.0, 5.15, 0.0])
    return grp


def build_pixel_sword_grid(cell_size: float = 0.34, center=(0.0, 0.0), show_values: bool = False) -> VGroup:
    """Build the 16x16 pixel-art diamond sword VGroup."""
    grid = VGroup()
    cx, cy = center
    half = 16 * cell_size / 2.0
    for r in range(16):
        for c in range(16):
            ch = SWORD_ASCII[r][c]
            x = cx - half + (c + 0.5) * cell_size
            y = cy + half - (r + 0.5) * cell_size
            col = PALETTE_RGB[ch]
            op = 0.96 if ch != "." else 0.55
            sq = Square(
                side_length=cell_size * 0.94,
                fill_color=col,
                fill_opacity=op,
                stroke_color="#1e3a5f" if ch == "." else "#0e7490",
                stroke_width=0.7,
                stroke_opacity=0.55,
            ).move_to([x, y, 0.0])
            grid.add(sq)
            if show_values and ch != ".":
                val = Text(f"{INTENSITY_MAP[ch]:.1f}", font=FONT_MONO, font_size=11, color=NAVY_BG if ch in ("b", "h") else WHITE_SOFT)
                val.move_to(sq.get_center())
                grid.add(val)
    return grid


def build_feature_plane_2d_or_3d(
    fmap: np.ndarray,
    color: str,
    tilt: float,
    z_height: float,
    center_xy=(0.0, 0.0),
    plane_span: float = 2.6,
    azim: float = -0.62,
    elev: float = 0.56,
    subsample: int = 2,
) -> VGroup:
    """Render a glowing translucent feature map plane projected from 2D->3D isometric."""
    cx, cy = center_xy
    grp = VGroup()
    h = plane_span / 2.0

    # Translucent glowing backing quad
    corners = [
        iso_project(-h, -h, z_height, tilt, azim, elev, 1.0, cx, cy),
        iso_project(h, -h, z_height, tilt, azim, elev, 1.0, cx, cy),
        iso_project(h, h, z_height, tilt, azim, elev, 1.0, cx, cy),
        iso_project(-h, h, z_height, tilt, azim, elev, 1.0, cx, cy),
    ]
    # Outer glow rim + crisp neon border
    grp.add(Polygon(*corners, fill_color=color, fill_opacity=0.14, stroke_color=color, stroke_width=6.0, stroke_opacity=0.22))
    grp.add(Polygon(*corners, fill_color=NAVY_CARD, fill_opacity=0.42, stroke_color=color, stroke_width=2.0, stroke_opacity=0.92))

    # Activated feature pixels (downsampled 7x7 or 14x14 for silky speed)
    H, W = fmap.shape
    step = subsample
    nh, nw = H // step, W // step
    dx = plane_span / nw
    dy = plane_span / nh
    for r in range(nh):
        for c in range(nw):
            val = float(fmap[r * step:(r + 1) * step, c * step:(c + 1) * step].max())
            if val < 0.14:
                continue
            x0 = -h + c * dx + dx * 0.08
            x1 = -h + (c + 1) * dx - dx * 0.08
            y1 = h - r * dy - dy * 0.08
            y0 = h - (r + 1) * dy + dy * 0.08
            pts = [
                iso_project(x0, y0, z_height, tilt, azim, elev, 1.0, cx, cy),
                iso_project(x1, y0, z_height, tilt, azim, elev, 1.0, cx, cy),
                iso_project(x1, y1, z_height, tilt, azim, elev, 1.0, cx, cy),
                iso_project(x0, y1, z_height, tilt, azim, elev, 1.0, cx, cy),
            ]
            grp.add(Polygon(*pts, fill_color=color, fill_opacity=0.22 + 0.72 * val, stroke_width=0))
    return grp


def build_iso_tensor_block(
    span: float,
    depth_slices: int,
    z_base: float,
    slice_gap: float,
    colors: list[str],
    cx: float = 0.0,
    cy: float = 0.0,
    azim: float = -0.62,
    elev: float = 0.56,
) -> VGroup:
    """Build a translucent glowing 3D isometric CNN tensor block (spatial x spatial x channels)."""
    blk = VGroup()
    h = span / 2.0
    for s in range(depth_slices):
        z = z_base + s * slice_gap
        col = colors[s % len(colors)]
        corners = [
            iso_project(-h, -h, z, 1.0, azim, elev, 1.0, cx, cy),
            iso_project(h, -h, z, 1.0, azim, elev, 1.0, cx, cy),
            iso_project(h, h, z, 1.0, azim, elev, 1.0, cx, cy),
            iso_project(-h, h, z, 1.0, azim, elev, 1.0, cx, cy),
        ]
        blk.add(Polygon(
            *corners,
            fill_color=col,
            fill_opacity=0.18 if s < depth_slices - 1 else 0.30,
            stroke_color=col,
            stroke_width=1.4 if s < depth_slices - 1 else 2.2,
            stroke_opacity=0.78 if s < depth_slices - 1 else 0.98,
        ))
    # Vertical glowing edges connecting bottom slice to top slice
    z_top = z_base + (depth_slices - 1) * slice_gap
    for sx, sy in [(-h, -h), (h, -h), (h, h), (-h, h)]:
        p0 = iso_project(sx, sy, z_base, 1.0, azim, elev, 1.0, cx, cy)
        p1 = iso_project(sx, sy, z_top, 1.0, azim, elev, 1.0, cx, cy)
        blk.add(Line(p0, p1, color=colors[0], stroke_width=1.3, stroke_opacity=0.55))
    return blk


# ---------------------------------------------------------------------------
# 4. Main Scene
# ---------------------------------------------------------------------------
class CNNIsometricSwordReel(Scene):
    def construct(self):
        timeline = {}

        def mark(name: str):
            timeline[name] = round(float(self.renderer.time), 2)

        # Ambient deep-navy starfield + bottom progress rail
        stars = make_starfield()
        self.add(stars)

        prog_bg = RoundedRectangle(
            corner_radius=0.05, width=7.2, height=0.09,
            fill_color="#1e293b", fill_opacity=0.65, stroke_width=0,
        ).move_to([0.0, -6.25, 0.0])
        prog_t = ValueTracker(0.0)
        prog_fill = make_redraw(lambda: RoundedRectangle(
            corner_radius=0.05,
            width=max(0.12, 7.2 * prog_t.get_value()),
            height=0.09,
            fill_color=CYAN_NEON, fill_opacity=0.92, stroke_width=0,
        ).move_to(prog_bg.get_center()).align_to(prog_bg, LEFT))
        self.add(prog_bg, prog_fill)

        # ===================================================================
        # BEAT 1: Ảnh là lưới pixel I ∈ [0, 1]^(16×16) — Zoom từ vài ô ra thanh kiếm
        # ===================================================================
        mark("beat1_pixel_grid")
        cap = make_caption_pair("Nếu coi ảnh là lưới pixel…", "bạn có ma trận 16×16", CYAN_NEON)
        formula = make_formula_pill("I ∈ [0, 1]¹⁶ˣ¹⁶", CYAN_NEON)

        sword_full = build_pixel_sword_grid(cell_size=0.36, center=(0.0, -0.35), show_values=False)
        # Start zoomed in tightly on the upper diamond blade
        sword_zoomed = build_pixel_sword_grid(cell_size=0.36, center=(0.0, -0.35), show_values=True)
        sword_zoomed.scale(3.15).shift(LEFT * 3.1 + DOWN * 2.2)

        self.play(
            FadeIn(cap, shift=DOWN * 0.2),
            FadeIn(formula, shift=DOWN * 0.15),
            FadeIn(sword_zoomed),
            prog_t.animate.set_value(0.08),
            run_time=1.0,
        )
        self.wait(0.7)
        # Smooth zoom-out from individual pixels to the entire 16x16 diamond sword
        self.play(
            ReplacementTransform(sword_zoomed, sword_full),
            prog_t.animate.set_value(0.15),
            run_time=2.2,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        # Subtle neon frame around the 16x16 sword
        sword_border = RoundedRectangle(
            corner_radius=0.14, width=16 * 0.36 + 0.18, height=16 * 0.36 + 0.18,
            fill_opacity=0, stroke_color=CYAN_NEON, stroke_width=2.0, stroke_opacity=0.75,
        ).move_to(sword_full.get_center())
        self.play(Create(sword_border), run_time=0.6)
        self.wait(0.5)

        # ===================================================================
        # BEAT 2: Mẫu cục bộ 3×3 trên chuôi kiếm -> kéo lên thành ma trận số nguyên
        # ===================================================================
        mark("beat2_local_patch")
        cap2 = make_caption_pair("Nếu khoanh một vùng 3×3…", "bạn thấy mẫu cục bộ", GOLD_NEON)
        form2 = make_formula_pill("Vùng cục bộ 3×3  (chuôi kiếm)", GOLD_NEON)

        # Position of the 3x3 patch on the sword grid (rows 10..12, cols 3..5)
        cs = 0.36
        half = 16 * cs / 2.0
        px = -half + (PATCH_C0 + 1.5) * cs
        py = -0.35 + half - (PATCH_R0 + 1.5) * cs
        patch_box = Square(
            side_length=3 * cs + 0.06,
            fill_color=GOLD_NEON, fill_opacity=0.18,
            stroke_color=GOLD_NEON, stroke_width=3.2,
        ).move_to([px, py, 0.0])

        # Floating enlarged 3x3 integer matrix on top-right
        mat_grp = VGroup()
        m_cs = 0.72
        mat_center = np.array([2.05, 2.25, 0.0])
        mat_bg = RoundedRectangle(
            corner_radius=0.16, width=3 * m_cs + 0.36, height=3 * m_cs + 0.36,
            fill_color=NAVY_CARD, fill_opacity=0.95,
            stroke_color=GOLD_NEON, stroke_width=2.5,
        ).move_to(mat_center)
        mat_grp.add(mat_bg)
        for r in range(3):
            for c in range(3):
                val = int(PATCH_INT[r, c])
                mx = mat_center[0] + (c - 1) * m_cs
                my = mat_center[1] + (1 - r) * m_cs
                cell = Square(
                    side_length=m_cs * 0.88,
                    fill_color=GOLD_NEON if val > 0 else "#0f172a",
                    fill_opacity=0.12 + 0.06 * val if val > 0 else 0.75,
                    stroke_color=GOLD_NEON, stroke_width=1.2, stroke_opacity=0.65,
                ).move_to([mx, my, 0.0])
                num = Text(str(val), font=FONT_MONO, font_size=26, color=WHITE_SOFT if val > 0 else SLATE_DIM, weight=BOLD)
                num.move_to(cell.get_center())
                mat_grp.add(cell, num)

        ray1 = DashedLine(patch_box.get_corner(UR), mat_bg.get_corner(DL), color=GOLD_NEON, stroke_width=1.8, stroke_opacity=0.75)
        ray2 = DashedLine(patch_box.get_corner(UL), mat_bg.get_corner(UL), color=GOLD_NEON, stroke_width=1.8, stroke_opacity=0.45)

        self.play(
            ReplacementTransform(cap, cap2),
            ReplacementTransform(formula, form2),
            Create(patch_box),
            prog_t.animate.set_value(0.24),
            run_time=1.0,
        )
        self.play(
            Create(ray1), Create(ray2),
            FadeIn(mat_grp, scale=0.6),
            prog_t.animate.set_value(0.30),
            run_time=1.2,
        )
        self.wait(1.2)

        # ===================================================================
        # BEAT 3: Tích chập (Convolution) — Trượt kernel 3×3 qua toàn ảnh
        # ===================================================================
        mark("beat3_convolution")
        cap3 = make_caption_pair("Nếu trượt kernel 3×3 qua ảnh…", "bạn có phép tích chập", ORANGE_NEON)
        form3 = make_formula_pill("(I ∗ K)ᵢⱼ = ∑ᵤ,ᵥ Iᵢ₊ᵤ,ⱼ₊ᵥ · Kᵤᵥ", ORANGE_NEON)

        sword_group = VGroup(sword_full, sword_border)
        self.play(
            FadeOut(mat_grp), FadeOut(ray1), FadeOut(ray2), FadeOut(patch_box),
            ReplacementTransform(cap2, cap3),
            ReplacementTransform(form2, form3),
            sword_group.animate.scale(0.62).move_to([-2.15, -0.35, 0.0]),
            prog_t.animate.set_value(0.36),
            run_time=1.1,
        )

        # Output 14x14 feature map frame on the right (real computed FEATURE_MAPS[0])
        out_center = np.array([2.15, -0.35, 0.0])
        out_span = 3.55
        out_frame = RoundedRectangle(
            corner_radius=0.14, width=out_span + 0.16, height=out_span + 0.16,
            fill_color=NAVY_CARD, fill_opacity=0.85,
            stroke_color=ORANGE_NEON, stroke_width=2.2,
        ).move_to(out_center)
        lbl_in = Text("Ảnh đầu vào I", font=FONT_SANS, font_size=22, color=CYAN_NEON).next_to(sword_group, DOWN, buff=0.22)
        lbl_out = Text("Feature Map  I ∗ K", font=FONT_SANS, font_size=22, color=ORANGE_NEON).next_to(out_frame, DOWN, buff=0.22)
        self.play(FadeIn(out_frame), FadeIn(lbl_in), FadeIn(lbl_out), run_time=0.6)

        # Sweep kernel across 7x7 coarse stride (49 real steps) smoothly driven by ValueTracker
        sweep_t = ValueTracker(0.0)
        fm0 = FEATURE_MAPS[0]
        in_span = sword_group.width - 0.10
        in_center = sword_group.get_center()

        def build_conv_sweep():
            g = VGroup()
            prog = sweep_t.get_value()
            total_cells = 49  # 7x7 visual sweep across 14x14 feature map
            idx_max = int(min(total_cells - 1, math.floor(prog * total_cells)))
            cell_w = out_span / 7.0
            for idx in range(idx_max + 1):
                rr, cc = divmod(idx, 7)
                val = float(fm0[rr * 2:rr * 2 + 2, cc * 2:cc * 2 + 2].max())
                ox = out_center[0] - out_span / 2.0 + (cc + 0.5) * cell_w
                oy = out_center[1] + out_span / 2.0 - (rr + 0.5) * cell_w
                if val > 0.06:
                    g.add(Square(
                        side_length=cell_w * 0.88,
                        fill_color=ORANGE_NEON,
                        fill_opacity=0.15 + 0.82 * val,
                        stroke_width=0,
                    ).move_to([ox, oy, 0.0]))

            # Active kernel window on input & glowing beam to output cell
            cur_r, cur_c = divmod(idx_max, 7)
            k_size = in_span * (3.0 / 16.0)
            kx = in_center[0] - in_span / 2.0 + (cur_c * 2 + 1.5) * (in_span / 16.0)
            ky = in_center[1] + in_span / 2.0 - (cur_r * 2 + 1.5) * (in_span / 16.0)
            kbox = Square(
                side_length=k_size,
                fill_color=ORANGE_NEON, fill_opacity=0.28,
                stroke_color=GOLD_NEON, stroke_width=2.6,
            ).move_to([kx, ky, 0.0])
            ox = out_center[0] - out_span / 2.0 + (cur_c + 0.5) * cell_w
            oy = out_center[1] + out_span / 2.0 - (cur_r + 0.5) * cell_w
            odot = Square(
                side_length=cell_w * 0.94,
                fill_color=GOLD_NEON, fill_opacity=0.45,
                stroke_color=WHITE_SOFT, stroke_width=2.0,
            ).move_to([ox, oy, 0.0])
            beam = Line([kx + k_size / 2, ky, 0], [ox - cell_w / 2, oy, 0],
                        color=GOLD_NEON, stroke_width=2.2, stroke_opacity=0.8)
            g.add(kbox, beam, odot)
            return g

        sweep_mob = make_redraw(build_conv_sweep)
        self.add(sweep_mob)
        self.play(
            sweep_t.animate.set_value(0.999),
            prog_t.animate.set_value(0.50),
            run_time=3.6,
            rate_func=linear,
        )
        self.wait(0.5)

        # ===================================================================
        # BEAT 4: 4 Bộ lọc khác nhau -> 4 Feature Maps (Cam, Tím, Cyan, Xanh dương)
        # ===================================================================
        mark("beat4_four_feature_maps")
        cap4 = make_caption_pair("Nếu dùng 4 bộ lọc khác nhau…", "bạn có 4 bản đồ đặc trưng", PURPLE_NEON)
        form4 = make_formula_pill("F_c = I ∗ K_c   (c = 1, 2, 3, 4)", PURPLE_NEON)

        sweep_mob.clear_updaters()
        self.play(
            FadeOut(sword_group), FadeOut(out_frame), FadeOut(lbl_in), FadeOut(lbl_out), FadeOut(sweep_mob),
            ReplacementTransform(cap3, cap4),
            ReplacementTransform(form3, form4),
            prog_t.animate.set_value(0.54),
            run_time=0.8,
        )

        # 4 planes start in a 2x2 flat 2D grid, then tilt to 3D isometric & stack!
        tilt_tr = ValueTracker(0.0)
        stack_tr = ValueTracker(0.0)
        azim_tr = ValueTracker(-0.62)

        grid_positions = [
            (-1.95, 1.55),   # Orange (top-left)
            (1.95, 1.55),    # Purple (top-right)
            (-1.95, -1.85),  # Cyan (bottom-left)
            (1.95, -1.85),   # Blue (bottom-right)
        ]
        # Stack z-heights when stacked into 3D tensor F = [F1, F2, F3, F4]
        stack_zs = [-1.5, -0.5, 0.5, 1.5]

        def build_four_planes():
            tilt = tilt_tr.get_value()
            st = stack_tr.get_value()
            az = azim_tr.get_value()
            grp = VGroup()
            for idx in range(4):
                gx, gy = grid_positions[idx]
                cx = (1.0 - st) * gx + st * 0.0
                cy = (1.0 - st) * gy + st * (-0.35)
                zh = st * stack_zs[idx]
                span = (1.0 - st) * 2.65 + st * 3.25
                plane = build_feature_plane_2d_or_3d(
                    FEATURE_MAPS[idx],
                    KERNEL_COLORS[idx],
                    tilt=tilt,
                    z_height=zh,
                    center_xy=(cx, cy),
                    plane_span=span,
                    azim=az,
                    elev=0.56,
                    subsample=2,
                )
                grp.add(plane)
                if st < 0.25:
                    lbl = Text(KERNEL_NAMES[idx], font=FONT_SANS, font_size=20, color=KERNEL_COLORS[idx])
                    lbl.set_opacity(max(0.0, 1.0 - st * 4.0))
                    lbl.move_to([cx, cy - span / 2.0 - 0.30, 0.0])
                    grp.add(lbl)
            return grp

        four_planes = make_redraw(build_four_planes)
        self.play(FadeIn(four_planes, scale=0.88), prog_t.animate.set_value(0.60), run_time=1.2)
        self.wait(1.3)

        # ===================================================================
        # BEAT 5: Nghiêng 2D -> 3D Isometric & Xếp chồng thành Khối Tensor 3D
        # ===================================================================
        mark("beat5_3d_isometric_stack")
        cap5 = make_caption_pair("Nếu xếp chồng 4 bản đồ 2D…", "bạn có khối tensor 3D", CYAN_NEON)
        form5 = make_formula_pill("F = [F₁, F₂, F₃, F₄]  ∈ ℝ¹⁴ˣ¹⁴ˣ⁴", CYAN_NEON)

        self.play(
            ReplacementTransform(cap4, cap5),
            ReplacementTransform(form4, form5),
            tilt_tr.animate.set_value(1.0),
            prog_t.animate.set_value(0.66),
            run_time=1.8,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.play(
            stack_tr.animate.set_value(1.0),
            azim_tr.animate.set_value(-0.48),
            prog_t.animate.set_value(0.72),
            run_time=1.8,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.wait(0.7)

        # ===================================================================
        # BEAT 6: Xếp nhiều lớp sâu F^(ℓ+1) = ReLU(F^(ℓ) ∗ K^(ℓ))
        # Nhỏ dần theo không gian, dày dần theo chiều sâu (Cạnh -> Hình -> Hoa văn -> 3D)
        # ===================================================================
        mark("beat6_deep_layers")
        cap6 = make_caption_pair("Nếu xếp chồng nhiều lớp sâu…", "mạng học từ cạnh đến vật thể", BLUE_NEON)
        form6 = make_formula_pill("F^(ℓ+1) = ReLU(F^(ℓ) ∗ K^(ℓ))", BLUE_NEON)

        four_planes.clear_updaters()

        # Build 4-layer vertical 3D isometric CNN tower
        tower_scroll = ValueTracker(0.0)
        tower_azim = ValueTracker(-0.55)

        layers_spec = [
            # (span, slices, slice_gap, z_base, colors, label_l, label_r)
            (2.80, 4,  0.18, -3.45, [ORANGE_NEON, PURPLE_NEON, CYAN_NEON, BLUE_NEON], "14×14×4",  "Cạnh & góc"),
            (2.15, 6,  0.15, -1.55, [CYAN_NEON, BLUE_NEON, PURPLE_NEON],            "10×10×8",  "Hình dạng"),
            (1.55, 8,  0.13,  0.40, [BLUE_NEON, PURPLE_NEON, EMERALD_NEON],         "6×6×16",   "Hoa văn"),
            (1.00, 11, 0.11,  2.35, [PURPLE_NEON, CYAN_NEON, GOLD_NEON],            "3×3×32",   "Khái niệm 3D"),
        ]

        def build_deep_tower():
            sc = tower_scroll.get_value()
            az = tower_azim.get_value()
            grp = VGroup()
            for idx, (span, sl, gap, zb, cols, dim_txt, sem_txt) in enumerate(layers_spec):
                y_off = -0.30 - sc * 0.65
                blk = build_iso_tensor_block(
                    span=span, depth_slices=sl, z_base=zb, slice_gap=gap,
                    colors=cols, cx=-0.55, cy=y_off, azim=az, elev=0.56,
                )
                grp.add(blk)
                # Label on the right side of each layer
                mid_p = iso_project(span / 2.0 + 0.35, 0.0, zb + sl * gap * 0.45, 1.0, az, 0.56, 1.0, -0.55, y_off)
                t_sem = Text(sem_txt, font=FONT_SANS, font_size=22, color=cols[0], weight=BOLD)
                t_dim = Text(dim_txt, font=FONT_MONO, font_size=18, color=WHITE_SOFT)
                lbl_blk = VGroup(t_sem, t_dim).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
                lbl_blk.move_to([2.45, mid_p[1], 0.0])
                grp.add(lbl_blk)
                # Glowing upward flow arrow to next layer
                if idx < len(layers_spec) - 1:
                    next_zb = layers_spec[idx + 1][3]
                    p_top = iso_project(0.0, 0.0, zb + sl * gap + 0.08, 1.0, az, 0.56, 1.0, -0.55, y_off)
                    p_bot = iso_project(0.0, 0.0, next_zb - 0.10, 1.0, az, 0.56, 1.0, -0.55, y_off)
                    grp.add(Arrow(p_top, p_bot, buff=0.05, color=GOLD_NEON, stroke_width=2.5, max_tip_length_to_length_ratio=0.35))
            return grp

        deep_tower = make_redraw(build_deep_tower)
        self.play(
            FadeOut(four_planes, shift=DOWN * 0.4),
            FadeIn(deep_tower, shift=UP * 0.35),
            ReplacementTransform(cap5, cap6),
            ReplacementTransform(form5, form6),
            prog_t.animate.set_value(0.79),
            run_time=1.3,
        )
        # Smooth 3D orbit + vertical camera scroll up the deep layers
        self.play(
            tower_scroll.animate.set_value(1.0),
            tower_azim.animate.set_value(-0.28),
            prog_t.animate.set_value(0.85),
            run_time=3.2,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.wait(0.5)

        # ===================================================================
        # BEAT 7: Làm phẳng 10 nút 1D -> Biểu đồ xác suất p(sword | I) & Tua ngược
        # ===================================================================
        mark("beat7_classify_and_rewind")
        cap7 = make_caption_pair("Nếu làm phẳng & phân loại…", "mạng nhận ra thanh kiếm!", EMERALD_NEON)
        form7 = make_formula_pill("p(sword | I) = 94%   (Softmax)", EMERALD_NEON)

        deep_tower.clear_updaters()

        # 10 flattened 1D neuron nodes
        nodes = VGroup()
        node_xs = np.linspace(-3.4, 3.4, 10)
        node_y = 2.65
        node_vals = [0.92, 0.35, 0.85, 0.18, 0.96, 0.64, 0.28, 0.88, 0.45, 0.79]
        for x, nv in zip(node_xs, node_vals):
            dot = Circle(
                radius=0.22,
                fill_color=CYAN_NEON if nv > 0.6 else PURPLE_NEON,
                fill_opacity=0.25 + 0.70 * nv,
                stroke_color=WHITE_SOFT, stroke_width=1.6,
            ).move_to([x, node_y, 0.0])
            nodes.add(dot)
        flat_lbl = Text("Flatten  (10 nút đặc trưng 1D)", font=FONT_SANS, font_size=21, color=CYAN_NEON).next_to(nodes, UP, buff=0.22)

        # Softmax probability bar chart (sword, pickaxe, axe)
        bar_ys = [-0.25, -1.65, -3.05]
        bar_max_w = 5.2
        bar_x0 = -1.65
        prob_card = RoundedRectangle(
            corner_radius=0.22, width=8.1, height=4.55,
            fill_color=NAVY_CARD, fill_opacity=0.90,
            stroke_color=CYAN_NEON, stroke_width=2.0, stroke_opacity=0.75,
        ).move_to([0.0, -1.65, 0.0])

        synapses = VGroup()
        for nd in nodes:
            for by, col in zip(bar_ys, CLASS_COLORS):
                synapses.add(Line(
                    nd.get_bottom(), [bar_x0 - 0.15, by, 0.0],
                    color=col, stroke_width=1.0, stroke_opacity=0.20,
                ))

        bar_t = ValueTracker(0.0)

        def build_prob_bars():
            bt = bar_t.get_value()
            g = VGroup()
            for lbl, prob, by, col in zip(CLASS_LABELS, PROBS, bar_ys, CLASS_COLORS):
                name_t = Text(lbl, font=FONT_MONO, font_size=26, color=col, weight=BOLD)
                name_t.move_to([-2.95, by, 0.0])
                track = RoundedRectangle(
                    corner_radius=0.14, width=bar_max_w, height=0.58,
                    fill_color="#0f172a", fill_opacity=0.9,
                    stroke_color=col, stroke_width=1.2, stroke_opacity=0.45,
                ).move_to([bar_x0 + bar_max_w / 2.0, by, 0.0])
                w_now = max(0.14, bar_max_w * float(prob) * bt)
                fill = RoundedRectangle(
                    corner_radius=0.14, width=w_now, height=0.58,
                    fill_color=col, fill_opacity=0.88, stroke_width=0,
                ).move_to(track.get_center()).align_to(track, LEFT)
                pct_val = int(round(float(prob) * 100 * bt))
                pct_t = Text(f"{pct_val}%", font=FONT_MONO, font_size=24, color=WHITE_SOFT, weight=BOLD)
                pct_t.next_to(fill, RIGHT, buff=0.16)
                if pct_t.get_right()[0] > 3.85:
                    pct_t.move_to(fill.get_right() + LEFT * 0.55)
                g.add(name_t, track, fill, pct_t)
            return g

        prob_bars = make_redraw(build_prob_bars)

        self.play(
            FadeOut(deep_tower, scale=0.65, shift=UP * 0.6),
            ReplacementTransform(cap6, cap7),
            ReplacementTransform(form6, form7),
            FadeIn(nodes, shift=DOWN * 0.3),
            FadeIn(flat_lbl),
            FadeIn(prob_card),
            FadeIn(synapses),
            prog_t.animate.set_value(0.90),
            run_time=1.2,
        )
        self.add(prob_bars)
        self.play(
            bar_t.animate.set_value(1.0),
            prog_t.animate.set_value(0.96),
            run_time=1.8,
            rate_func=rate_functions.ease_out_cubic,
        )
        # Highlight winner bar with neon pulse
        winner_ring = RoundedRectangle(
            corner_radius=0.18, width=7.55, height=0.95,
            fill_opacity=0, stroke_color=EMERALD_NEON, stroke_width=3.0,
        ).move_to([0.0, bar_ys[0], 0.0])
        self.play(Create(winner_ring), run_time=0.5)
        self.wait(1.3)

        # ===================================================================
        # SEAMLESS FAST-REWIND LOOP back to the 16x16 pixel diamond sword
        # ===================================================================
        mark("beat8_fast_rewind")
        prob_bars.clear_updaters()
        rewind_cap = make_caption_pair("Từ pixel đến hiểu biết…", "Mạng Nơ-ron Tích chập (CNN)", CYAN_NEON)
        rewind_form = make_formula_pill("I ∈ [0, 1]¹⁶ˣ¹⁶  →  p(sword | I)", CYAN_NEON)

        sword_return = build_pixel_sword_grid(cell_size=0.36, center=(0.0, -0.35), show_values=False)
        sword_return_border = RoundedRectangle(
            corner_radius=0.14, width=16 * 0.36 + 0.18, height=16 * 0.36 + 0.18,
            fill_opacity=0, stroke_color=CYAN_NEON, stroke_width=2.2, stroke_opacity=0.85,
        ).move_to(sword_return.get_center())

        self.play(
            FadeOut(nodes), FadeOut(flat_lbl), FadeOut(prob_card),
            FadeOut(synapses), FadeOut(prob_bars), FadeOut(winner_ring),
            ReplacementTransform(cap7, rewind_cap),
            ReplacementTransform(form7, rewind_form),
            FadeIn(sword_return, scale=0.45),
            FadeIn(sword_return_border, scale=0.45),
            prog_t.animate.set_value(1.0),
            run_time=1.4,
            rate_func=rate_functions.ease_in_out_expo,
        )
        self.wait(1.0)
        mark("end")

        # Save scene timeline JSON
        tl_path = Path(__file__).resolve().parent / "timelines" / "cnn_isometric_sword.json"
        tl_path.parent.mkdir(parents=True, exist_ok=True)
        tl_path.write_text(json.dumps(timeline, indent=2, ensure_ascii=False), encoding="utf-8")
