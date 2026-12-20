"""Vertical 9:16 2D-to-3D Isometric Neon Reel explaining Object Detection (IoU, Anchors & NMS).

Contrasts classification vs multi-object localization, animates Intersection over
Union (IoU = Area(∩)/Area(∪)), shows single-stage YOLO grid + anchor boxes, and
visualizes 3D isometric confidence-layered Non-Maximum Suppression (NMS).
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

# Exact IoU sanity check for two 2x2 squares offset by dx=0.5
INTER_EX = 1.5 * 2.0
UNION_EX = 4.0 + 4.0 - INTER_EX
IOU_EX = INTER_EX / UNION_EX
assert abs(IOU_EX - 0.60) < 1e-9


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


class ObjDetIsometricNMS(Scene):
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

        rng = np.random.default_rng(161)
        stars = VGroup()
        for _ in range(42):
            stars.add(Dot([float(rng.uniform(-4.3, 4.3)), float(rng.uniform(-7.6, 7.6)), 0.0],
                          radius=float(rng.uniform(0.012, 0.028)),
                          color=SLATE_DIM, fill_opacity=float(rng.uniform(0.16, 0.40))))
        self.add(stars)

        header = Text("Object Detection & NMS", font=FONT_TITLE, font_size=38, color=CYAN_NEON, weight=BOLD).move_to([0.0, 6.95, 0.0])
        hline = Line([-3.7, 6.42, 0.0], [3.7, 6.42, 0.0], color=BLUE_NEON, stroke_width=1.8, stroke_opacity=0.65)
        self.add(header, hline)

        TOTAL_EST = 54.1
        prog_t = ValueTracker(0.0)
        prog_bg = Line([-3.8, -6.95, 0.0], [3.8, -6.95, 0.0], color=SLATE_DIM, stroke_width=3.5, stroke_opacity=0.30)

        def _prog():
            frac = min(1.0, max(0.005, prog_t.get_value() / TOTAL_EST))
            return Line([-3.8, -6.95, 0.0], [-3.8 + 7.6 * frac, -6.95, 0.0], color=CYAN_NEON, stroke_width=4.0)

        self.add(prog_bg, make_redraw(_prog))

        # ── BEAT 1: Classification vs Multi-Object Detection (10.9s) ──
        mark("beat1_cls_vs_det")
        cap = make_caption_pair(
            "Phát hiện vật thể: Nhận diện + Định vị nhiều đối tượng",
            "Mỗi khung bao dự đoán tọa độ (x, y, w, h) & lớp đối tượng",
            CYAN_NEON,
        )
        pill = make_pill("Đầu ra mỗi vật thể:  [ lớp c,  độ tin cậy p,  (x, y, w, h) ]", CYAN_NEON)
        p1 = ValueTracker(0.0)

        def _build_scene():
            grp = VGroup()
            prog = p1.get_value()
            frame = RoundedRectangle(width=7.4, height=4.5, corner_radius=0.20, fill_color=NAVY_CARD, fill_opacity=0.90, stroke_color=SLATE_DIM, stroke_width=2.0).move_to([0.0, 0.30, 0.0])
            grp.add(frame)

            dets = [
                ("Ô tô 0.96", [-1.6, 0.2], 2.7, 1.9, CYAN_NEON, 0.15),
                ("Người 0.91", [1.7, 0.4], 1.5, 2.8, EMERALD_NEON, 0.45),
                ("Biển báo 0.88", [0.1, 1.7], 1.6, 1.1, GOLD_NEON, 0.70),
            ]
            for label, pos, bw, bh, col, th in dets:
                if prog >= th:
                    b = Rectangle(width=bw, height=bh, fill_color=col, fill_opacity=0.14, stroke_color=col, stroke_width=3.0).move_to([pos[0], pos[1], 0.0])
                    tag = Text(label, font=FONT_MONO, font_size=16, color=col, weight=BOLD).move_to([pos[0], pos[1] + bh / 2.0 + 0.24, 0.0])
                    grp.add(b, tag)
            note = make_pill("Không chỉ 1 nhãn — mà định vị chính xác mọi vật thể!", EMERALD_NEON, y=-3.25, width=7.5, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m1 = make_redraw(_build_scene)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m1), prog_t.animate.set_value(0.8), run_time=0.8)
        play_dt(p1.animate.set_value(1.0), prog_t.animate.set_value(9.7), run_time=8.9, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m1), prog_t.animate.set_value(10.9), run_time=0.6)

        # ── BEAT 2: Interactive IoU Slider (11.1s) ──
        mark("beat2_iou")
        cap = make_caption_pair(
            "Thước đo IoU: Tỷ lệ Phần Giao trên Phần Hợp",
            "Đánh giá độ khớp khung dự đoán & khung chuẩn ∈ [0, 1]",
            EMERALD_NEON,
        )
        pill = make_pill("IoU = Diện tích(B_pred ∩ B_gt) / Diện tích(B_pred ∪ B_gt)", EMERALD_NEON)
        p2 = ValueTracker(0.0)

        def _build_iou():
            grp = VGroup()
            prog = p2.get_value()
            # Ground truth box fixed at (-0.6, 0.4), size 2.6 x 2.6
            gt_x, gt_y, s = -0.6, 0.4, 2.6
            # Predicted box slides from dx=+1.7 toward dx=+0.25
            dx = 1.7 * (1.0 - prog) + 0.22 * prog
            pr_x, pr_y = gt_x + dx, gt_y - 0.15 * (1.0 - prog)

            gt_box = Rectangle(width=s, height=s, fill_color=EMERALD_NEON, fill_opacity=0.18, stroke_color=EMERALD_NEON, stroke_width=3.2).move_to([gt_x, gt_y, 0.0])
            pr_box = Rectangle(width=s, height=s, fill_color=CYAN_NEON, fill_opacity=0.18, stroke_color=CYAN_NEON, stroke_width=3.2).move_to([pr_x, pr_y, 0.0])
            grp.add(gt_box, pr_box)

            # Exact intersection rectangle
            ix0 = max(gt_x - s / 2, pr_x - s / 2)
            ix1 = min(gt_x + s / 2, pr_x + s / 2)
            iy0 = max(gt_y - s / 2, pr_y - s / 2)
            iy1 = min(gt_y + s / 2, pr_y + s / 2)
            iw = max(0.0, ix1 - ix0)
            ih = max(0.0, iy1 - iy0)
            inter = iw * ih
            union = 2.0 * s * s - inter
            iou = inter / union
            if iw > 0.05 and ih > 0.05:
                ib = Rectangle(width=iw, height=ih, fill_color=GOLD_NEON, fill_opacity=0.42, stroke_color=GOLD_NEON, stroke_width=2.0).move_to([(ix0 + ix1) / 2, (iy0 + iy1) / 2, 0.0])
                grp.add(ib)

            grp.add(Text("Khung chuẩn (GT)", font=FONT_SANS, font_size=18, color=EMERALD_NEON, weight=BOLD).move_to([-1.8, 2.15, 0.0]))
            grp.add(Text("Dự đoán (Pred)", font=FONT_SANS, font_size=18, color=CYAN_NEON, weight=BOLD).move_to([1.9, 2.15, 0.0]))

            badge_col = EMERALD_NEON if iou >= 0.50 else ROSE_NEON
            verdict = "Đạt chuẩn!" if iou >= 0.50 else "Chưa khớp"
            stat = make_pill(f"IoU = {iou:.2f}   ({verdict})", badge_col, y=-2.85, width=7.2, height=0.76, font=FONT_MONO, font_size=22)
            grp.add(stat)
            return grp

        m2 = make_redraw(_build_iou)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m2), prog_t.animate.set_value(11.7), run_time=0.8)
        play_dt(p2.animate.set_value(1.0), prog_t.animate.set_value(20.8), run_time=9.1, rate_func=smooth)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m2), prog_t.animate.set_value(22.0), run_time=0.6)

        # ── BEAT 3: YOLO Grid & Multi-Scale Anchor Boxes (10.9s) ──
        mark("beat3_anchors")
        cap = make_caption_pair(
            "YOLO: Lưới ô S×S & Các Khung Neo (Anchor Boxes)",
            "Dự đoán đồng thời độ lệch (tx, ty, tw, th) chỉ trong 1 lượt!",
            ORANGE_NEON,
        )
        pill = make_pill("b_x = σ(t_x) + c_x   |   b_w = p_w · exp(t_w)", ORANGE_NEON)
        p3 = ValueTracker(0.0)

        def _build_grid():
            grp = VGroup()
            prog = p3.get_value()
            # 4x4 grid centered at (0, 0.35)
            cell = 1.25
            for r in range(4):
                for c in range(4):
                    gx = -1.875 + c * cell
                    gy = 2.225 - r * cell
                    is_tgt = (r == 1 and c == 2)
                    sq = Square(
                        side_length=cell,
                        fill_color=GOLD_NEON if is_tgt else NAVY_CARD,
                        fill_opacity=0.22 if is_tgt else 0.70,
                        stroke_color=GOLD_NEON if is_tgt else SLATE_DIM,
                        stroke_width=2.6 if is_tgt else 1.2,
                    ).move_to([gx, gy, 0.0])
                    grp.add(sq)

            # Active cell center (0.625, 0.975) with 3 anchor aspect ratios
            cx, cy = 0.625, 0.975
            grp.add(Dot([cx, cy, 0.0], radius=0.10, color=GOLD_NEON))
            anchors = [
                (1.1, 2.2, CYAN_NEON, 0.15),
                (2.3, 1.2, EMERALD_NEON, 0.45),
                (1.7, 1.7, PURPLE_NEON, 0.72),
            ]
            for aw, ah, col, th in anchors:
                if prog >= th:
                    grp.add(DashedVMobject(Rectangle(width=aw, height=ah, stroke_color=col, stroke_width=2.6).move_to([cx, cy, 0.0]), num_dashes=20))

            note = make_pill("Mỗi ô lưới gánh nhiều khung neo có tỷ lệ rộng/cao khác nhau!", ORANGE_NEON, y=-3.25, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(note)
            return grp

        m3 = make_redraw(_build_grid)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m3), prog_t.animate.set_value(22.8), run_time=0.8)
        play_dt(p3.animate.set_value(1.0), prog_t.animate.set_value(31.7), run_time=8.9, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m3), prog_t.animate.set_value(32.9), run_time=0.6)

        # ── BEAT 4: 3D Isometric Confidence-Layered NMS (9.9s) ──
        mark("beat4_3d_nms")
        cap = make_caption_pair(
            "Lọc NMS 3D Isometric theo Độ tin cậy (Score)",
            "Giữ khung điểm cao nhất (0.95) · Xóa khung trùng IoU > 0.5",
            GOLD_NEON,
        )
        pill = make_pill("NMS: Giữ argmax(score) → Loại mọi khung có IoU > θ_NMS", GOLD_NEON)
        p4 = ValueTracker(0.0)

        def _build_3d_nms():
            grp = VGroup()
            prog = p4.get_value()
            azim = -0.60 + 0.30 * math.sin(prog * math.pi)
            elev = 0.44
            scale = 1.15
            cx, cy = 0.0, -0.35

            # 4 overlapping candidate boxes stacked vertically by confidence score z
            cands = [
                (0.0, 0.0, 1.55, 1.5, 1.1, "0.95 (Giữ)", EMERALD_NEON, True, 0.0),
                (0.20, 0.12, 0.55, 1.5, 1.1, "0.81 (Xóa)", ROSE_NEON, False, 0.35),
                (-0.18, -0.15, -0.45, 1.6, 1.15, "0.68 (Xóa)", ROSE_NEON, False, 0.58),
                (0.15, -0.10, -1.45, 1.45, 1.05, "0.52 (Xóa)", ROSE_NEON, False, 0.78),
            ]
            for bx, by, bz, bw, bh, lbl, col, keep, drop_t in cands:
                dropped = (not keep) and (prog > drop_t)
                alpha = 0.16 if dropped else 0.95
                use_col = SLATE_DIM if dropped else col
                corners = [
                    iso_project(bx - bw, by - bh, bz, azim, elev, scale, cx, cy),
                    iso_project(bx + bw, by - bh, bz, azim, elev, scale, cx, cy),
                    iso_project(bx + bw, by + bh, bz, azim, elev, scale, cx, cy),
                    iso_project(bx - bw, by + bh, bz, azim, elev, scale, cx, cy),
                ]
                grp.add(Polygon(*corners, fill_color=use_col, fill_opacity=0.22 * alpha, stroke_color=use_col, stroke_width=3.0 if keep else 2.0, stroke_opacity=alpha))
                lpos = iso_project(bx + bw + 0.55, by, bz, azim, elev, scale, cx, cy)
                grp.add(Text(lbl, font=FONT_MONO, font_size=16, color=use_col, weight=BOLD, fill_opacity=alpha).move_to([2.95, lpos[1], 0.0]))

            badge = make_pill("Trục cao = Điểm tin cậy → Chỉ giữ 1 khung sắc nét nhất!", GOLD_NEON, y=3.55, width=7.6, height=0.72, font=FONT_SANS, font_size=19)
            grp.add(badge)
            return grp

        m4 = make_redraw(_build_3d_nms)
        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(m4), prog_t.animate.set_value(33.7), run_time=0.8)
        play_dt(p4.animate.set_value(1.0), prog_t.animate.set_value(41.6), run_time=7.9, rate_func=linear)
        wait_dt(0.6)
        play_dt(FadeOut(cap), FadeOut(pill), FadeOut(m4), prog_t.animate.set_value(42.8), run_time=0.6)

        # ── BEAT 5: Summary Card (11.3s) ──
        mark("beat5_summary")
        cap = make_caption_pair(
            "Xương sống của Thị giác Thời gian thực",
            "Từ Faster R-CNN, YOLO cho tới DETR trên xe tự lái",
            CYAN_NEON,
        )
        pill = make_pill("Anchor / Query  +  IoU Loss  +  NMS  =  Định vị chuẩn xác", CYAN_NEON)
        card = RoundedRectangle(width=7.8, height=4.4, corner_radius=0.26, fill_color=NAVY_CARD, fill_opacity=0.95, stroke_color=CYAN_NEON, stroke_width=2.2).move_to([0.0, 0.20, 0.0])
        bullets = VGroup(
            Text("1. Dự đoán đồng thời lớp & tọa độ khung bao (x,y,w,h)", font=FONT_SANS, font_size=21, color=CYAN_NEON, weight=BOLD),
            Text("2. IoU = Giao / Hợp đo chuẩn xác độ khớp hình học", font=FONT_SANS, font_size=21, color=EMERALD_NEON, weight=BOLD),
            Text("3. YOLO dùng lưới ô + khung neo chạy thời gian thực", font=FONT_SANS, font_size=21, color=ORANGE_NEON, weight=BOLD),
            Text("4. NMS loại bỏ mọi khung trùng lặp giữ khung tốt nhất", font=FONT_SANS, font_size=21, color=GOLD_NEON, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        if bullets.width > 7.1:
            bullets.scale_to_fit_width(7.1)
        bullets.move_to(card.get_center())

        play_dt(FadeIn(cap), FadeIn(pill), FadeIn(card), prog_t.animate.set_value(43.6), run_time=0.8)
        for b in bullets:
            play_dt(FadeIn(b, shift=RIGHT * 0.25), prog_t.animate.set_value(t_cursor + 0.7), run_time=0.7)
        wait_dt(7.7)
        prog_t.set_value(TOTAL_EST)
        mark("end")

        out_dir = Path("manim/reels/timelines")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "objdet_isometric_nms.json").write_text(json.dumps(tl, indent=2) + "\n")
