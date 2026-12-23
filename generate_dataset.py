"""
Synthetic training-set generator for the Pantry "Guest Survey" form.

Takes the blank form in source_data/ and draws hand-made answer marks on it
(tick, circle, underline, cross, filled bullet, ...), then applies scan/photo
style augmentation and saves low-resolution images with labels.

Outputs (in training_data/):
  forms/images/form_XXXX.png   full form, low-res (default 384x512)
  forms/labels.csv             one row per form: chosen option per question,
                               mark style per question, 26 binary option columns, split
  forms/annotations.json       per-form option bounding boxes (in low-res pixel coords),
                               marked flag and style for each option
  crops/{train,val,test}/{marked,unmarked}/*.png
                               per-option line crops (default 256x32, letterboxed), ready for
                               torchvision ImageFolder / keras image_dataset_from_directory
  crops/crops_labels.csv       crop file -> form, question, option, marked, style

Usage:  python3 generate_dataset.py [--n 1000] [--seed 42]
"""
import argparse
import csv
import json
import math
import os
import random

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "source_data", "pantry_data.jpeg")
OUT = os.path.join(ROOT, "training_data")

# ---------------------------------------------------------------------------
# Form layout (pixel coords in the 764x1024 source image).
# Each option: (y_top, y_bottom, x_bullet, x_text_end)
# ---------------------------------------------------------------------------
QUESTIONS = {
    "q1_location": [(161, 174, 174, 477), (182, 197, 174, 603), (204, 219, 174, 481)],
    "q2_affiliation": [(272, 286, 173, 452), (296, 307, 173, 348), (318, 329, 173, 279),
                       (340, 351, 173, 333)],
    "q3_visited_before": [(405, 416, 172, 289), (428, 442, 172, 301)],
    "q4_gender": [(496, 507, 171, 220), (521, 530, 171, 237), (542, 553, 171, 225),
                  (564, 575, 171, 344)],
    "q5_race": [(630, 642, 170, 431), (656, 665, 170, 224), (676, 690, 169, 375),
                (700, 712, 169, 319), (719, 735, 168, 491), (747, 758, 167, 223),
                (768, 782, 167, 357), (794, 806, 166, 222), (817, 831, 166, 346)],
    "q6_age": [(892, 904, 164, 214), (914, 926, 164, 224), (937, 950, 164, 209),
               (961, 974, 163, 347)],
}
OPTION_TEXT = {
    "q1_location": ["Walb Student Union", "Kettler Campus Pantry", "Student Housing"],
    "q2_affiliation": ["Purdue Fort Wayne Student", "IU Fort Wayne Student", "Faculty/Staff",
                       "Community Member"],
    "q3_visited_before": ["First time visit", "Returning guest"],
    "q4_gender": ["Male", "Female", "Other", "Prefer not to answer"],
    "q5_race": ["American Indian or Alaska Native", "Asian", "Black or African American",
                "Hispanic or Latino", "Native Hawaiian or Other Pacific Islander", "White",
                "Two or more ethnicities", "Other", "Prefer not to answer"],
    "q6_age": ["0-18", "19-59", "60+", "Prefer not to answer"],
}

MARK_STYLES = ["tick", "circle", "underline", "cross", "fill_bullet", "tick_end", "circle_bullet",
               "slash", "scribble", "highlight", "box", "checkbox", "arrow", "star", "dot",
               "double_tick", "multi_circle", "bracket", "half_circle", "margin_tick"]
STYLE_WEIGHTS = [0.15, 0.14, 0.11, 0.06, 0.05, 0.04, 0.04, 0.03, 0.02, 0.05, 0.05, 0.04, 0.04,
                 0.03, 0.03, 0.02, 0.03, 0.03, 0.02, 0.02]
# Highlighter colours (BGR): yellow, green, pink, orange, blue
HIGHLIGHTERS = [(60, 245, 250), (90, 240, 140), (200, 140, 250), (60, 190, 250), (250, 210, 120)]
# Marks that are NOT answers (labelled unmarked): a choice scribbled out, a faint erased mark
NEG_STYLES = ["cancelled", "erased"]

# Pen colours in BGR: black, dark blue, blue, pencil gray, red-ish, green-ish (rare)
INKS = [((25, 25, 25), 0.30), ((110, 40, 20), 0.22), ((170, 60, 30), 0.20),
        ((95, 95, 95), 0.13), ((40, 40, 160), 0.09), ((50, 110, 40), 0.06)]


def rnd(a, b):
    return random.uniform(a, b)


def pick(items, weights):
    return random.choices(items, weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# Hand-drawn stroke helpers. Everything is drawn into a float "ink" mask at
# 2x supersampling so strokes come out anti-aliased.
# ---------------------------------------------------------------------------
SS = 2  # supersampling factor


def wobble(pts, amp, freq=None):
    """Add low-frequency hand tremor perpendicular-ish to a polyline."""
    pts = np.asarray(pts, dtype=np.float32)
    n = len(pts)
    if n < 2 or amp <= 0:
        return pts
    freq = freq or rnd(1.0, 3.0)
    t = np.linspace(0, 1, n)
    ph1, ph2 = rnd(0, 6.28), rnd(0, 6.28)
    dx = amp * (np.sin(2 * np.pi * freq * t + ph1) + 0.4 * np.random.randn(n) * 0.3)
    dy = amp * (np.sin(2 * np.pi * freq * 1.3 * t + ph2) + 0.4 * np.random.randn(n) * 0.3)
    # smooth the random part
    k = 5
    if n > k:
        ker = np.ones(k) / k
        dx = np.convolve(dx, ker, mode="same")
        dy = np.convolve(dy, ker, mode="same")
    return pts + np.stack([dx, dy], 1)


def draw_poly(mask, pts, width, pressure=True):
    """Draw a polyline with optionally varying width (pen pressure)."""
    pts = np.asarray(pts, dtype=np.float32) * SS
    n = len(pts)
    if n < 2:
        return
    if pressure:
        prof = np.sin(np.linspace(0.15, np.pi - 0.15, n - 1)) * rnd(0.3, 0.6) + rnd(0.6, 0.9)
    else:
        prof = np.ones(n - 1)
    for i in range(n - 1):
        w = max(1, int(round(width * SS * prof[i])))
        p1 = tuple(int(round(v)) for v in pts[i])
        p2 = tuple(int(round(v)) for v in pts[i + 1])
        cv2.line(mask, p1, p2, 1.0, w, lineType=cv2.LINE_AA)


def bezier(p0, p1, p2, n=30):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def mark_tick(mask, cx, cy, size, width):
    s = size * rnd(0.8, 1.25)
    ang = math.radians(rnd(-15, 15))
    # short down-stroke then long up-stroke
    a = np.array([-0.45 * s, -0.05 * s])
    b = np.array([-0.05 * s + rnd(-2, 2), 0.45 * s])
    c = np.array([0.65 * s * rnd(0.8, 1.3), -0.9 * s * rnd(0.8, 1.3)])
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    mid1 = (a + b) / 2 + np.array([rnd(-2, 2), rnd(-2, 2)])
    mid2 = (b + c) / 2 + np.array([rnd(-3, 3), rnd(-3, 3)])
    seg1 = bezier(a, mid1, b, 12)
    seg2 = bezier(b, mid2, c, 22)
    pts = np.vstack([seg1, seg2]) @ rot.T + np.array([cx, cy])
    draw_poly(mask, wobble(pts, rnd(0.2, 0.8)), width)


def mark_cross(mask, cx, cy, size, width):
    s = size * rnd(0.7, 1.2)
    for sgn in (1, -1):
        p0 = np.array([cx - s / 2 + rnd(-2, 2), cy - sgn * s / 2 + rnd(-2, 2)])
        p1 = np.array([cx + s / 2 + rnd(-2, 2), cy + sgn * s / 2 + rnd(-2, 2)])
        pts = np.linspace(p0, p1, 15)
        draw_poly(mask, wobble(pts, rnd(0.2, 0.7)), width)


def mark_slash(mask, cx, cy, size, width):
    s = size * rnd(0.8, 1.3)
    p0 = np.array([cx - s * 0.35, cy + s * 0.55])
    p1 = np.array([cx + s * 0.35, cy - s * 0.55])
    draw_poly(mask, wobble(np.linspace(p0, p1, 15), rnd(0.2, 0.6)), width)


def mark_ellipse(mask, cx, cy, rx, ry, width):
    start = rnd(0, 2 * np.pi)
    sweep = 2 * np.pi * rnd(0.88, 1.25)  # open loops and overshoots
    n = int(max(40, (rx + ry) / 2))
    t = np.linspace(start, start + sweep, n)
    tilt = math.radians(rnd(-6, 6))
    # radius drifts (spiral-ish) so the ends don't meet perfectly
    drift = np.linspace(1.0, rnd(0.9, 1.12), n)
    x = rx * drift * np.cos(t)
    y = ry * drift * np.sin(t)
    xr = x * math.cos(tilt) - y * math.sin(tilt)
    yr = x * math.sin(tilt) + y * math.cos(tilt)
    pts = np.stack([xr + cx, yr + cy], 1)
    draw_poly(mask, wobble(pts, rnd(0.5, 2.0)), width)


def mark_underline(mask, x0, x1, y, width):
    n = max(15, int((x1 - x0) / 6))
    slope = rnd(-0.04, 0.04)
    xs = np.linspace(x0, x1, n)
    ys = y + slope * (xs - x0)
    if random.random() < 0.15:  # wavy underline
        ys = ys + rnd(1, 2) * np.sin(np.linspace(0, rnd(6, 14), n))
    pts = np.stack([xs, ys], 1)
    draw_poly(mask, wobble(pts, rnd(0.2, 0.9)), width)
    if random.random() < 0.15:  # double underline
        draw_poly(mask, wobble(pts + np.array([rnd(-4, 4), rnd(3, 5)]), rnd(0.2, 0.9)), width)


def mark_fill(mask, cx, cy, r, width):
    # scribbled-in dot over the bullet
    for _ in range(random.randint(3, 7)):
        ang = rnd(0, np.pi)
        L = r * rnd(0.8, 1.4)
        p0 = np.array([cx - L * math.cos(ang), cy - L * math.sin(ang)])
        p1 = np.array([cx + L * math.cos(ang), cy + L * math.sin(ang)])
        draw_poly(mask, np.linspace(p0, p1, 6), width, pressure=False)
    cv2.circle(mask, (int(cx * SS), int(cy * SS)), int(r * 0.8 * SS), 1.0, -1, cv2.LINE_AA)


def mark_scribble(mask, cx, cy, size, width):
    n = random.randint(4, 8)
    xs = cx + np.linspace(-size, size, n * 2) * rnd(0.5, 1.0)
    ys = cy + np.array([(-1) ** i for i in range(n * 2)]) * size * rnd(0.25, 0.5)
    pts = []
    for i in range(len(xs) - 1):
        pts.append(bezier((xs[i], ys[i]), ((xs[i] + xs[i + 1]) / 2, ys[i] * 1.0),
                          (xs[i + 1], ys[i + 1]), 6))
    draw_poly(mask, wobble(np.vstack(pts), 0.5), width)


def mark_rect(mask, x0, y0, x1, y1, width):
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        a = np.array(a) + np.array([rnd(-2, 2), rnd(-2, 2)])
        b = np.array(b) + np.array([rnd(-2, 2), rnd(-2, 2)])
        pts.append(np.linspace(a, b, max(6, int(np.linalg.norm(b - a) / 6))))
    pts = np.vstack(pts)
    if random.random() < 0.6:  # overshoot / open corner
        pts = np.vstack([pts, pts[1:random.randint(3, 8)]])
    draw_poly(mask, wobble(pts, rnd(0.3, 1.2)), width)


def mark_arrow(mask, tip_x, tip_y, width):
    L = rnd(18, 40)
    ang = math.radians(rnd(-35, 35))  # arrow comes from the left, slightly up/down
    tail = np.array([tip_x - L * math.cos(ang), tip_y - L * math.sin(ang)])
    tip = np.array([tip_x, tip_y])
    mid = (tail + tip) / 2 + np.array([rnd(-3, 3), rnd(-5, 5)])
    draw_poly(mask, wobble(bezier(tail, mid, tip, 20), rnd(0.2, 0.6)), width)
    hl = rnd(5, 9)
    for da in (math.radians(rnd(25, 40)), -math.radians(rnd(25, 40))):
        a = ang + math.pi + da
        end = tip + hl * np.array([math.cos(a), math.sin(a)])
        draw_poly(mask, np.linspace(tip, end, 6), width, pressure=False)


def mark_star(mask, cx, cy, size, width):
    if random.random() < 0.5:  # asterisk
        for k in range(random.choice([3, 4])):
            a = math.pi * k / random.choice([3, 4]) + rnd(-0.2, 0.2)
            d = np.array([math.cos(a), math.sin(a)]) * size / 2
            draw_poly(mask, np.linspace([cx, cy] - d, [cx, cy] + d, 6), width, pressure=False)
    else:  # five-point star in one stroke
        pts = []
        for k in range(6):
            a = -math.pi / 2 + k * 4 * math.pi / 5
            pts.append([cx + size / 2 * math.cos(a) + rnd(-1, 1), cy + size / 2 * math.sin(a) + rnd(-1, 1)])
        pts = np.vstack([np.linspace(pts[i], pts[i + 1], 6) for i in range(5)])
        draw_poly(mask, wobble(pts, 0.3), width)


def mark_bracket(mask, x, y0, y1, width, side=1):
    """'[' (side=1) or ']' (side=-1) style bracket spanning the row."""
    d = side * rnd(3, 6)
    pts = np.vstack([np.linspace([x + d, y0], [x, y0 + 1], 4),
                     np.linspace([x, y0 + 1], [x, y1 - 1], 10),
                     np.linspace([x, y1 - 1], [x + d, y1], 4)])
    draw_poly(mask, wobble(pts, 0.3), width)


def mark_shade(mask, x0, y0, x1, y1, width):
    """Diagonal hatching / back-and-forth shading over the text."""
    step = rnd(4, 8)
    pts = []
    x = x0
    up = True
    while x < x1:
        pts.append([x + rnd(-1, 1), (y0 if up else y1) + rnd(-1, 1)])
        x += step
        up = not up
    if len(pts) > 1:
        draw_poly(mask, np.vstack([np.linspace(pts[i], pts[i + 1], 4) for i in range(len(pts) - 1)]),
                  max(1.0, width * 0.7), pressure=False)


def draw_highlight(hl, opt):
    y0, y1, xb, xe = opt
    h = (y1 - y0) * rnd(1.0, 1.5)
    x0, x1 = xb + rnd(-4, 12), xe + rnd(-10, 8)
    cy = (y0 + y1) / 2 + rnd(-2, 2)
    pts = np.linspace([x0, cy], [x1, cy + rnd(-3, 3)], 20)
    pts = wobble(pts, rnd(0.3, 1.0))
    for i in range(len(pts) - 1):
        p1 = tuple(int(v * SS) for v in pts[i])
        p2 = tuple(int(v * SS) for v in pts[i + 1])
        cv2.line(hl, p1, p2, 1.0, int(h * SS), lineType=cv2.LINE_AA)


def draw_negative(mask, faint, style, opt, width):
    """Draw a non-answer on this option. 'cancelled': a mark then heavily scribbled out.
    'erased': a faint ghost of a pencil mark (goes into the low-opacity layer)."""
    first = random.choice(["tick", "circle", "underline", "cross", "fill_bullet"])
    if style == "cancelled":
        draw_mark(mask, first, opt, width)
        y0, y1, xb, xe = opt
        x1 = xe + 6 if first in ("circle", "underline") else xb + 14
        if random.random() < 0.5:
            mark_shade(mask, xb - 12, y0 - 4, x1, y1 + 4, width * 1.6)
            mark_shade(mask, xb - 10, y0 - 3, x1, y1 + 3, width * 1.6)
        else:  # strike through with zig-zags
            mark_scribble(mask, (xb - 10 + x1) / 2, (y0 + y1) / 2, max(10, (x1 - xb) / 2), width * 1.4)
    else:
        draw_mark(faint, first, opt, width)


def draw_mark(mask, style, opt, width, hl=None):
    y0, y1, xb, xe = opt
    h = y1 - y0
    cy = (y0 + y1) / 2
    bx = xb + 2  # bullet centre
    text_x0 = xb + 11
    if style == "tick":
        # on the bullet, or just left of it
        cx = bx + rnd(-14, 2)
        mark_tick(mask, cx, cy + rnd(-3, 1), rnd(10, 16), width)
    elif style == "tick_end":
        mark_tick(mask, xe + rnd(8, 22), cy + rnd(-3, 1), rnd(10, 16), width)
    elif style == "cross":
        mark_cross(mask, bx + rnd(-6, 2), cy + rnd(-1, 1), rnd(9, 14), width)
    elif style == "slash":
        mark_slash(mask, bx + rnd(-3, 3), cy, rnd(10, 16), width)
    elif style == "circle":
        x_left = rnd(xb - 8, text_x0 + 2)
        x_right = xe + rnd(2, 12)
        cx = (x_left + x_right) / 2 + rnd(-2, 2)
        rx = (x_right - x_left) / 2 + rnd(2, 6)
        ry = h / 2 + rnd(4, 9)
        mark_ellipse(mask, cx, cy + rnd(-1.5, 1.5), rx, ry, width)
    elif style == "circle_bullet":
        r = rnd(6, 10)
        mark_ellipse(mask, bx + rnd(-1, 1), cy + rnd(-1, 1), r * rnd(0.9, 1.2), r, width)
    elif style == "underline":
        x0 = text_x0 + rnd(-10, 6)
        x1 = xe + rnd(-15, 10)
        if x1 - x0 < 25:
            x1 = x0 + 25
        mark_underline(mask, x0, x1, y1 + rnd(2, 5), width)
    elif style == "fill_bullet":
        mark_fill(mask, bx, cy, rnd(3.5, 5.5), max(1.5, width))
    elif style == "scribble":
        mark_scribble(mask, bx - rnd(0, 8), cy, rnd(6, 10), width)
    elif style == "highlight":
        draw_highlight(hl, opt)
    elif style == "box":
        mark_rect(mask, rnd(xb - 9, text_x0 - 2), y0 - rnd(3, 7), xe + rnd(3, 12), y1 + rnd(3, 7), width)
    elif style == "checkbox":
        s = rnd(9, 13)
        x = bx - rnd(14, 22)
        mark_rect(mask, x - s / 2, cy - s / 2, x + s / 2, cy + s / 2, max(1.0, width * 0.8))
        inner = random.random()
        if inner < 0.6:
            mark_tick(mask, x + 1, cy, s * 0.9, width)
        elif inner < 0.85:
            mark_cross(mask, x, cy, s * 0.8, width)
        else:
            mark_fill(mask, x, cy, s * 0.35, width)
    elif style == "arrow":
        if random.random() < 0.75:
            mark_arrow(mask, bx - rnd(5, 9), cy + rnd(-2, 2), width)
        else:  # pointing back at the text from the right
            tip = xe + rnd(4, 9)
            L = rnd(18, 35)
            tail = np.array([tip + L, cy + rnd(-8, 8)])
            draw_poly(mask, wobble(np.linspace(tail, [tip, cy], 15), 0.4), width)
            for da in (0.5, -0.5):
                end = np.array([tip, cy]) + rnd(5, 8) * np.array([math.cos(da), math.sin(da)])
                draw_poly(mask, np.linspace([tip, cy], end, 5), width, pressure=False)
    elif style == "star":
        mark_star(mask, bx - rnd(8, 16), cy + rnd(-2, 2), rnd(8, 13), width)
    elif style == "dot":
        x = bx - rnd(8, 18) if random.random() < 0.6 else xe + rnd(6, 14)
        cv2.circle(mask, (int(x * SS), int((cy + rnd(-2, 2)) * SS)), int(rnd(2, 3.5) * SS), 1.0, -1,
                   cv2.LINE_AA)
    elif style == "double_tick":
        cx = bx + rnd(-14, -4)
        mark_tick(mask, cx, cy + rnd(-3, 0), rnd(9, 13), width)
        mark_tick(mask, cx + rnd(5, 8), cy + rnd(-3, 0), rnd(9, 13), width)
    elif style == "multi_circle":
        x_left = rnd(xb - 8, text_x0 + 2)
        x_right = xe + rnd(2, 12)
        cx = (x_left + x_right) / 2
        rx = (x_right - x_left) / 2 + rnd(2, 6)
        ry = h / 2 + rnd(4, 8)
        for _ in range(random.randint(2, 3)):
            mark_ellipse(mask, cx + rnd(-3, 3), cy + rnd(-1.5, 1.5), rx * rnd(0.95, 1.08),
                         ry * rnd(0.9, 1.15), width)
    elif style == "bracket":
        mark_bracket(mask, xb - rnd(5, 10), y0 - rnd(2, 5), y1 + rnd(2, 5), width, 1)
        if random.random() < 0.6:
            mark_bracket(mask, xe + rnd(4, 10), y0 - rnd(2, 5), y1 + rnd(2, 5), width, -1)
    elif style == "half_circle":
        # only the lower (smile) or left half of a circle around the text
        x_left, x_right = rnd(xb - 8, text_x0), xe + rnd(4, 12)
        cx, rx, ry = (x_left + x_right) / 2, (x_right - x_left) / 2 + 3, h / 2 + rnd(6, 10)
        if random.random() < 0.65:  # "U" cupping the text from below
            t = np.linspace(rnd(0.05, 0.15) * np.pi, rnd(0.85, 0.95) * np.pi, 40)
            ends_y = y1 + rnd(0, 3) - rnd(2, 6) * (1 - min(1, 60 / max(rx, 1)))  # tips curl up a bit
            pts = np.stack([cx + rx * np.cos(t), ends_y + rnd(3, 7) * np.sin(t)], 1)
        else:  # "C" opening to the right, starting left of the bullet
            t = np.linspace(rnd(0.35, 0.45) * np.pi, rnd(1.55, 1.65) * np.pi, 40)
            pts = np.stack([x_left + 6 + 0.25 * rx * np.cos(t) * 0.6, cy + ry * np.sin(t)], 1)
        draw_poly(mask, wobble(pts, rnd(0.4, 1.2)), width)
    elif style == "margin_tick":
        mark_tick(mask, rnd(110, 145), cy + rnd(-3, 1), rnd(10, 15), width)


def stray_mark(mask, H, W, width):
    """Non-answer noise: margin doodle, dot or short dash away from option rows."""
    zones = [(rnd(20, 130), rnd(200, 1000)), (rnd(640, 740), rnd(250, 1000)),
             (rnd(400, 700), rnd(980, 1015))]
    x, y = random.choice(zones)
    kind = random.choice(["dot", "dash", "squiggle"])
    if kind == "dot":
        cv2.circle(mask, (int(x * SS), int(y * SS)), int(rnd(1, 2.5) * SS), 1.0, -1, cv2.LINE_AA)
    elif kind == "dash":
        draw_poly(mask, np.linspace([x, y], [x + rnd(8, 25), y + rnd(-4, 4)], 8), width)
    else:
        mark_scribble(mask, x, y, rnd(5, 12), width)


# ---------------------------------------------------------------------------
# Photometric / geometric augmentation
# ---------------------------------------------------------------------------
def apply_ink(img, mask_ss, color, opacity):
    H, W = img.shape[:2]
    m = cv2.resize(mask_ss, (W, H), interpolation=cv2.INTER_AREA)
    m = np.clip(m, 0, 1) * opacity
    if random.random() < 0.5:  # uneven ink flow
        noise = cv2.GaussianBlur(np.random.rand(H, W).astype(np.float32), (0, 0), 3)
        noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
        m = m * (0.75 + 0.25 * noise)
    col = np.array(color, dtype=np.float32)[None, None, :]
    out = img.astype(np.float32)
    # multiply-ish blend: ink darkens paper towards ink colour
    out = out * (1 - m[..., None]) + np.minimum(out, col) * m[..., None]
    return out


def geometric(img, H, W):
    """Random rotation/scale/shift + mild perspective. Returns warped image and 3x3 matrix."""
    ang = rnd(-4, 4)
    sc = rnd(0.92, 1.05)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
    M[0, 2] += rnd(-20, 20)
    M[1, 2] += rnd(-20, 20)
    A = np.vstack([M, [0, 0, 1]])
    if random.random() < 0.5:
        d = 0.03
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = src + np.float32([[rnd(-d, d) * W, rnd(-d, d) * H] for _ in range(4)])
        P = cv2.getPerspectiveTransform(src, dst)
        A = P @ A
    border = tuple(int(v) for v in np.clip(np.median(img[:20, :20].reshape(-1, 3), 0)
                                            + rnd(-40, 10), 0, 255))
    out = cv2.warpPerspective(img, A, (W, H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return out, A


def paper_folds(img):
    """Crease lines: a thin dark/bright line pair across the page."""
    H, W = img.shape[:2]
    out = img.astype(np.float32)
    for _ in range(random.randint(1, 2)):
        if random.random() < 0.6:
            p1, p2 = (0, int(rnd(0.2, 0.8) * H)), (W, int(rnd(0.2, 0.8) * H))
        else:
            p1, p2 = (int(rnd(0.2, 0.8) * W), 0), (int(rnd(0.2, 0.8) * W), H)
        line = np.zeros((H, W), np.float32)
        cv2.line(line, p1, p2, 1.0, 2, cv2.LINE_AA)
        shade = cv2.GaussianBlur(line, (0, 0), rnd(1, 6))
        shade /= shade.max() + 1e-6
        out *= (1 - rnd(0.08, 0.22) * shade)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def photometric(img):
    H, W = img.shape[:2]
    img = img.astype(np.float32)
    # brightness / contrast
    img = (img - 128) * rnd(0.8, 1.2) + 128 + rnd(-30, 25)
    # paper tint (warm / cool)
    img *= np.array([rnd(0.88, 1.03), rnd(0.93, 1.03), rnd(0.97, 1.05)], dtype=np.float32)
    # lighting gradient / shadow
    if random.random() < 0.6:
        gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
        a, b = rnd(-1, 1), rnd(-1, 1)
        grad = 1 - rnd(0.05, 0.3) * np.clip((a * gx + b * gy + 1) / 2, 0, 1)
        img *= grad[..., None]
    if random.random() < 0.2:  # hard shadow edge (phone / hand)
        x0 = random.randint(0, W)
        poly = np.array([[x0, 0], [x0 + random.randint(-200, 200), H], [W, H], [W, 0]])
        if random.random() < 0.5:
            poly[:, 0] = W - poly[:, 0]
        sh = np.ones((H, W), np.float32)
        cv2.fillPoly(sh, [poly.astype(np.int32)], rnd(0.65, 0.88))
        sh = cv2.GaussianBlur(sh, (0, 0), rnd(5, 25))
        img *= sh[..., None]
    # blur (focus / motion)
    r = random.random()
    if r < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rnd(0.5, 1.4))
    elif r < 0.35:
        k = random.randint(3, 7)
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        rotm = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rnd(0, 180), 1)
        ker = cv2.warpAffine(ker, rotm, (k, k))
        ker /= ker.sum() + 1e-6
        img = cv2.filter2D(img, -1, ker)
    # cheap camera: downscale then upscale
    if random.random() < 0.2:
        f = rnd(0.35, 0.6)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, H),
                         interpolation=cv2.INTER_LINEAR)
    # grayscale photocopy
    if random.random() < 0.15:
        g = img.mean(axis=2, keepdims=True)
        img = np.repeat(g, 3, axis=2)
    # sensor noise
    if random.random() < 0.6:
        img += np.random.randn(H, W, 1).astype(np.float32) * rnd(2, 9)
    return np.clip(img, 0, 255).astype(np.uint8)


def jpeg(img):
    q = random.randint(25, 92)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def transform_box(box, A, sx, sy):
    """Map a source-space box through the warp. Returns (axis-aligned box, 4-corner quad)."""
    x0, y0, x1, y1 = box
    pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    t = cv2.perspectiveTransform(pts, A).reshape(-1, 2)
    t[:, 0] *= sx
    t[:, 1] *= sy
    aabb = [round(float(t[:, 0].min()), 1), round(float(t[:, 1].min()), 1),
            round(float(t[:, 0].max()), 1), round(float(t[:, 1].max()), 1)]
    return aabb, [[round(float(x), 1), round(float(y), 1)] for x, y in t]


def rectify(img, quad, src_w, src_h):
    """Warp the (possibly rotated) option quad back to an upright crop."""
    dst = np.float32([[0, 0], [src_w, 0], [src_w, src_h], [0, src_h]])
    P = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img, P, (src_w, src_h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def letterbox(crop, w, h):
    """Resize keeping aspect ratio, pad with the crop's own paper colour (left-aligned)."""
    ch, cw = crop.shape[:2]
    sc = min(w / cw, h / ch)
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    paper = np.percentile(crop.reshape(-1, 3), 75, axis=0).astype(np.uint8)
    out = np.empty((h, w, 3), np.uint8)
    out[:] = paper
    y = (h - nh) // 2
    out[y:y + nh, :nw] = r
    return out


def option_region(opt):
    """Region that contains the option row plus any mark drawn for it (source coords)."""
    y0, y1, xb, xe = opt
    return (min(xb - 40, 105), y0 - 8, xe + 40, y1 + 11)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--crop_w", type=int, default=256)
    ap.add_argument("--crop_h", type=int, default=32)
    ap.add_argument("--unmarked_per_form", type=int, default=6,
                    help="unmarked option crops saved per form (keeps crop classes balanced)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    base = cv2.imread(SRC, cv2.IMREAD_COLOR)
    H, W = base.shape[:2]
    sx, sy = args.width / W, args.height / H

    form_dir = os.path.join(OUT, "forms", "images")
    os.makedirs(form_dir, exist_ok=True)
    for sp in ("train", "val", "test"):
        for c in ("marked", "unmarked"):
            os.makedirs(os.path.join(OUT, "crops", sp, c), exist_ok=True)

    qnames = list(QUESTIONS)
    opt_cols = [f"{q}_opt{i}" for q in qnames for i in range(len(QUESTIONS[q]))]
    labels_rows, crop_rows, annotations = [], [], {}

    idx = list(range(args.n))
    random.shuffle(idx)
    n_tr, n_va = int(0.8 * args.n), int(0.1 * args.n)
    split_of = {i: ("train" if k < n_tr else "val" if k < n_tr + n_va else "test")
                for k, i in enumerate(idx)}

    for n in range(args.n):
        # one "person" per form: consistent pen and a favourite style
        ink = pick(INKS, [w for _, w in INKS])[0]
        width = rnd(1.3, 3.6)
        opacity = rnd(0.7, 1.0)
        fav = pick(MARK_STYLES, STYLE_WEIGHTS)
        consistency = rnd(0.3, 0.95)  # prob. a question uses the favourite style

        mask = np.zeros((H * SS, W * SS), np.float32)
        hl = np.zeros_like(mask)      # highlighter layer
        faint = np.zeros_like(mask)   # erased-pencil ghosts
        hl_color = random.choice(HIGHLIGHTERS)
        row = {"filename": f"form_{n:04d}.png", "split": split_of[n], "ink_bgr": str(ink)}
        bin_labels = {c: 0 for c in opt_cols}
        form_ann = {"questions": {}}

        for q in qnames:
            opts = QUESTIONS[q]
            r = random.random()
            if r < 0.07:
                chosen = []  # left blank
            elif r < 0.10 and len(opts) > 2:
                chosen = random.sample(range(len(opts)), 2)  # person marked two
            else:
                chosen = [random.randrange(len(opts))]
            style = fav if random.random() < consistency else pick(MARK_STYLES, STYLE_WEIGHTS)
            for c in chosen:
                draw_mark(mask, style, opts[c], width * rnd(0.85, 1.15), hl)
                bin_labels[f"{q}_opt{c}"] = 1
            # hard negatives: a changed-mind (scribbled-out) choice or a faint erased mark
            neg = {}
            free = [i for i in range(len(opts)) if i not in chosen]
            if free and random.random() < 0.10:
                i = random.choice(free)
                neg[i] = random.choice(NEG_STYLES)
                draw_negative(mask, faint, neg[i], opts[i], width)
            row[q] = "|".join(str(c) for c in chosen) if chosen else "-1"
            row[q + "_style"] = style if chosen else "none"
            form_ann["questions"][q] = {
                "options": [{"index": i, "text": OPTION_TEXT[q][i], "marked": int(i in chosen),
                             "style": style if i in chosen else neg.get(i, "none"),
                             "source_box": list(option_region(o))}
                            for i, o in enumerate(opts)]}

        for _ in range(np.random.poisson(0.4)):
            stray_mark(mask, H, W, width)

        img = base.astype(np.float32)
        if hl.any():
            m = cv2.resize(hl, (W, H), interpolation=cv2.INTER_AREA)[..., None] * rnd(0.55, 0.85)
            img = img * (1 - m) + img * (np.array(hl_color, np.float32) / 255.0) * m
        if faint.any():
            img = apply_ink(img, faint, (90, 90, 90), rnd(0.10, 0.25))
        img = apply_ink(img, mask, ink, opacity).astype(np.uint8)
        if random.random() < 0.3:
            img = paper_folds(img)
        img, A = geometric(img, H, W)
        img = photometric(img)
        img = jpeg(img)
        small = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(form_dir, row["filename"]), small)

        # boxes in low-res coords + crops
        form_crops, unmarked_pool = [], []
        for q in qnames:
            for o in form_ann["questions"][q]["options"]:
                sb = o.pop("source_box")
                o["box"], o["quad"] = transform_box(sb, A, sx, sy)
                o["_src_wh"] = (max(1, int(round((sb[2] - sb[0]) * sx))),
                                max(1, int(round((sb[3] - sb[1]) * sy))))
                if o["marked"] or o["style"] in NEG_STYLES:
                    form_crops.append((q, o))  # every hard negative is kept
                else:
                    unmarked_pool.append((q, o))
        form_crops += random.sample(unmarked_pool, min(args.unmarked_per_form, len(unmarked_pool)))
        for q, o in form_crops:
            cw, ch = o["_src_wh"]
            crop = letterbox(rectify(small, o["quad"], cw, ch), args.crop_w, args.crop_h)
            cls = "marked" if o["marked"] else "unmarked"
            fname = f"form_{n:04d}_{q}_opt{o['index']}.png"
            cv2.imwrite(os.path.join(OUT, "crops", split_of[n], cls, fname), crop)
            crop_rows.append({
                "crop": f"{split_of[n]}/{cls}/{fname}", "form": row["filename"],
                "split": split_of[n], "question": q, "option": o["index"],
                "option_text": o["text"], "marked": o["marked"], "style": o["style"]})

        for q in qnames:
            for o in form_ann["questions"][q]["options"]:
                o.pop("_src_wh", None)
        row.update(bin_labels)
        labels_rows.append(row)
        annotations[row["filename"]] = form_ann
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{args.n} forms")

    header = (["filename", "split"] + qnames + [q + "_style" for q in qnames] + ["ink_bgr"]
              + opt_cols)
    with open(os.path.join(OUT, "forms", "labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(labels_rows)
    with open(os.path.join(OUT, "forms", "annotations.json"), "w") as f:
        json.dump({"image_size": [args.width, args.height], "questions": OPTION_TEXT,
                   "mark_styles": MARK_STYLES, "negative_styles": NEG_STYLES, "forms": annotations}, f)
    with open(os.path.join(OUT, "crops", "crops_labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop", "form", "split", "question", "option",
                                          "option_text", "marked", "style"])
        w.writeheader()
        w.writerows(crop_rows)
    print("done")


if __name__ == "__main__":
    main()
