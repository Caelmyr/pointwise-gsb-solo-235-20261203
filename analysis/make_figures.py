#!/usr/bin/env python3
"""Render the forensic layered maps and verification figures (PIL, no CJK font
dependency: figure labels are numeric/English; the Chinese record is the report).

Inputs (already computed by the -I solver):
  /workspace/forensic/stage1_opening_solve.json
  /workspace/forensic/stage2_return_verification.json
Outputs PNGs into /workspace/forensic/.
"""
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/workspace/analysis")
from drum_forensics import predicted_row_map, switches_from_readings  # noqa: E402

OUT = "/workspace/forensic"
DATA = "/workspace/data/drum-layer-inputs"
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
F_REG = os.path.join(FONT_DIR, "DejaVuSans.ttf")
F_BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
F_MONO = os.path.join(FONT_DIR, "DejaVuSansMono.ttf")
F_MONO_B = os.path.join(FONT_DIR, "DejaVuSansMono-Bold.ttf")

card = json.load(open(os.path.join(DATA, "drum-card.json"), encoding="utf-8"))
CASES = {c["capture_group"]: c for c in card["cases"]}
stage1 = json.load(open(os.path.join(OUT, "stage1_opening_solve.json"), encoding="utf-8"))
stage2 = json.load(open(os.path.join(OUT, "stage2_return_verification.json"), encoding="utf-8"))

F_STAR = [-4, -2, -3, -2, -5, -3, -2, -4]
B_STAR = [-4, -6, -3, -5, -4, -2, -5, -3]
B_A01_OFFSETS = [0, 1, 2]  # B = B_STAR + k inside the A-01 record


def font(size, bold=False, mono=False):
    path = F_MONO_B if (mono and bold) else F_MONO if mono else F_BOLD if bold else F_REG
    return ImageFont.truetype(path, size)


def text(draw, xy, s, size=20, fill=(30, 38, 52), bold=False, mono=False, anchor="la",
         align="left"):
    f = font(size, bold, mono)
    draw.text(xy, s, font=f, fill=fill, anchor=anchor, align=align)
    return f


def text_lines(draw, xy, lines, size=20, fill=(30, 38, 52), bold=False, mono=False, gap=6):
    f = font(size, bold, mono)
    x, y = xy
    for ln in lines:
        draw.text((x, y), ln, font=f, fill=fill)
        y += size + gap
    return y


def wrap_paragraph(draw, x, y, s, size, max_w, fill, bold=False, mono=False, line_gap=8):
    f = font(size, bold, mono)
    words = s.split(" ")
    cur = ""
    for w in words:
        trial = w if not cur else cur + " " + w
        if draw.textlength(trial, font=f) <= max_w:
            cur = trial
        else:
            draw.text((x, y), cur, font=f, fill=fill)
            y += size + line_gap
            cur = w
    if cur:
        draw.text((x, y), cur, font=f, fill=fill)
        y += size + line_gap
    return y


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# tick -6 -> deep navy ; -4 -> steel blue ; -2 -> light blue ; 0 -> warm white
TICK_STOPS = [(-6, (22, 34, 70)), (-4, (52, 86, 148)), (-2, (142, 176, 216)), (0, (246, 243, 234))]


def tick_color(t):
    t = max(-6, min(0, t))
    for i in range(len(TICK_STOPS) - 1):
        t0, c0 = TICK_STOPS[i]
        t1, c1 = TICK_STOPS[i + 1]
        if t0 <= t <= t1:
            return lerp(c0, c1, (t - t0) / (t1 - t0))
    return TICK_STOPS[-1][1]


def luminance(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def tick_text_color(t):
    return (255, 255, 255) if luminance(tick_color(t)) < 150 else (24, 32, 48)


def exp_tick(t):
    return math.exp(0.2 * t)


def dashed_rect(draw, box, fill=None, outline=(180, 90, 20), width=4, dash=14, gap=10):
    x0, y0, x1, y1 = box
    if fill:
        draw.rectangle(box, fill=fill)
    for x in range(x0, x1, dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=outline, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=outline, width=width)
    for y in range(y0, y1, dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=outline, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=outline, width=width)


def chip(draw, cx, cy, w, h, label, value, color, txt=(255, 255, 255), vsub=None,
         border=None, border_w=3, label_size=17, value_size=30):
    box = (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)
    draw.rounded_rectangle(box, radius=14, fill=color, outline=border or (20, 28, 44),
                           width=border_w if border else 2)
    text(draw, (cx, cy - h // 2 + 10), label, label_size, txt, bold=True, anchor="ma")
    text(draw, (cx, cy + 6), value, value_size, txt, bold=True, mono=True, anchor="mm")
    if vsub:
        text(draw, (cx, cy + h // 2 - 16), vsub, 15, txt, mono=True, anchor="mm")
    return box


# --------------------------------------------------------------------------- #
# Figure 1: FRONT layered map (A-01 adopted filter, absolute ticks signed)
# --------------------------------------------------------------------------- #
def fig_front_map():
    W, H = 2000, 1420
    img = Image.new("RGB", (W, H), (250, 249, 245))
    d = ImageDraw.Draw(img)
    text(d, (60, 34), "LAYERED FORENSIC MAP 1  -  FRONT DRUM SHEET", 40, (16, 24, 40), bold=True)
    text(d, (60, 88), "Adopted isolation filter for this record: A-01-isolation.png (PNG text: capture_group=A-01, isolated_drum=front).",
         21, (60, 70, 92))
    text(d, (60, 120), "Same-session mixed events: A-01-events.evjson (592 raw events, 0..401 us). Encoder phase row t=0: front displacement df=0 px (card drum-card.json).",
         21, (60, 70, 92))
    text(d, (60, 152), "Scale: ln T = 0.20 * tick, tick in [-6,0]  (0.2 natural-log steps). Isolation codes vs lamp code 200: code = round(200 * exp(0.2*tick)), tolerance +/-0.5 code.",
         20, (90, 96, 110), mono=True)

    text(d, (60, 200), "Eight circumferential drum cells  (exercise sensor line y=3; PNG witness strips are constant over all 8 rows)",
         24, (16, 24, 40), bold=True)

    x0, x1 = 70, W - 70
    top, bot = 238, 628
    gap = 16
    cw = (x1 - x0 - gap * 7) / 8
    centers = []
    for c in range(8):
        cx0 = x0 + c * (cw + gap)
        cx1 = cx0 + cw
        cx = (cx0 + cx1) / 2
        centers.append(cx)
        t = F_STAR[c]
        col = tick_color(t)
        anchored = c in (1, 4)
        d.rounded_rectangle((cx0, top, cx1, bot), radius=18, fill=col,
                            outline=(212, 160, 24) if anchored else (28, 38, 60),
                            width=8 if anchored else 3)
        tc = tick_text_color(t)
        text(d, (cx, top + 22), f"FRONT CELL c{c}", 22, tc, bold=True, anchor="ma")
        text(d, (cx, top + 150), f"{t:+d}", 92, tc, bold=True, mono=True, anchor="mm")
        text(d, (cx, top + 252), f"lnT = {0.2 * t:+.1f}", 26, tc, mono=True, anchor="mm")
        text(d, (cx, top + 302), f"T = {exp_tick(t):.4f}", 24, tc, mono=True, anchor="mm")
        if anchored:
            d.rounded_rectangle((cx - 86, top - 18, cx + 86, top + 16), radius=10,
                                fill=(255, 214, 92), outline=(150, 105, 0), width=2)
            text(d, (cx, top - 1), "PHOTO ANCHOR", 17, (90, 60, 0), bold=True, anchor="mm")

    # anchor callout line
    text(d, (70, 664), "Absolute witness readings (alpha=255 measured pixels; the mask exposes two full columns):",
         21, (16, 24, 40), bold=True)
    callouts = [
        ("detector x=1  gray=134", "round(200*exp(-0.4)) = round(134.10) = 134  =>  F[1] = -2 ticks  (lnT=-0.40, T=0.6703)"),
        ("detector x=4  gray=74", "round(200*exp(-1.0)) = round(73.58) = 74   =>  F[4] = -5 ticks  (lnT=-1.00, T=0.3679)"),
    ]
    y = 696
    for head, body in callouts:
        d.rounded_rectangle((70, y, W - 70, y + 52), radius=10, fill=(255, 248, 224),
                            outline=(212, 160, 24), width=2)
        text(d, (90, y + 26), head, 20, (120, 80, 0), bold=True, mono=True, anchor="lm")
        text(d, (470, y + 26), body, 20, (60, 50, 20), mono=True, anchor="lm")
        y += 62

    # fixed relations strip
    ry = 846
    text(d, (70, ry), "Determinable cell relations (exhaustive CSP over all 24 row-3 crossing equations + 2 anchors + tick bounds):",
         21, (16, 24, 40), bold=True)
    text(d, (70, ry + 30), "cyclic adjacent log steps  d[c] = F[c] - F[c-1]  (c-1 mod 8), in 0.2-tick units:",
         19, (70, 80, 100))
    dy = ry + 78
    dw = (W - 140 - 7 * 12) / 8
    for c in range(8):
        dc = F_STAR[c] - F_STAR[(c - 1) % 8]
        cx = 70 + c * (dw + 12) + dw / 2
        col = (46, 125, 80) if dc > 0 else (176, 52, 52) if dc < 0 else (120, 128, 140)
        chip(d, cx, dy + 42, dw, 84, f"d[{c}]", f"{dc:+d}", col,
             txt=(255, 255, 255), vsub=("brightening step" if dc > 0 else "darkening step" if dc < 0 else "equal"),
             label_size=17, value_size=30)

    # conclusion banner
    by = 1024
    d.rounded_rectangle((70, by, W - 70, H - 40), radius=16, fill=(232, 240, 250),
                        outline=(40, 80, 140), width=3)
    yy = by + 22
    for ln in [
        "CERTIFIED FOR THIS RECORD (A-01 / front filter): all 8 front cell ticks are UNIQUE and absolutely signed:  F = [-4,-2,-3,-2,-5,-3,-2,-4].",
        "Solver: exhaustive integer CSP (domain -6..0, exact equality to every signed row-3 multiplicity; missing intervals none). A-01 admits 3 feasible (F,B) pairs; the front pattern is identical in all 3.",
        "Independent replay of the certified pair reproduces the ENTIRE raw A-01 stream exactly: 592/592 events (timestamps, x, y=0..7, polarity and duplicate multiplicities), with original bytes retained in the EventLoom archive.",
        "Scope rule: this record inserts only the front isolation filter, so only the FRONT absolute tick levels are signed here; the back layer is reported on Map 2 with its compatible ranges.",
    ]:
        yy = wrap_paragraph(d, 96, yy, ln, 19, W - 192, (24, 44, 80), line_gap=6) + 8
    img.save(os.path.join(OUT, "map1_front_layer_A01.png"), dpi=(150, 150))
    print("wrote map1_front_layer_A01.png")


# --------------------------------------------------------------------------- #
# Figure 2: BACK layered map (A-01 record -> fixed shape + compatible range)
# --------------------------------------------------------------------------- #
def fig_back_map():
    W, H = 2000, 1420
    img = Image.new("RGB", (W, H), (250, 249, 245))
    d = ImageDraw.Draw(img)
    text(d, (60, 34), "LAYERED FORENSIC MAP 2  -  BACK DRUM SHEET", 40, (16, 24, 40), bold=True)
    text(d, (60, 88), "The adopted A-01 capture inserted the FRONT isolation filter only: the back drum has NO absolute witness in this record.",
         21, (60, 70, 92))
    text(d, (60, 120), "Mixed events + encoder phase determine every back CELL RELATION; one global log offset stays compatible with the tick bounds.",
         21, (60, 70, 92))
    text(d, (60, 152), "Exhaustive CSP for A-01: exactly 3 feasible back patterns  B = S + k,  S = [-4,-6,-3,-5,-4,-2,-5,-3],  k in {0,+1,+2} ticks.",
         20, (150, 84, 20), bold=True, mono=True)

    # range cards
    x0, x1 = 70, W - 70
    top, bot = 200, 700
    gap = 16
    cw = (x1 - x0 - gap * 7) / 8
    axis_t0, axis_t6 = 268, 640  # y for tick 0 and -6
    def ty(t):
        return axis_t0 + (0 - t) / 6 * (axis_t6 - axis_t0)
    for c in range(8):
        cx0 = x0 + c * (cw + gap)
        cx1 = cx0 + cw
        cx = (cx0 + cx1) / 2
        lo = B_STAR[c] + 0
        hi = B_STAR[c] + 2
        d.rounded_rectangle((cx0, top, cx1, bot), radius=16, fill=(255, 252, 246),
                            outline=(190, 120, 30), width=3)
        text(d, (cx, top + 16), f"BACK c{c}", 21, (120, 70, 10), bold=True, anchor="ma")
        # axis
        d.line([(cx, ty(0)), (cx, ty(-6))], fill=(210, 205, 195), width=3)
        for t in range(0, -7, -1):
            yy = ty(t)
            d.line([(cx - 8, yy), (cx + 8, yy)], fill=(180, 175, 165), width=2)
            if t in (0, -3, -6):
                text(d, (cx - 14, yy), f"{t:+d}", 15, (120, 115, 105), mono=True, anchor="rm")
        # compatible interval bar
        y_hi, y_lo = ty(hi), ty(lo)
        d.rounded_rectangle((cx - 13, y_hi - 9, cx + 13, y_lo + 9), radius=9,
                            fill=(240, 178, 74), outline=(176, 110, 10), width=2)
        # candidate dots
        for k in B_A01_OFFSETS:
            tv = B_STAR[c] + k
            yy = ty(tv)
            d.ellipse((cx - 9, yy - 9, cx + 9, yy + 9), fill=(120, 50, 10), outline=(255, 255, 255), width=2)
        text(d, (cx, bot - 40), f"range [{lo:+d},{hi:+d}]", 19, (120, 70, 10), bold=True, mono=True, anchor="mm")
        vals = ",".join(f"{B_STAR[c] + k:+d}" for k in B_A01_OFFSETS)
        text(d, (cx, bot - 16), f"ticks {{{vals}}}", 15, (90, 60, 20), mono=True, anchor="mm")

    text(d, (70, 722), "Reading: the amber bar is the still-compatible absolute interval for cell c; the three dots are the three exhaustive CSP solutions (one shared global offset k).",
         19, (90, 60, 20))
    text(d, (70, 752), "The shape (all pairwise differences) is FIXED: e.g. c1 is always 2 ticks darker than c0; c5 is always the brightest back cell.",
         19, (90, 60, 20), bold=True)

    # cross-set comparison panel (separate acquisition, not merged)
    px0, py0, px1, py1 = 70, 800, W - 70, 1120
    dashed_rect(d, (px0, py0, px1, py1), fill=(244, 248, 244), outline=(46, 125, 80), width=4)
    text(d, (px0 + 24, py0 + 16), "SET-BY-SET COMPARISON  (public second starting record B-02; a SEPARATE acquisition with the BACK isolation filter - not stitched into the A-01 record)",
         21, (20, 90, 55), bold=True)
    yy = wrap_paragraph(d, px0 + 24, py0 + 52,
        "B-02 pairs the SAME mixed event stream bytes (592 events, identical to A-01 except capture_group) with B-02-isolation.png: x=0 code 90 -> B[0]=-4; x=3 code 74 -> B[3]=-5 (t=0 db=0).",
        18, px1 - px0 - 48, (40, 70, 55), line_gap=5)
    text(d, (px0 + 24, yy + 6), "Independent exhaustive solve of B-02 signs the whole back layer uniquely:",
         18, (40, 70, 55), bold=True)
    bw = (px1 - px0 - 48 - 7 * 14) / 8
    by = py0 + 168
    for c in range(8):
        cx = px0 + 24 + c * (bw + 14) + bw / 2
        t = B_STAR[c]
        d.rounded_rectangle((cx - bw / 2, by - 44, cx + bw / 2, by + 44), radius=12,
                            fill=tick_color(t), outline=(20, 90, 55), width=3)
        tc = tick_text_color(t)
        text(d, (cx, by - 20), f"B c{c}", 16, tc, bold=True, anchor="mm")
        text(d, (cx, by + 12), f"{t:+d}", 34, tc, bold=True, mono=True, anchor="mm")
    wrap_paragraph(d, px0 + 24, py1 - 78,
         "This is exactly the k=0 member of Map 2's A-01 family. The B-02 front family is F*+eps, eps in {-1,0,+1,+2}; A-01's anchored F* is eps=0. Comparing the two sets yields one common pair (F*,B*) and exact replay of both opening streams.",
         17, px1 - px0 - 48, (20, 70, 45), line_gap=5)

    # bottom epistemic banner
    by2 = 1150
    d.rounded_rectangle((70, by2, W - 70, H - 40), radius=16, fill=(252, 240, 228),
                        outline=(176, 96, 20), width=3)
    yy = by2 + 18
    for ln in [
        "WHAT THIS A-01 RECORD CAN SIGN FOR THE BACK DRUM: every cell-to-cell relation and the exact pattern SHAPE; the absolute log level is pinned only to a 3-tick global window (k=0,1,2 -> per-cell ranges on the bars). Event triggers are differences, so no mixed-event evidence can remove a uniform offset; the [-6,0] domain clips k to this set.",
        "The B-02 set independently supplies the missing absolute BACK tick levels as a SEPARATE record. Per the one-filter-per-capture rule it is compared here, never merged into the A-01 evidence chain.",
    ]:
        yy = wrap_paragraph(d, 96, yy, ln, 19, W - 192, (110, 55, 10), line_gap=6) + 10
    img.save(os.path.join(OUT, "map2_back_layer_A01.png"), dpi=(150, 150))
    print("wrote map2_back_layer_A01.png")


# --------------------------------------------------------------------------- #
# Figure 3: opening step reconciliation with cancellation
# --------------------------------------------------------------------------- #
def fig_opening_steps():
    W, H = 2200, 1440
    img = Image.new("RGB", (W, H), (250, 249, 245))
    d = ImageDraw.Draw(img)
    text(d, (60, 30), "OPENING RECORD A-01 - STEP RECONCILIATION ON SENSOR LINE y=3", 38, (16, 24, 40), bold=True)
    text(d, (60, 82), "Cell value is the signed net 0.2-tick crossing count S = dF + dB at each encoded switch; duplicate raw events equal |S| (all 8 sensor rows share this signature).",
         20, (60, 70, 92))
    readings = CASES["A-01"]["actual_encoder_readings"]
    sws = switches_from_readings(readings)
    pm = predicted_row_map((F_STAR, B_STAR), readings)

    gx0, gy0 = 430, 150
    cw, ch = 210, 190
    gx1 = gx0 + 8 * cw + 7 * 10
    # column headers
    for x in range(8):
        cx = gx0 + x * (cw + 10) + cw / 2
        text(d, (cx, gy0 - 34), f"detector x={x}", 20, (16, 24, 40), bold=True, anchor="mm")
    row_labels = [
        ("t=100 us", "df 0 -> +1   db 0 -> -1"),
        ("t=200 us", "df +1 -> +2   db -1 -> -2"),
        ("t=300 us", "df +2 -> +3   db -2 -> -3"),
        ("t=400 us (return)", "df +3 -> 0   db -3 -> 0"),
    ]
    for r, sw in enumerate(sws):
        ry = gy0 + r * (ch + 14)
        cy = ry + ch / 2
        text(d, (56, cy - 16), row_labels[r][0], 20, (30, 40, 60), bold=True, anchor="lm")
        text(d, (56, cy + 18), row_labels[r][1], 16, (70, 80, 100), mono=True, anchor="lm")
        for x in range(8):
            cx0 = gx0 + x * (cw + 10)
            s = pm[sw.time_us][x]
            fo0, fo1 = sw.front_cols(x)
            bo0, bo1 = sw.back_cols(x)
            dF = F_STAR[fo1] - F_STAR[fo0]
            dB = B_STAR[bo1] - B_STAR[bo0]
            if s > 0:
                col = (46, 125, 80)
            elif s < 0:
                col = (176, 52, 52)
            else:
                col = (226, 228, 232)
            d.rounded_rectangle((cx0, ry, cx0 + cw, ry + ch), radius=14, fill=col,
                                outline=(212, 160, 24) if s == 0 else (40, 50, 70),
                                width=6 if s == 0 else 2)
            tc = (255, 255, 255) if s != 0 else (60, 66, 78)
            sign = f"{s:+d}"
            text(d, (cx0 + cw / 2, ry + 62), sign, 64, tc, bold=True, mono=True, anchor="mm")
            pol = "ON x%d" % abs(s) if s > 0 else ("OFF x%d" % abs(s) if s < 0 else "NO TRIGGER")
            text(d, (cx0 + cw / 2, ry + 118), pol, 18, tc, bold=True, anchor="mm")
            dec_col = tc if s != 0 else (90, 96, 110)
            text(d, (cx0 + cw / 2, ry + 150), f"dF {dF:+d}  dB {dB:+d}", 19, dec_col, mono=True, anchor="mm")
            text(d, (cx0 + cw / 2, ry + 176), f"F {fo0}->{fo1}  B {bo0}->{bo1}", 15, dec_col, mono=True, anchor="mm")

    # legend (two rows to stay inside the canvas)
    ly = gy0 + 4 * (ch + 14) + 6
    legend = [((46, 125, 80), "net brightening: +tick ON events (multiplicity = |S|)"),
              ((176, 52, 52), "net darkening: -tick OFF events"),
              ((226, 228, 232), "net zero: no event at this pixel/time"),
              ((212, 160, 24), "amber outline = covered step whose two layers cancel (hidden trigger-less step)")]
    legend_pos = [(60, ly), (1180, ly), (60, ly + 42), (1180, ly + 42)]
    for (col, lab), (lx, lyy) in zip(legend, legend_pos):
        d.rounded_rectangle((lx, lyy, lx + 34, lyy + 26), radius=6, fill=col, outline=(80, 80, 80), width=1)
        text(d, (lx + 44, lyy + 13), lab, 19, (40, 46, 60), anchor="lm")

    # cancellation cases panel
    py = ly + 96
    ph = 330
    d.rounded_rectangle((60, py, W - 60, py + ph), radius=16, fill=(255, 248, 224),
                        outline=(176, 128, 0), width=3)
    text(d, (88, py + 16), "THREE COVERED BUT TRIGGER-LESS STEPS IN A-01 (same original pixel line y=3; exact microsecond moments)",
         22, (120, 80, 0), bold=True)
    cases = [
        "1) t=100 us, x=3: front maps F col3(-2)->col2(-3): dF=-1 (one OFF); back maps B col3(-5)->col4(-4): dB=+1 (one ON). Same-pixel same-instant opposite changes cancel -> S=0, ledger has zero events there, although both drums actually switched a 0.2-tick cell.",
        "2) t=400 us, x=0 (return switch): front F col5(-3)->col0(-4): dF=-1; back B col3(-5)->col0(-4): dB=+1 -> cancel -> no trigger.",
        "3) t=400 us, x=2 (return switch): front F col7(-4)->col2(-3): dF=+1; back B col5(-2)->col2(-3): dB=-1 -> cancel -> no trigger.",
        "Other zero-net cases have one layer unchanged in tick value (e.g. t=100 x=0: F[0]=F[7]=-4 so dF=0; t=400 x=3: B[6]=B[3]=-5 so dB=0): a geometric cell switch with zero log step.",
        "All 32 switch x-column cells (4 times x 8) are explained jointly by (F*,B*); the certified pair replays every raw event exactly (592/592).",
    ]
    yy = py + 54
    for ln in cases:
        yy = wrap_paragraph(d, 88, yy, ln, 18, W - 176, (80, 55, 0), line_gap=6) + 8
    img.save(os.path.join(OUT, "fig3_opening_step_reconciliation.png"), dpi=(150, 150))
    print("wrote fig3_opening_step_reconciliation.png")


# --------------------------------------------------------------------------- #
# Figure 4: return verification (A track main + B track summary)
# --------------------------------------------------------------------------- #
def grid_block(d, x, y, title, group, show_obs=True, compact=True):
    r = stage2[group]
    readings = CASES[group]["actual_encoder_readings"]
    times = [row[0] for row in readings[1:]]
    cw, ch = 150, 96
    text(d, (x, y), title, 22, (16, 24, 40), bold=True)
    y += 34
    for ri, t in enumerate(times):
        rows = [q for q in r["grid_rows"] if q["t"] == t]
        text(d, (x, y + ch / 2), f"t={t}", 16, (50, 60, 80), bold=True, mono=True, anchor="lm")
        for xi, q in enumerate(rows):
            cx0 = x + 92 + xi * (cw + 6)
            p = q["predicted_signed"]
            o = q["observed_signed"]
            st = q["status"]
            if st == "missing_packet":
                fill = (214, 214, 220); edge = (120, 120, 130); sym = "?"
            elif st == "match":
                if p > 0: fill = (206, 232, 214)
                elif p < 0: fill = (244, 214, 214)
                else: fill = (232, 234, 238)
                edge = (120, 150, 130); sym = str(p)
            else:
                fill = (255, 205, 205); edge = (190, 30, 30); sym = f"{p}>{o}"
            d.rounded_rectangle((cx0, y, cx0 + cw, y + ch), radius=10, fill=fill, outline=edge, width=3 if st == "CONFLICT" else 1)
            tc = (150, 20, 20) if st == "CONFLICT" else (30, 40, 60)
            text(d, (cx0 + cw / 2, y + 34), f"x{xi}", 14, (90, 96, 110), anchor="mm")
            if st == "missing_packet":
                text(d, (cx0 + cw / 2, y + 66), "MISS", 20, (90, 90, 100), bold=True, mono=True, anchor="mm")
            elif st == "CONFLICT":
                text(d, (cx0 + cw / 2, y + 66), f"{p:+d}|{o:+d}", 22, tc, bold=True, mono=True, anchor="mm")
            else:
                text(d, (cx0 + cw / 2, y + 66), sym, 26, tc, bold=True, mono=True, anchor="mm")
        y += ch + 8
    return y + 10


def fig_return_checks():
    W, H = 2400, 2210
    img = Image.new("RGB", (W, H), (250, 249, 245))
    d = ImageDraw.Draw(img)
    text(d, (50, 28), "REOPENING CHECKS - SAME ADOPTED FRONT FILTER (A-01 lineage) vs ARCHIVED PATTERN (F*,B*)",
         36, (16, 24, 40), bold=True)
    text(d, (50, 76), "Cell shows predicted signed crossings; green=exact match, red=CONFLICT (label PRED|OBS signed ticks), grey=MISSING PACKET at the switch instant. Row y=3; signatures identical on all 8 rows.",
         19, (60, 70, 92))

    y = 120
    y = grid_block(d, 50, y, "A-11  independent return, complete ledger  ->  32/32 coordinates match; raw replay 624/624 exact; front photo (134@x1, 74@x4) matches at t=0 df=0.", "A-11")
    y = grid_block(d, 50, y, "A-12  independent return, complete ledger  ->  t=80 and t=400 match; ALL 8 columns conflict at t=210 and t=315 (16 coordinates).", "A-12")
    y = grid_block(d, 50, y, "A-13  independent return, missing_intervals [[210,211],[315,316]] covering the t=210/315 switch instants  ->  t=80/400 match (16 coords); middle 16 coordinates UNKNOWN, not zero.", "A-13")

    # conflict attribution panel
    py = y + 6
    ph = 340
    d.rounded_rectangle((50, py, W - 50, py + ph), radius=16, fill=(255, 244, 244),
                        outline=(176, 40, 40), width=3)
    text(d, (76, py + 16), "A-12 CONFLICT ATTRIBUTION (certified pixels: y=3, every x; same pattern repeats y=0..7)",
         23, (150, 20, 20), bold=True)
    clines = [
        "Delta observed-minus-predicted signed count:  t=210 us  dS[x] = [+1,-1,+1,-1,+1,-1,+1,-1] (x=0..7);  t=315 us dS[x] = [-1,+1,-1,+1,-1,+1,-1,+1].  t=80 and t=400: all zero.",
        "Standalone exhaustive solve of A-12 with its front photo anchors F[1]=-2,F[4]=-5 forces the SAME front F* (all 3 solutions). The anomaly is fully reproduced by an altered BACK shape B' = B* + e + k, e = [+1,0,+1,0,+1,0,+1,0] (even back cells one 0.2-tick more transmissive), k in {0,1,2} global offset; exact raw replay of A-12: 640/640 events for every k.",
        "This alternating back-layer relation is NOT in the A-01 record's feasible back family (uniform offsets of B* only) -> a real mid-segment layer change/remount, despite identical return-to-start net closure at t=400.",
        "Exact conflict ledger (y=3): t=210us x=0..7 pred [+2,0,+1,0,-2,+1,+2,-4] vs obs [+3,-1,+2,-1,-1,0,+3,-5];  t=315us x=0..7 pred [-3,-1,+4,-2,+2,-3,-3,+6] vs obs [-4,0,+3,-1,+1,-2,-4,+7].",
        "A-13 unresolved range: at t=210/315 the packet is missing exactly at the switch microsecond; the archived forecast is the A-11 grid above, but the actual crossings there are unobserved and stay marked UNRESOLVED (no zero-event inference).",
    ]
    yy = py + 56
    for ln in clines:
        yy = wrap_paragraph(d, 76, yy, ln, 18, W - 152, (110, 20, 20), line_gap=6) + 8

    # B track summary
    by = py + ph + 24
    bh = 300
    d.rounded_rectangle((50, by, W - 50, by + bh), radius=16, fill=(244, 248, 250),
                        outline=(40, 90, 130), width=3)
    text(d, (76, by + 16), "ALTERNATE FILTER TRACK (B-02 adopted-back lineage, set-by-set comparison only)",
         22, (20, 60, 100), bold=True)
    blines = [
        "B-21 (clean return): its mixed stream is event-identical to A-11 -> the same (F*,B*) prediction matches all 32 coordinates and 624/624 raw events.",
        "B-22 (conflict return): t=80 and t=315 match; at t=210 dS=[-1,+1,-1,+1,-1,+1,-1,+1] (8 coords) and at t=400 dS=[+1,-1,+1,-1,+1,-1,+1,-1] (8 coords) -> 16 certified y=3 conflicts at those microseconds.",
        "Photo-phase caveat: the B-21/B-22 witness PNGs are pixel-identical to the B-02 opening asset (codes 90@x0, 74@x3). Mapped through the RETURN encoder row t=0 (db=+1) they would anchor B[7]=-4,B[2]=-5, which has ZERO CSP solution against the return stream at every encoder phase; the A-line photos stay consistent at the A return start/end phases (df=0). This is why the issued record adopts the A-01 front filter and treats the B sets as the independent second comparison track, not as a merged record.",
    ]
    yy = by + 56
    for ln in blines:
        yy = wrap_paragraph(d, 76, yy, ln, 18, W - 152, (24, 50, 80), line_gap=6) + 10
    img.save(os.path.join(OUT, "fig4_return_verification.png"), dpi=(150, 150))
    print("wrote fig4_return_verification.png")


if __name__ == "__main__":
    fig_front_map()
    fig_back_map()
    fig_opening_steps()
    fig_return_checks()
