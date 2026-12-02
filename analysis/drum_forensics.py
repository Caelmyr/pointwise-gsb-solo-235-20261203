#!/usr/bin/env python3
"""Drum-layer forensic solver for the EventLoom synthetic two-drum bench.

Pure standard library so it runs under `python3 -I` against the task inputs.

Model (all in 0.2-natural-log ticks):
  F[c], B[c] in {-6..0}  ==  ln T / 0.2 for the front / back drum cell c (c=0..7).
  At encoder row r the displacements (df_r, db_r) are in effect from time t_r
  until the next row.  At switch r (r>=1) detector column x sees source column
      cF = (x - df) mod 8,  cB = (x - db) mod 8.
  The mixed log change in ticks at (t_r, x) is
      dM = (F[cF_r] - F[cF_{r-1}]) + (B[cB_r] - B[cB_{r-1}]).
  Full evidence: |dM| original events, all polarity sign(dM), at (t_r, x, y=3).
  A missing interval covering a switch instant removes that constraint (unknown).
  An isolation PNG with alpha=255 at detector column x, gray code g under the
  isolated drum at photo phase p anchors the isolated drum's source cell to the
  unique tick whose linear code round(200*exp(0.2*t)) is within +-0.5 of g.
"""
from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

TICK_MIN = -6
TICK_MAX = 0
TICK_STEP_LOG = 0.2
LAMP_CODE = 200
CODE_HALFWIDTH = 0.5
READ_LINE_Y = 3
N_CELLS = 8

Tick = int
Assignment = Tuple[Tuple[int, ...], Tuple[int, ...]]  # (F[8], B[8])


# --------------------------------------------------------------------------- #
# PNG reading (RGBA / grayscale / palette-ish 8-bit only; task files are RGBA)
# --------------------------------------------------------------------------- #
def read_png_rgba(path: str) -> Tuple[int, int, List[Tuple[int, int, int, int]], Dict[str, str]]:
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    pos = 8
    idat = b""
    texts: Dict[str, str] = {}
    width = height = bit_depth = color_type = None
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, _inter = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype in (b"tEXt", b"zTXt", b"iTXt"):
            try:
                if ctype == b"tEXt":
                    key, val = chunk.split(b"\x00", 1)
                    texts[key.decode("latin1")] = val.decode("latin1")
                elif ctype == b"zTXt":
                    key, rest = chunk.split(b"\x00", 1)
                    method = rest[0]
                    texts[key.decode("latin1")] = zlib.decompress(rest[1:]).decode("latin1")
            except Exception:
                pass
    if bit_depth != 8:
        raise ValueError(f"unsupported bit depth {bit_depth} in {path}")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    raw = zlib.decompress(idat)
    stride = width * channels
    pixels: List[Tuple[int, int, int, int]] = []
    prev = bytearray(stride)
    i = 0
    for _y in range(height):
        filt = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if filt == 1:  # Sub
            for j in range(channels, stride):
                line[j] = (line[j] + line[j - channels]) & 255
        elif filt == 2:  # Up
            for j in range(stride):
                line[j] = (line[j] + prev[j]) & 255
        elif filt == 3:  # Average
            for j in range(stride):
                a = line[j - channels] if j >= channels else 0
                line[j] = (line[j] + ((a + prev[j]) // 2)) & 255
        elif filt == 4:  # Paeth
            for j in range(stride):
                a = line[j - channels] if j >= channels else 0
                b = prev[j]
                c = prev[j - channels] if j >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[j] = (line[j] + pr) & 255
        elif filt != 0:
            raise ValueError(f"unsupported PNG filter {filt} in {path}")
        prev = bytes(line)
        for x in range(width):
            off = x * channels
            if color_type == 6:
                px = (line[off], line[off + 1], line[off + 2], line[off + 3])
            elif color_type == 2:
                px = (line[off], line[off + 1], line[off + 2], 255)
            elif color_type == 0:
                g = line[off]
                px = (g, g, g, 255)
            elif color_type == 4:
                g, a = line[off], line[off + 1]
                px = (g, g, g, a)
            else:  # palette
                raise ValueError("palette PNG not expected for drum inputs")
            pixels.append(px)
    return width, height, pixels, texts


def isolation_cells(png_path: str) -> List[dict]:
    """Return measured (alpha==255) cells: [{x,y,code,tick}]."""
    w, h, px, texts = read_png_rgba(png_path)
    out = []
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[y * w + x]
            if a == 255 and (r == g == b):
                code = r
                tick = code_to_tick(code)
                out.append({"x": x, "y": y, "code": code, "tick": tick,
                            "capture_group": texts.get("capture_group"),
                            "isolated_drum": texts.get("isolated_drum")})
    return out


def code_to_tick(code: int) -> Optional[int]:
    """Map a linear gray code to the unique 0.2-log tick within +-0.5 code."""
    best = None
    for t in range(TICK_MIN, TICK_MAX + 1):
        predicted = round(LAMP_CODE * pow(2.718281828459045, TICK_STEP_LOG * t))
        if abs(code - predicted) <= CODE_HALFWIDTH + 1e-9:
            if best is not None:
                return None  # ambiguous
            best = t
    return best


def tick_to_code(tick: int) -> int:
    import math
    return int(round(LAMP_CODE * math.exp(TICK_STEP_LOG * tick)))


# --------------------------------------------------------------------------- #
# Event ledger
# --------------------------------------------------------------------------- #
@dataclass
class EventBundle:
    group: str
    evjson_path: str
    data: dict
    row_signature: Dict[Tuple[int, int], int] = field(default_factory=dict)  # (t,x)->signed sum y=3
    row_polarity_ok: bool = True
    row_identity: bool = True
    missing: List[Tuple[int, int]] = field(default_factory=list)

    @classmethod
    def load(cls, evjson_path: str) -> "EventBundle":
        d = json.load(open(evjson_path, "r", encoding="utf-8"))
        sig: Dict[Tuple[int, int], int] = {}
        row_sigs: Dict[int, Dict[Tuple[int, int], int]] = {}
        for t, x, y, p in d["events"]:
            key = (t, x)
            if y == READ_LINE_Y:
                sig[key] = sig.get(key, 0) + p
            rs = row_sigs.setdefault(y, {})
            rs[key] = rs.get(key, 0) + p
        # audit: at each (t,x) all row-3 events share one polarity and count==|sum|
        row3_pol: Dict[Tuple[int, int], set] = {}
        row3_count: Dict[Tuple[int, int], int] = {}
        for t, x, y, p in d["events"]:
            if y == READ_LINE_Y:
                row3_pol.setdefault((t, x), set()).add(p)
                row3_count[(t, x)] = row3_count.get((t, x), 0) + 1
        polarity_ok = all(len(v) == 1 for v in row3_pol.values())
        count_ok = all(row3_count[k] == abs(sig[k]) for k in sig)
        rows = sorted(row_sigs)
        identity = all(row_sigs[r] == row_sigs[READ_LINE_Y] for r in rows)
        return cls(group=d.get("capture_group", os.path.basename(evjson_path)),
                   evjson_path=evjson_path, data=d, row_signature=sig,
                   row_polarity_ok=polarity_ok and count_ok, row_identity=identity,
                   missing=[tuple(m) for m in d.get("missing_intervals_us", [])])

    def switch_times(self) -> List[int]:
        return sorted({t for t, _x in self.row_signature})

    def observed(self, t: int, x: int) -> int:
        return self.row_signature.get((t, x), 0)

    def is_missing_at(self, t: int) -> bool:
        return any(a <= t < b for a, b in self.missing)


# --------------------------------------------------------------------------- #
# Encoder / constraint model
# --------------------------------------------------------------------------- #
@dataclass
class Switch:
    time_us: int
    r: int                 # index of the NEW encoder row (1..4)
    df_old: int
    db_old: int
    df_new: int
    db_new: int

    def front_cols(self, x: int) -> Tuple[int, int]:
        return (x - self.df_old) % N_CELLS, (x - self.df_new) % N_CELLS

    def back_cols(self, x: int) -> Tuple[int, int]:
        return (x - self.db_old) % N_CELLS, (x - self.db_new) % N_CELLS


def switches_from_readings(readings: Sequence[Sequence[int]]) -> List[Switch]:
    sw: List[Switch] = []
    for r in range(1, len(readings)):
        t0, df0, db0 = readings[r - 1]
        t1, df1, db1 = readings[r]
        sw.append(Switch(time_us=t1, r=r, df_old=df0, db_old=db0, df_new=df1, db_new=db1))
    return sw


def predicted_signed(assign: Assignment, sw: Switch, x: int) -> int:
    f, b = assign
    fo_old, fo_new = sw.front_cols(x)
    bo_old, bo_new = sw.back_cols(x)
    return (f[fo_new] - f[fo_old]) + (b[bo_new] - b[bo_old])


def predicted_row_map(assign: Assignment, readings: Sequence[Sequence[int]]) -> Dict[int, Dict[int, int]]:
    out: Dict[int, Dict[int, int]] = {}
    for sw in switches_from_readings(readings):
        out[sw.time_us] = {x: predicted_signed(assign, sw, x) for x in range(N_CELLS)}
    return out


# --------------------------------------------------------------------------- #
# Exhaustive CSP: enumerate all tick assignments consistent with equalities + anchors
# --------------------------------------------------------------------------- #
DOMAIN = list(range(TICK_MIN, TICK_MAX + 1))


@dataclass
class Constraint:
    # list of (var_index, coefficient); var index 0..7 = F[c], 8..15 = B[c]
    terms: List[Tuple[int, int]]
    rhs: int
    label: str

    def vars(self) -> List[int]:
        return [v for v, _c in self.terms]


def build_constraints(bundle: EventBundle, readings: Sequence[Sequence[int]],
                     anchors: Optional[Dict[int, int]] = None,
                     use_missing_as_unknown: bool = True) -> List[Constraint]:
    """anchors: {var_index: tick} absolute cell anchors (var 0..7 F, 8..15 B)."""
    cons: List[Constraint] = []
    for sw in switches_from_readings(readings):
        if use_missing_as_unknown and bundle.is_missing_at(sw.time_us):
            continue  # no evidence: this switch is unconstrained
        for x in range(N_CELLS):
            rhs = bundle.observed(sw.time_us, x)
            fo_old, fo_new = sw.front_cols(x)
            bo_old, bo_new = sw.back_cols(x)
            terms = [
                (fo_new, +1), (fo_old, -1),
                (8 + bo_new, +1), (8 + bo_old, -1),
            ]
            cons.append(Constraint(terms, rhs, f"t={sw.time_us} x={x}"))
    if anchors:
        for var, tick in anchors.items():
            cons.append(Constraint([(var, 1)], tick, f"anchor var={var} tick={tick}"))
    return cons


def solve_csp(constraints: Sequence[Constraint], max_solutions: int = 200000,
             collect: bool = True) -> Tuple[List[Assignment], Dict[int, Tuple[int, int, set]]]:
    """DFS with interval pruning + MRV. Returns solutions and per-var stats."""
    nvars = 16
    doms: List[set] = [set(DOMAIN) for _ in range(nvars)]
    # apply anchor constraints first via propagation
    cons = list(constraints)

    def prune(domains: List[set]) -> bool:
        changed = True
        while changed:
            changed = False
            for con in cons:
                # Exact integer interval pruning for each term using the
                # min/max sum of the other terms. Coefficients are integers.
                for idx, (v, c) in enumerate(con.terms):
                    lo_sum = hi_sum = 0
                    for j, (v2, c2) in enumerate(con.terms):
                        if j == idx:
                            continue
                        vals = domains[v2]
                        if not vals:
                            return False
                        vmin, vmax = min(vals), max(vals)
                        if c2 > 0:
                            lo_sum += c2 * vmin
                            hi_sum += c2 * vmax
                        else:
                            lo_sum += c2 * vmax
                            hi_sum += c2 * vmin
                    # c*z must lie in [rhs-hi_sum, rhs-lo_sum]
                    L = con.rhs - hi_sum
                    U = con.rhs - lo_sum
                    if c == 1:
                        z_lo, z_hi = L, U
                    elif c == -1:
                        z_lo, z_hi = -U, -L
                    else:
                        raise ValueError(f"unsupported coefficient {c}")
                    newd = {z for z in domains[v] if z_lo <= z <= z_hi}
                    if not newd:
                        return False
                    if newd != domains[v]:
                        domains[v] = newd
                        changed = True
        return True

    if not prune(doms):
        return [], {}

    solutions: List[Assignment] = []
    nodes = 0

    def dfs(domains: List[set]):
        nonlocal nodes
        nodes += 1
        if len(solutions) >= max_solutions:
            return
        if all(len(d) == 1 for d in domains):
            assign = tuple(next(iter(d)) for d in domains)
            # verify exactly
            for con in cons:
                val = sum(c * assign[v] for v, c in con.terms)
                if val != con.rhs:
                    return
            F = tuple(assign[0:8])
            B = tuple(assign[8:16])
            solutions.append((F, B))
            return
        # MRV among unassigned
        v = min((i for i in range(nvars) if len(domains[i]) > 1),
                key=lambda i: (len(domains[i]), i))
        for val in sorted(domains[v]):
            nd = [set(d) for d in domains]
            nd[v] = {val}
            if prune(nd):
                dfs(nd)
            if len(solutions) >= max_solutions:
                return

    dfs(doms)
    stats: Dict[int, Tuple[int, int, set]] = {}
    for i in range(nvars):
        vals = {a[0][i] if i < 8 else a[1][i - 8] for a in solutions}
        if vals:
            stats[i] = (min(vals), max(vals), vals)
    return solutions, stats


def anchors_from_isolation(png_path: str, isolated_drum: str, photo_df: int, photo_db: int,
                           photo_phase_row: int = 0) -> Dict[int, int]:
    """Map PNG measured detector columns to drum cell vars at the photo phase."""
    cells = isolation_cells(png_path)
    anchors: Dict[int, int] = {}
    for cell in cells:
        x = cell["x"]
        t = cell["tick"]
        if t is None:
            raise ValueError(f"ambiguous/unknown code {cell['code']} at x={x} in {png_path}")
        if isolated_drum == "front":
            col = (x - photo_df) % N_CELLS
            anchors[col] = t          # F[col]
        elif isolated_drum == "back":
            col = (x - photo_db) % N_CELLS
            anchors[8 + col] = t      # B[col]
        else:
            raise ValueError(isolated_drum)
    return anchors


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def fmt_pattern(p: Sequence[int]) -> str:
    return "[" + ",".join(f"{t:+d}" for t in p) + "]"


def ranges_from_solutions(solutions: Sequence[Assignment]) -> Dict[str, List[dict]]:
    out = {"front": [], "back": []}
    if not solutions:
        for layer in ("front", "back"):
            for c in range(N_CELLS):
                out[layer].append({"cell": c, "min_tick": None, "max_tick": None,
                                  "values": [], "fixed": False, "log_range": None,
                                  "transmittance_range": None})
        return out
    for layer, idx0 in (("front", 0), ("back", 8)):
        for c in range(N_CELLS):
            vals = sorted({(F if layer == "front" else B)[c] for F, B in solutions})
            out[layer].append({
                "cell": c,
                "min_tick": min(vals), "max_tick": max(vals),
                "values": vals,
                "fixed": len(vals) == 1,
                "log_range": [round(0.2 * min(vals), 2), round(0.2 * max(vals), 2)],
                "transmittance_range": [round(pow(2.718281828459045, 0.2 * min(vals)), 4),
                                        round(pow(2.718281828459045, 0.2 * max(vals)), 4)],
            })
    return out


def save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=False)
