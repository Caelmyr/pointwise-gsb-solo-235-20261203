#!/usr/bin/env python3
"""Stage 2 verification against the independent-return groups.

Uses the drum pair fixed by the opening A-01 record (front filter adopted):
  F* = [-4,-2,-3,-2,-5,-3,-2,-4]  (all 8 front cells signed from A-01 + photo)
  B* = [-4,-6,-3,-5,-4,-2,-5,-3]  (the delta=-1 member of A-01's back family,
                                    independently signed by the B-02 opening set;
                                    the A-01 record alone only knows B up to a
                                    global offset delta in {-1,0,+1}).

For every return group we predict row-3 crossings from its OWN encoder table,
compare with the actual signed ledger (and raw multiplicity/polarity), and
record exact conflicts. Missing switches stay UNKNOWN.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drum_forensics import (  # noqa: E402
    EventBundle, isolation_cells, anchors_from_isolation, build_constraints,
    solve_csp, ranges_from_solutions, predicted_row_map, fmt_pattern,
    save_json,
)

DATA = "/workspace/data/drum-layer-inputs"
OUT = "/workspace/forensic"
os.makedirs(OUT, exist_ok=True)
card = json.load(open(os.path.join(DATA, "drum-card.json"), encoding="utf-8"))
CASES = {c["capture_group"]: c for c in card["cases"]}

F_STAR = (-4, -2, -3, -2, -5, -3, -2, -4)
B_STAR = (-4, -6, -3, -5, -4, -2, -5, -3)
# A-01-only compatible back offsets: B = B_A01_base + delta
B_A01_BASE = (-3, -5, -2, -4, -3, -1, -4, -2)
A01_B_DELTAS = (-1, 0, 1)


def raw_row3_multiset(ev: EventBundle):
    """Return {(t,x): {polarity: count}} and per-coordinate full event list."""
    agg = {}
    for t, x, y, p in ev.data["events"]:
        if y == 3:
            d = agg.setdefault((t, x), {1: 0, -1: 0})
            d[p] += 1
    return agg


def verify_group(group: str, pair=(F_STAR, B_STAR), photo_phase_row: int = 0):
    case = CASES[group]
    ev = EventBundle.load(os.path.join(DATA, case["evjson"]))
    readings = case["actual_encoder_readings"]
    pred = predicted_row_map(pair, readings)
    raw = raw_row3_multiset(ev)

    rows = []
    n_match = n_conflict = n_unseen_pred = 0
    conflicts = []
    for sw_t in [r[0] for r in readings[1:]]:
        missing = ev.is_missing_at(sw_t)
        for x in range(8):
            p = pred[sw_t][x]
            obs_signed = ev.observed(sw_t, x)  # 0 if no row3 events
            rawc = raw.get((sw_t, x), {1: 0, -1: 0})
            if missing:
                status = "missing_packet"
                rows.append({"t": sw_t, "x": x, "predicted_signed": p,
                             "observed_signed": None, "raw": rawc,
                             "status": status})
                continue
            # expected raw multiset from prediction
            exp_raw = {1: abs(p), -1: 0} if p > 0 else ({1: 0, -1: abs(p)} if p < 0 else {1: 0, -1: 0})
            if obs_signed == p and rawc == exp_raw:
                status = "match"
                n_match += 1
            else:
                status = "CONFLICT"
                n_conflict += 1
                conflicts.append({"t_us": sw_t, "x": x, "y": 3,
                                  "predicted_signed_ticks": p,
                                  "predicted_crossings": abs(p),
                                  "predicted_polarity": (1 if p > 0 else -1 if p < 0 else 0),
                                  "observed_signed_sum": obs_signed,
                                  "observed_raw_polarity_counts": rawc,
                                  "event_file": case["evjson"]})
            rows.append({"t": sw_t, "x": x, "predicted_signed": p,
                         "observed_signed": obs_signed, "raw": rawc,
                         "status": status})
        # predicted crossings at coordinates with NO observed events and not missing
        if not missing:
            for x in range(8):
                if (sw_t, x) not in raw and pred[sw_t][x] != 0:
                    n_unseen_pred += 1
    # photo check at chosen phase
    cells = isolation_cells(os.path.join(DATA, case["isolated_photo"]))
    r0 = readings[photo_phase_row]
    _, df_p, db_p = r0
    drum = case["isolated_drum"]
    photo_checks = []
    for c in cells:
        x = c["x"]
        if drum == "front":
            col = (x - df_p) % 8
            expected_tick = pair[0][col]
        else:
            col = (x - db_p) % 8
            expected_tick = pair[1][col]
        photo_checks.append({"x": x, "detector_y_strip": c["y"], "code": c["code"],
                             "measured_tick": c["tick"], "photo_phase_row": photo_phase_row,
                             "phase_time": r0[0], "disp": df_p if drum == "front" else db_p,
                             "source_col": col, "pair_tick_here": expected_tick,
                             "photo_matches_pair": c["tick"] == expected_tick})
    return {
        "group": group, "isolated_drum": drum,
        "evjson": case["evjson"], "isolated_photo": case["isolated_photo"],
        "encoder_readings": readings,
        "missing_intervals_us": ev.missing,
        "pair_used": {"front": list(pair[0]), "back": list(pair[1])},
        "n_coordinate_checks": len(rows),
        "n_match": n_match, "n_conflict": n_conflict,
        "conflicts": conflicts,
        "photo_checks": photo_checks,
        "grid_rows": rows,
    }


def main():
    result = {}
    for g in ["A-11", "A-12", "A-13", "B-21", "B-22"]:
        result[g] = verify_group(g)
        r = result[g]
        print("=" * 100)
        print(f"{g} ({r['isolated_drum']}) missing={r['missing_intervals_us']} "
              f"matches={r['n_match']} conflicts={r['n_conflict']}")
        print(" predicted vs observed signed grids (t rows):")
        readings = CASES[g]["actual_encoder_readings"]
        for t in [row[0] for row in readings[1:]]:
            prows = [q for q in r["grid_rows"] if q["t"] == t]
            ps = " ".join(f"{q['predicted_signed']:>3}" for q in prows)
            os_ = " ".join(f"{(q['observed_signed'] if q['observed_signed'] is not None else '?'):>3}"
                           for q in prows)
            st = " ".join(("  ." if q["status"] == "match" else
                           (" ?? " if q["status"] == "missing_packet" else " XX ")) for q in prows)
            print(f"  t={t:>3} pred [{ps}]")
            print(f"         obs  [{os_}]")
            print(f"         stat [{st}]")
        print(" photo checks (phase row0):")
        for pc in r["photo_checks"]:
            print(f"   x={pc['x']} code={pc['code']} measured_tick={pc['measured_tick']} "
                  f"at d={pc['disp']} -> source col {pc['source_col']} pair_tick={pc['pair_tick_here']} "
                  f"match={pc['photo_matches_pair']}")
        for cf in r["conflicts"]:
            print(f"  CONFLICT {g} t={cf['t_us']}us x={cf['x']} y=3: "
                  f"pred {cf['predicted_signed_ticks']:+d} ({cf['predicted_crossings']} "
                  f"{'ON' if cf['predicted_polarity']>0 else 'OFF'}) vs obs signed "
                  f"{cf['observed_signed_sum']:+d} raw={cf['observed_raw_polarity_counts']}")
    save_json(os.path.join(OUT, "stage2_return_verification.json"), result)

    # Also: A-01 record-only back-offset family predictions on A-11 must be identical
    print("=" * 100)
    print("A-01-only back offset family vs A-11 (differences are offset-invariant):")
    ev11 = EventBundle.load(os.path.join(DATA, "A-11-events.evjson"))
    readings11 = CASES["A-11"]["actual_encoder_readings"]
    for dlt in A01_B_DELTAS:
        B = tuple(b + dlt for b in B_A01_BASE)
        pm = predicted_row_map((F_STAR, B), readings11)
        mism = []
        for t in ev11.switch_times():
            for x in range(8):
                if pm[t][x] != ev11.observed(t, x):
                    mism.append((t, x, pm[t][x], ev11.observed(t, x)))
        print(f"  delta={dlt:+d} B={fmt_pattern(B)} mismatches vs A-11: {len(mism)} {mism[:6]}")
    print("wrote", os.path.join(OUT, "stage2_return_verification.json"))


if __name__ == "__main__":
    main()
