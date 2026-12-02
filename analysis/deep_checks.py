#!/usr/bin/env python3
"""Deeper checks: full raw event-stream replay for the canonical pair, and
standalone CSP solves for the planted conflict / missing-packet return groups
to characterize what each record can and cannot explain by itself."""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drum_forensics import (  # noqa: E402
    EventBundle, isolation_cells, anchors_from_isolation, build_constraints,
    solve_csp, ranges_from_solutions, predicted_row_map, fmt_pattern,
    switches_from_readings, predicted_signed, save_json,
)

DATA = "/workspace/data/drum-layer-inputs"
OUT = "/workspace/forensic"
card = json.load(open(os.path.join(DATA, "drum-card.json"), encoding="utf-8"))
CASES = {c["capture_group"]: c for c in card["cases"]}
F_STAR = (-4, -2, -3, -2, -5, -3, -2, -4)
B_STAR = (-4, -6, -3, -5, -4, -2, -5, -3)


def full_replay(group, pair=(F_STAR, B_STAR)):
    case = CASES[group]
    d = json.load(open(os.path.join(DATA, case["evjson"]), encoding="utf-8"))
    readings = case["actual_encoder_readings"]
    expected = []
    per_row_sig_ok = True
    for sw in switches_from_readings(readings):
        if any(a <= sw.time_us < b for a, b in d.get("missing_intervals_us", [])):
            continue
        for y in range(8):
            for x in range(8):
                v = predicted_signed(pair, sw, x)
                if v > 0:
                    expected += [[sw.time_us, x, y, 1] for _ in range(v)]
                elif v < 0:
                    expected += [[sw.time_us, x, y, -1] for _ in range(-v)]
    actual = [list(e) for e in d["events"]]
    ce, ca = Counter(map(tuple, expected)), Counter(map(tuple, actual))
    missing = ce - ca   # predicted but not in file
    extra = ca - ce     # in file but not predicted
    return {
        "group": group,
        "predicted_event_count": len(expected),
        "actual_event_count": len(actual),
        "exact_multiset_match": ce == ca,
        "predicted_minus_actual_kinds": sum(missing.values()),
        "actual_minus_predicted_kinds": sum(extra.values()),
        "missing_examples": [list(k) + [n] for k, n in list(missing.items())[:12]],
        "extra_examples": [list(k) + [n] for k, n in list(extra.items())[:12]],
    }


def standalone(group, anchor_phase_row=0):
    case = CASES[group]
    ev = EventBundle.load(os.path.join(DATA, case["evjson"]))
    png = os.path.join(DATA, case["isolated_photo"])
    readings = case["actual_encoder_readings"]
    r = readings[anchor_phase_row]
    _, dfp, dbp = r
    drum = case["isolated_drum"]
    anchors = anchors_from_isolation(png, drum, dfp, dbp, anchor_phase_row)
    cons = build_constraints(ev, readings, anchors=anchors)
    sols, _ = solve_csp(cons, max_solutions=300000)
    rng = ranges_from_solutions(sols)
    return {
        "group": group, "drum": drum, "anchor_phase_row": anchor_phase_row,
        "anchor_phase": r, "anchors": {str(k): v for k, v in sorted(anchors.items())},
        "n_solutions": len(sols), "capped": len(sols) >= 300000,
        "front_patterns": sorted({fmt_pattern(F) for F, B in sols}),
        "back_patterns": sorted({fmt_pattern(B) for F, B in sols}),
        "front_ranges": rng["front"], "back_ranges": rng["back"],
        "row_identity": ev.row_identity,
        "row3_polarity_ok": ev.row_polarity_ok,
    }


def main():
    out = {"full_replay": {}, "standalone": {}}
    print("### FULL RAW REPLAY with unique cross-validated pair F*=... B*=...")
    for g in ["A-01", "B-02", "A-11", "B-21"]:
        rep = full_replay(g)
        out["full_replay"][g] = rep
        print(f"{g}: pred={rep['predicted_event_count']} actual={rep['actual_event_count']} "
              f"exact_multiset={rep['exact_multiset_match']} "
              f"pred-not-file={rep['predicted_minus_actual_kinds']} file-not-pred={rep['actual_minus_predicted_kinds']}")
        if rep["missing_examples"]:
            print("   missing ex:", rep["missing_examples"][:5])
        if rep["extra_examples"]:
            print("   extra ex:", rep["extra_examples"][:5])

    print("\n### STANDALONE SOLVES (each return group + its own photo at encoder row0)")
    for g in ["A-12", "A-13", "B-21", "B-22"]:
        st = standalone(g, 0)
        out["standalone"][g] = st
        print("=" * 90)
        print(g, st["drum"], "anchors", st["anchors"], "solutions", st["n_solutions"], "capped", st["capped"],
              "rowIdentity", st["row_identity"])
        print("  F patterns:", st["front_patterns"][:12], ("..." if len(st["front_patterns"]) > 12 else ""))
        print("  B patterns:", st["back_patterns"][:12], ("..." if len(st["back_patterns"]) > 12 else ""))
    save_json(os.path.join(OUT, "deep_checks.json"), out)
    print("\nwrote", os.path.join(OUT, "deep_checks.json"))


if __name__ == "__main__":
    main()
