#!/usr/bin/env python3
"""Stage 1: solve the two public opening records (A-01 front filter, B-02 back).

For each group: load its own mixed event stream + its own isolation PNG + the
encoder table from the work card, anchor the isolated drum's two seen cells at
the first encoder phase, enumerate every tick pattern compatible with all
observed row-3 signed crossings and the [-6,0] tick domain.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drum_forensics import (  # noqa: E402
    EventBundle, isolation_cells, anchors_from_isolation, build_constraints,
    solve_csp, ranges_from_solutions, fmt_pattern, switches_from_readings,
    predicted_row_map, save_json, code_to_tick, tick_to_code,
)

DATA = "/workspace/data/drum-layer-inputs"
OUT = "/workspace/forensic"
os.makedirs(OUT, exist_ok=True)

card = json.load(open(os.path.join(DATA, "drum-card.json"), encoding="utf-8"))
CASES = {c["capture_group"]: c for c in card["cases"]}


def analyze_group(group: str, photo_phase_row: int = 0, max_solutions: int = 500000):
    case = CASES[group]
    ev = EventBundle.load(os.path.join(DATA, case["evjson"]))
    png = os.path.join(DATA, case["isolated_photo"])
    cells = isolation_cells(png)
    readings = case["actual_encoder_readings"]
    r0 = readings[photo_phase_row]
    t_phase, df_p, db_p = r0
    drum = case["isolated_drum"]
    anchors = anchors_from_isolation(png, drum, df_p, db_p, photo_phase_row)
    cons = build_constraints(ev, readings, anchors=anchors,
                             use_missing_as_unknown=True)
    sols, stats = solve_csp(cons, max_solutions=max_solutions)
    ranges = ranges_from_solutions(sols)

    # audit: does the raw row-3 ledger obey single-polarity multiplicity?
    audit = {
        "group": group,
        "isolated_drum": drum,
        "evjson": case["evjson"],
        "isolated_photo": case["isolated_photo"],
        "photo_phase_row": photo_phase_row,
        "photo_phase_time_us": t_phase,
        "photo_encoder": {"front_displacement_px": df_p, "back_displacement_px": db_p},
        "png_measured_cells": cells,
        "code_tick_check": [
            {"code": c["code"], "tick": c["tick"],
             "predicted_code_for_tick": tick_to_code(c["tick"]) if c["tick"] is not None else None}
            for c in cells
        ],
        "anchors_var_to_tick": {str(k): v for k, v in sorted(anchors.items())},
        "n_events_total": len(ev.data["events"]),
        "row3_single_polarity_and_count_ok": ev.row_polarity_ok,
        "all_rows_share_row3_signature": ev.row_identity,
        "missing_intervals_us": ev.missing,
        "switch_times_with_row3_evidence": ev.switch_times(),
        "n_constraints": len(cons),
        "n_solutions_enumerated": len(sols),
        "capped": len(sols) >= max_solutions,
        "ranges": ranges,
        "distinct_front_patterns": sorted({fmt_pattern(F) for F, B in sols}),
        "distinct_back_patterns": sorted({fmt_pattern(B) for F, B in sols}),
        "example_solutions": [
            {"front": list(F), "back": list(B)} for F, B in sols[:24]
        ],
    }
    return audit, ev, readings, sols


def main():
    all_audit = {}
    for g in ["A-01", "B-02"]:
        audit, ev, readings, sols = analyze_group(g)
        all_audit[g] = audit
        print("=" * 100)
        print(f"GROUP {g}  isolated={audit['isolated_drum']}  "
              f"photo phase t={audit['photo_phase_time_us']} "
              f"df={audit['photo_encoder']['front_displacement_px']} "
              f"db={audit['photo_encoder']['back_displacement_px']}")
        print(" PNG cells:", [(c['x'], c['code'], 'tick', c['tick']) for c in audit['png_measured_cells']])
        print(" anchors (var 0-7=F, 8-15=B):", audit["anchors_var_to_tick"])
        print(" row3 ledger audit ok:", audit["row3_single_polarity_and_count_ok"],
              "| all rows identical to y=3:", audit["all_rows_share_row3_signature"])
        print(" solutions:", audit["n_solutions_enumerated"], "capped:", audit["capped"])
        print(" distinct FRONT patterns:")
        for p in audit["distinct_front_patterns"]:
            print("   F", p)
        print(" distinct BACK patterns:")
        for p in audit["distinct_back_patterns"]:
            print("   B", p)
        for layer in ("front", "back"):
            print(f" {layer} cell ranges (ticks):")
            for r in audit["ranges"][layer]:
                tag = "FIXED" if r["fixed"] else "range"
                print(f"   c{r['cell']}: [{r['min_tick']:+d},{r['max_tick']:+d}] {tag} "
                      f"values={r['values']} lnT={r['log_range']} T={r['transmittance_range']}")
    save_json(os.path.join(OUT, "stage1_opening_solve.json"), all_audit)
    print("\nwrote", os.path.join(OUT, "stage1_opening_solve.json"))


if __name__ == "__main__":
    main()
