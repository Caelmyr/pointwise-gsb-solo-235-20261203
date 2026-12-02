#!/usr/bin/env python3
"""Archive the drum-layer forensic bundle into EventLoom's own SQLite/blob store.

Run with the environment python that has numpy/PIL and the eventloom package
(no -I needed here: this is our own archive script driving the provided workbench
on the task's own originals).

- store root: /workspace/data/eventloom-library (EVENTLOOM_DATA for the server)
- one workspace for the gsb_solo_235_3 drum task
- all 14 originals (7 evjson + 7 isolation PNG) imported as captures with role
  metadata and the encoder phase table in notes
- Result 1: custom immutable forensic record "drum-layer-forensic-record"
  (A-01 adopted front filter; certified patterns; ranges; conflicts; unresolved)
- Result 2: the native EventLoom "motion-image" (Known-motion compensated event
  image) operation on the A-01 event packet with a declared velocity, so the
  workbench view named in the task is also saved with its exact parameters.
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eventloom.store import WorkspaceStore  # noqa: E402
from eventloom.frame import from_upload  # noqa: E402
from eventloom import operations  # noqa: E402
from drum_forensics import isolation_cells  # noqa: E402

INPUT = "/workspace/data/drum-layer-inputs"
ROOT = "/workspace/data/eventloom-library"
FORE = "/workspace/forensic"
os.makedirs(FORE, exist_ok=True)

card = json.load(open(os.path.join(INPUT, "drum-card.json"), encoding="utf-8"))
CASES = {c["capture_group"]: c for c in card["cases"]}

F_STAR = [-4, -2, -3, -2, -5, -3, -2, -4]
B_STAR = [-4, -6, -3, -5, -4, -2, -5, -3]
A01_B_FAMILY = [[b + k for b in B_STAR] for k in (0, 1, 2)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_capture(store, ws_id, path, role, name, notes, extra_form=None):
    form = {
        "name": name[:104],
        "specimen_kind": role,
        "instrument": "Synthetic EventLoom two-drum transmitted-light bench (8x8 detector)",
        "orientation": "upright",
        "light_mode": "transmitted",
        "mm_per_pixel": "0.1",
        "notes": notes[:900],
    }
    if extra_form:
        form.update(extra_form)
    with open(path, "rb") as fh:
        frame = from_upload(fh, form, source_name=os.path.basename(path))
    handle = store.add_capture(ws_id, frame)
    return handle


def col_broadcast(vec, dtype=np.int32):
    return np.tile(np.asarray(vec, dtype=dtype).reshape(1, 8), (8, 1))


def main():
    store = WorkspaceStore(ROOT)
    title = "Drum-layer layered forensic record - A-01 adopted front isolation filter (gsb_solo_235_3)"
    existing = [w for w in store.workspaces() if w["title"] == title]
    if existing:
        ws_id = existing[0]["id"]
        print("reusing workspace", ws_id)
    else:
        ws = store.create_workspace(
            title,
            "data/drum-layer-inputs ; branch gsb_solo_235_3 ; row y=3 ; 8 cells/turn")
        ws_id = ws["id"]
        store.update_workspace(
            ws_id, title,
            "data/drum-layer-inputs ; branch gsb_solo_235_3 ; row y=3 ; 8 cells/turn",
            ["drum-layer", "A-01", "front-isolation-filter", "forensic-record", "gsb_solo_235_3"], 1)
        print("created workspace", ws_id)

    # ---- import every original as a capture --------------------------------
    cap_ids = {}
    for g, case in CASES.items():
        ev_path = os.path.join(INPUT, case["evjson"])
        png_path = os.path.join(INPUT, case["isolated_photo"])
        enc = json.dumps(case["actual_encoder_readings"], separators=(",", ":"))
        ev_notes = (
            f"capture_group={g}; role=event_stream mixed two-drum events; "
            f"threshold_on/off={card['threshold_on_log']} natural-log; "
            f"missing_intervals in evjson; encoder readings [time_us, front_disp_px, back_disp_px]: {enc}; "
            f"convention source_col=(x-displacement) mod 8; exercise read line y={card['native_read_line_y']}."
        )
        ev_cap = upload_capture(
            store, ws_id, ev_path, "event_stream",
            f"{g} mixed event original ({case['evjson']})", ev_notes)
        cap_ids[f"{g}_ev"] = ev_cap.id
        drum = case["isolated_drum"]
        seen = sorted({(c["x"], c["code"], c["tick"]) for c in isolation_cells(png_path)})
        seen_desc = "; ".join(f"detector x={x} code={code} -> tick {tick:+d}" for x, code, tick in seen)
        png_notes = (
            f"capture_group={g}; role=brightness_anchor isolation witness; isolated_drum={drum}; "
            f"lamp linear code={card['isolated_lamp_linear_code']}; code tolerance +-{card['isolated_brightness_code_halfwidth']}; "
            f"measured alpha=255 strips: {seen_desc}; encoder table for this group: {enc}. "
            f"One capture inserts only this one isolation filter."
        )
        png_cap = upload_capture(
            store, ws_id, png_path, "brightness_anchor",
            f"{g} {drum} isolation absolute-transmittance photo ({case['isolated_photo']})", png_notes)
        cap_ids[f"{g}_png"] = png_cap.id
        print(f"captured {g}: ev={ev_cap.id} png={png_cap.id}")

    a01_ev = store.find_capture(cap_ids["A-01_ev"], ws_id)
    a01_png = store.find_capture(cap_ids["A-01_png"], ws_id)

    # ---- consolidated machine-readable conclusion -------------------------
    stage1 = json.load(open(os.path.join(FORE, "stage1_opening_solve.json"), encoding="utf-8"))
    stage2 = json.load(open(os.path.join(FORE, "stage2_return_verification.json"), encoding="utf-8"))
    deep = json.load(open(os.path.join(FORE, "deep_checks.json"), encoding="utf-8"))

    artifact_files = [
        "map1_front_layer_A01.png", "map2_back_layer_A01.png",
        "fig3_opening_step_reconciliation.png", "fig4_return_verification.png",
        "stage1_opening_solve.json", "stage2_return_verification.json",
        "deep_checks.json", "deep_checks.log",
        "drum-layer-forensic-record_A-01.md",
    ]
    artifacts = {f: {"path": os.path.join(FORE, f),
                     "sha256": sha256_file(os.path.join(FORE, f)) if os.path.exists(os.path.join(FORE, f)) else None}
                 for f in artifact_files}
    input_hashes = {os.path.basename(p): sha256_file(p) for p in
                    [os.path.join(INPUT, f) for f in os.listdir(INPUT) if f.endswith((".evjson", ".png", ".json"))]}

    record = {
        "record_id": "DLR-A01-FRONT-235_3",
        "title_zh": "鼓层分层取证单：采信 A-01 前鼓隔离滤片与同次混合事件",
        "issued_for": "Known-motion compensated event image layered forensic workbench (EventLoom)",
        "chosen_group": "A-01",
        "chosen_filter": "A-01-isolation.png",
        "isolated_drum_signed_absolutely": "front",
        "same_session_mixed_events": "A-01-events.evjson",
        "exercise_line_y": 3,
        "cells_per_turn": 8,
        "tick_log_step": 0.2,
        "tick_domain": [-6, 0],
        "lamp_linear_code": 200,
        "code_tolerance_codes": 0.5,
        "encoder_convention": "source drum column at detector x = (x - displacement_px) mod 8",
        "a01_encoder_readings": CASES["A-01"]["actual_encoder_readings"],
        "certified_front_ticks_F": F_STAR,
        "certified_front_logT": [round(0.2 * t, 2) for t in F_STAR],
        "a01_only_back_family": {"shape_S": B_STAR, "global_offset_k": [0, 1, 2],
                                 "patterns": A01_B_FAMILY,
                                 "per_cell_ranges_ticks": stage1["A-01"]["ranges"]["back"]},
        "cross_set_comparison_B02": {
            "group": "B-02", "isolated_drum": "back",
            "anchors": {"B[0]": -4, "B[3]": -5},
            "certified_back_ticks_B": B_STAR,
            "b02_front_family_offsets_eps": [-1, 0, 1, 2],
            "rule": "separate acquisition; compared set-by-set, never merged into the A-01 record",
            "common_pair": {"F": F_STAR, "B": B_STAR},
            "exact_raw_replay": deep["full_replay"],
        },
        "zero_trigger_covered_steps_A01": [
            {"t_us": 100, "x": 3, "dF": -1, "dB": +1, "note": "front F3->F2 one OFF cancels back B3->B4 one ON"},
            {"t_us": 400, "x": 0, "dF": -1, "dB": +1, "note": "return switch F5->F0 OFF cancels B3->B0 ON"},
            {"t_us": 400, "x": 2, "dF": +1, "dB": -1, "note": "return switch F7->F2 ON cancels B5->B2 OFF"},
        ],
        "return_verification": {g: {"n_match": stage2[g]["n_match"], "n_conflict": stage2[g]["n_conflict"],
                                    "conflicts": stage2[g]["conflicts"],
                                    "missing_intervals_us": stage2[g]["missing_intervals_us"],
                                    "photo_checks": stage2[g]["photo_checks"][:2]}
                                for g in ["A-11", "A-12", "A-13", "B-21", "B-22"]},
        "a12_attribution": "A-12 conflicts explained by altered back shape B'=B*+e+k, e=[+1,0,+1,0,+1,0,+1,0], k in {0,1,2}; exact 640/640 raw replay; front stays F*.",
        "a13_unresolved": "switches at t=210 and t=315 covered by missing_intervals [210,211],[315,316]; 16 y=3 coordinates unknown, forecast only.",
        "b_track_photo_phase_caveat": "B-21/B-22 reused B-02 witness pixels; literal T1 row-0 phase mapping yields zero CSP solutions at every phase; A-line photos align at df=0.",
        "artifacts": artifacts,
        "input_sha256": input_hashes,
        "solver": "analysis/drum_forensics.py exhaustive integer CSP (interval propagation + MRV DFS, complete enumeration); analysis/analyze_stage1.py; analysis/verify_returns.py; analysis/deep_checks.py; analysis/make_figures.py",
    }
    record_path = os.path.join(FORE, "forensic_record_A-01.json")
    with open(record_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    record["artifacts"]["forensic_record_A-01.json"] = {
        "path": record_path, "sha256": sha256_file(record_path)}

    params = {
        "record_kind": "drum-layer-forensic-record",
        "capture_group": "A-01",
        "adopted_isolation_filter": "A-01-isolation.png",
        "isolated_drum": "front",
        "read_line_y": 3,
        "steps_per_turn": 8,
        "threshold_on_log": card["threshold_on_log"],
        "threshold_off_log": card["threshold_off_log"],
        "log_tick_step": 0.2,
        "log_tick_range_ticks": [-6, 0],
        "isolated_lamp_linear_code": 200,
        "encoder_readings": CASES["A-01"]["actual_encoder_readings"],
        "encoder_convention": "source_col=(x-displacement) mod 8",
        "certified_F_ticks": F_STAR,
        "A01_back_compatible_family": A01_B_FAMILY,
        "cross_validated_common_B_ticks": B_STAR,
        "evidence_boundary": "A-01 单 only signs front absolutely; back absolute offset k in {0,1,2}; B-02 is a separate comparison record",
        "figure_paths": [a["path"] for a in artifacts.values() if a and a["path"].endswith(".png")],
    }
    report = {
        "title": "Drum-layer layered forensic record DLR-A01-FRONT-235_3",
        "summary_zh": "采信 A-01 前鼓隔离滤片：前片 8 格绝对对数透过率全部签死 F=[-4,-2,-3,-2,-5,-3,-2,-4]；后片格间关系固定、整体偏移 k∈{0,1,2} 三档相容；与 B-02 后滤片套逐套比对得唯一共同对 (F*,B*) 并精确重放全部 592 条原始事件。",
        "decision": "issued",
        "common_explanation_check": "A-01 mixed events + A-01 isolation photo have 3 exhaustive common solutions (front unique); record may be issued.",
        "certified_front": {"ticks": F_STAR, "log_transmission": [round(0.2 * t, 2) for t in F_STAR],
                            "transmittance": [round(float(np.exp(0.2 * t)), 4) for t in F_STAR]},
        "back_compatible_ranges": stage1["A-01"]["ranges"]["back"],
        "zero_trigger_steps": record["zero_trigger_covered_steps_A01"],
        "return_checks": {g: {"match": stage2[g]["n_match"], "conflict": stage2[g]["n_conflict"]}
                          for g in ["A-11", "A-12", "A-13", "B-21", "B-22"]},
        "conflict_A12": stage2["A-12"]["conflicts"],
        "unresolved_A13": {"times_us": [210, 315], "reason": "missing_intervals cover the switch instants",
                           "coordinates_y3": 16},
        "artifacts": {k: v for k, v in artifacts.items()},
        "record_json": record_path,
        "default_layer": "main",
    }
    arrays = {
        "main": col_broadcast(F_STAR),
        "support": np.ones((8, 8), dtype=bool),
        "front_ticks": col_broadcast(F_STAR),
        "back_min_ticks": col_broadcast(B_STAR),
        "back_max_ticks": col_broadcast([b + 2 for b in B_STAR]),
        "back_shape_Bstar": col_broadcast(B_STAR),
        "anchor_columns_mask": np.tile(np.array([[1 if x in (1, 4) else 0 for x in range(8)]], dtype=bool), (8, 1)),
        "a12_delta_t210": col_broadcast([1, -1, 1, -1, 1, -1, 1, -1]),
        "a12_delta_t315": col_broadcast([-1, 1, -1, 1, -1, 1, -1, 1]),
    }
    result = store.create_result(ws_id, "drum-layer-forensic-record", [a01_ev, a01_png],
                                 params, report, arrays)
    print("forensic result:", result.id)

    # ---- native Known-motion compensated event image (saved workbench op) --
    mparams = {"velocity_x_px_per_us": 0.0025, "velocity_y_px_per_us": 0.0,
               "reference_us": 200.5}
    handles, mopts, mreport, marrays = operations.compute(
        store, ws_id, "motion-image", [cap_ids["A-01_ev"]], mparams)
    mresult = store.create_result(ws_id, "motion-image", handles, mopts, mreport, marrays)
    print("motion-image result:", mresult.id, "selected events:",
          mreport["statistics"]["selected_events"])

    receipt = {
        "store_root": ROOT,
        "workspace_id": ws_id,
        "workspace_title": title,
        "captures": cap_ids,
        "forensic_result_id": result.id,
        "motion_image_result_id": mresult.id,
        "record_json": record_path,
        "input_sha256": input_hashes,
    }
    with open(os.path.join(FORE, "eventloom_archive_receipt.json"), "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, ensure_ascii=False, indent=2)
    # mirror the forensic bundle into the EventLoom data root for retention
    bundle_dir = os.path.join(ROOT, "forensic-bundle")
    os.makedirs(bundle_dir, exist_ok=True)
    for f in os.listdir(FORE):
        src = os.path.join(FORE, f)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(bundle_dir, f))
    print("receipt and bundle written; bundle mirrored to", bundle_dir)


if __name__ == "__main__":
    main()
