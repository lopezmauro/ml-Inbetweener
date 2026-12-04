import argparse
import sys
from pathlib import Path
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.motion_style import (
    SPEED_RESIDUALIZED_MASK,
    STYLE_AXIS_NAMES,
    target_steps_to_step_size_z,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit continuous motion style space in a preprocessed .pt dataset.")
    parser.add_argument("--data_pt", type=Path, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    pkg = torch.load(args.data_pt, weights_only=False)
    vecs = pkg["window_style_vecs"].float().numpy()        # (M, 11)
    valid = pkg["window_style_valid"].bool().numpy()       # (M, 11)
    speeds = pkg["window_speeds"].float().numpy()          # (M,)
    style_ids = pkg["style_ids"].long().numpy()
    mov_ids = pkg["movement_ids"].long().numpy()
    is_val = pkg["is_val"].bool().numpy()
    id_to_style = {idx: name for name, idx in pkg["style_to_id"].items()}
    id_to_mov = {idx: name for name, idx in pkg["movement_to_id"].items()}
    axis_names = pkg.get("style_axis_names", STYLE_AXIS_NAMES)
    presets = pkg["style_presets"]

    motions_mb = pkg["motions"].numel() * 4 / (1024 ** 2)
    signals_mb = pkg["frame_style_signals"].numel() * 2 / (1024 ** 2)
    print("=" * 88)
    print(f"DATASET: {args.data_pt}")
    print(f"Windows: {len(vecs)} ({int((~is_val).sum())} train / {int(is_val.sum())} val) | Styles: {len(id_to_style)}")
    print(f"RAM: motions={motions_mb:.1f} MB, frame_signals={signals_mb:.1f} MB (GPU FastPath < 1024 MB: {motions_mb < 1024})")
    mov_summary = ", ".join(f"{id_to_mov[m]}={int((mov_ids == m).sum())}" for m in sorted(id_to_mov))
    print(f"Movements: {mov_summary}")
    print(
        f"Window Speeds (m/s): p10={np.percentile(speeds, 10):.2f}, "
        f"p50={np.percentile(speeds, 50):.2f}, p90={np.percentile(speeds, 90):.2f}, max={speeds.max():.2f}"
    )

    # 1. Per-axis top/bottom style rankings + correlation with root speed.
    print("\n" + "=" * 88)
    print("PER-AXIS AUDIT (Train split medians, speed correlation r(axis, speed))")
    print("=" * 88)
    train_mask = ~is_val
    for a_idx, a_name in enumerate(axis_names):
        ok = train_mask & valid[:, a_idx]
        r_speed = float(np.corrcoef(vecs[ok, a_idx], speeds[ok])[0, 1]) if ok.sum() > 2 else 0.0
        ranked = sorted(((presets[s][a_name], s) for s in presets), key=lambda x: x[0])
        lows = ", ".join(f"{s}({v:+.2f})" for v, s in ranked[: args.top_k])
        highs = ", ".join(f"{s}({v:+.2f})" for v, s in ranked[-args.top_k :][::-1])
        tag = "speed-res" if SPEED_RESIDUALIZED_MASK[a_idx] else "geometric"
        q1, q5, q50, q95, q99 = np.percentile(vecs[ok, a_idx], [1, 5, 50, 95, 99])
        print(
            f"\n[{a_idx:02d}] {a_name:<13s} ({tag}, valid={100.0 * ok.mean() / train_mask.mean():.1f}%, "
            f"r_speed={r_speed:+.3f} | p1={q1:+.2f} p5={q5:+.2f} p50={q50:+.2f} p95={q95:+.2f} p99={q99:+.2f})"
        )
        print(f"   LOW (-): {lows}")
        print(f"  HIGH (+): {highs}")

    # 2. Cross-axis correlation matrix (flag redundant pairs |r| >= 0.65).
    print("\n" + "=" * 88)
    print("CROSS-AXIS CORRELATIONS (|r| >= 0.50)")
    print("=" * 88)
    found_corr = False
    for i in range(len(axis_names)):
        for j in range(i + 1, len(axis_names)):
            ok = train_mask & valid[:, i] & valid[:, j]
            if ok.sum() < 10:
                continue
            r = float(np.corrcoef(vecs[ok, i], vecs[ok, j])[0, 1])
            if abs(r) >= 0.50:
                found_corr = True
                print(f"  {axis_names[i]:<13s} <-> {axis_names[j]:<13s} : r = {r:+.3f}")
    if not found_corr:
        print("  None (all axis pairs have |r| < 0.50 — clean disentanglement!)")

    # 3. Walk (FW) vs Run (FR) consistency for representative styles.
    if "FW" in pkg["movement_to_id"] and "FR" in pkg["movement_to_id"]:
        fw_id = pkg["movement_to_id"]["FW"]
        fr_id = pkg["movement_to_id"]["FR"]
        probe_styles = [s for s in ("Neutral", "Angry", "Crouched", "BentForward", "Skip", "Robot", "BigSteps", "Quail", "ArmsBySide", "WildArms", "LimpLeft", "LimpRight") if s in pkg["style_to_id"]]
        show_axes = ["body_energy", "arm_energy", "bounce", "stiffness", "crouch", "step_size", "asymmetry"]
        show_idx = [axis_names.index(a) for a in show_axes]
        print("\n" + "=" * 88)
        print("WALK (FW) vs RUN (FR) SPEED-INVARIANCE CHECK")
        print("=" * 88)
        hdr = f"{'Style':<13s} {'Mov':<3s} {'v(m/s)':>6s} " + " ".join(f"{a[:8]:>8s}" for a in show_axes)
        print(hdr)
        print("-" * len(hdr))
        for s_name in probe_styles:
            sid = pkg["style_to_id"][s_name]
            for mov_name, mid in (("FW", fw_id), ("FR", fr_id)):
                sel = (style_ids == sid) & (mov_ids == mid)
                if not np.any(sel):
                    continue
                v_med = float(np.median(speeds[sel]))
                vals = []
                for idx in show_idx:
                    ok = sel & valid[:, idx]
                    vals.append(float(np.median(vecs[ok, idx])) if np.any(ok) else 0.0)
                row = f"{s_name:<13s} {mov_name:<3s} {v_med:6.2f} " + " ".join(f"{v:+8.2f}" for v in vals)
                print(row)

    # 4. Sanity-check Target Steps -> step_size z-score conversion.
    print("\n" + "=" * 88)
    print("TARGET STEPS -> step_size Z-SCORE SANITY CHECK (3.0m path in 2.0s => v=1.5 m/s)")
    print("=" * 88)
    for steps in (2, 3, 4, 5, 6, 8):
        z = target_steps_to_step_size_z(steps, path_dist_m=3.0, duration_sec=2.0, norm_stats=pkg["style_norm_stats"])
        print(f"  {steps} steps (stride={3.0 / steps:.2f} m/step, cadence={steps / 2.0:.2f} Hz) -> step_size_z = {z:+.2f}")


if __name__ == "__main__":
    main()
