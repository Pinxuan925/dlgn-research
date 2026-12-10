"""Independent truth-table evaluation of every saved follow-up snapshot."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/followup_2026-10-17"
sys.path.insert(0, str(ROOT / "src"))
from dlgn_trainability.followup import mixed_tree_forward
from dlgn_trainability.gates import gate_table


def independent_forward(bits, layers, temperature, mask):
    # This path deliberately uses neither circuit forward function nor its
    # gate-value helper. First mix four-bit tables, then interpolate four corners.
    tables = torch.tensor([[(code >> row) & 1 for row in range(4)] for code in range(16)],
                          dtype=torch.float64)
    values = bits.unsqueeze(0).expand(layers[0].shape[0], -1, -1)
    for li, logits in enumerate(layers):
        if mask & (1 << li):
            truth = tables[logits.argmax(-1)]
        else:
            truth = torch.softmax(logits / temperature, -1) @ tables
        a, b = values[..., ::2], values[..., 1::2]
        values = ((1-a)*(1-b)*truth[:, None, :, 0] + (1-a)*b*truth[:, None, :, 1]
                  + a*(1-b)*truth[:, None, :, 2] + a*b*truth[:, None, :, 3])
    return values[..., 0]


def main():
    manifest = json.loads((FOLDER / "manifest.json").read_text())
    for name, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    assert hashlib.sha256((ROOT / "results/circuits/runs.csv").read_bytes()).hexdigest() == manifest["original_runs_sha256"]
    points = pd.read_csv(FOLDER / "endpoints.csv")
    hybrids = pd.read_csv(FOLDER / "hybrids.csv")
    records = []
    with torch.no_grad():
        for filename in sorted((FOLDER / "checkpoints").glob("*.pt")):
            # Snapshots are local tensors produced by our own runner, not untrusted downloads.
            saved = torch.load(filename, map_location="cpu", weights_only=True)
            depth, code = saved["depth"], saved["target_code"]
            bits = torch.tensor(list(itertools.product((0., 1.), repeat=2**depth)), dtype=torch.float64)
            # Independent AND/OR/parity oracle; row order does not affect aggregate scores.
            target = (bits.sum(-1) % 2 if code == 6 else
                      bits.prod(-1) if code == 8 else (bits.sum(-1) > 0).double())
            selected = points[(points.arm == saved["arm"]) & (points.depth == depth) &
                              (points.target_gate_code == code) & (points.step == saved["step"])].sort_values("seed")
            selected_hybrids = hybrids[(hybrids.arm == saved["arm"]) & (hybrids.depth == depth) &
                                      (hybrids.target_gate_code == code) & (hybrids.step == saved["step"])]
            for mask in range(1 << depth):
                output = independent_forward(bits, saved["layers"], saved["temperature"], mask)
                reference_output = mixed_tree_forward(bits, saved["layers"], gate_table(dtype=torch.float64),
                                                      saved["temperature"], mask)
                torch.testing.assert_close(output, reference_output, rtol=0, atol=1e-12)
                accuracy = ((output >= .5) == target.bool()).double().mean(-1).numpy()
                exact = accuracy == 1
                ref_accuracy = ((reference_output >= .5) == target.bool()).double().mean(-1).numpy()
                ref_exact = ref_accuracy == 1
                ref = selected_hybrids[selected_hybrids.hard_mask == mask].sort_values("seed")
                np.testing.assert_allclose(ref_accuracy, ref.accuracy, rtol=0, atol=1e-12)
                assert ref_exact.tolist() == ref.exact.tolist(), filename
                different = (output >= .5) != (reference_output >= .5)
                # Changing summation order can flip threshold labels at 0.5.
                # Verify that EVERY such disagreement is near that boundary;
                # record it, rather than claiming identical classifications.
                assert not bool((different & ((reference_output - .5).abs() > 1e-12)).any())
                if mask == 0:
                    assert ref_exact.tolist() == selected.soft_exact.tolist()
                if mask == (1 << depth)-1:
                    assert exact.tolist() == selected.hard_exact.tolist()
                    assert not bool(different.any())
                records.append({"snapshot": filename.name, "arm": saved["arm"], "depth": depth,
                                "target_code": code, "step": saved["step"], "hard_mask": mask,
                                "num_seeds": len(selected),
                                "max_absolute_output_difference": float((output-reference_output).abs().max()),
                                "near_threshold_rows": int(((reference_output - .5).abs() < 1e-12).sum()),
                                "threshold_label_disagreements": int(different.sum()),
                                "exact_classification_disagreements": int((exact != ref_exact).sum()),
                                "passed_numeric_and_saved_record_checks": True})
    pd.DataFrame(records).to_csv(FOLDER / "independent_verification.csv", index=False)
    print(f"Numeric and saved-record checks passed: {len(records)} snapshot/mask combinations")
    print(f"Near-boundary label disagreements: {sum(r['threshold_label_disagreements'] for r in records)}")
    print(f"Exact classification disagreements: {sum(r['exact_classification_disagreements'] for r in records)}")
    print("All fully discrete classifications agree exactly; inspect independent_verification.csv for mixed-layer boundary sensitivity")
    print("Source fingerprints and original-data preservation passed")


if __name__ == "__main__":
    main()
