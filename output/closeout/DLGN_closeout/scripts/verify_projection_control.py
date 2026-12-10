"""Check saved projection-control parameters with independent interpolation."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from verify_circuit_followup import independent_forward
from dlgn_trainability.followup import mixed_tree_forward
from dlgn_trainability.gates import gate_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/projection_control_2026-10-17")
    args = parser.parse_args()
    folder = args.result_dir
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    for group in ("source_sha256", "preserved_sha256"):
        for name, expected in manifest[group].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    points, hybrids = pd.read_csv(folder / "endpoints.csv"), pd.read_csv(folder / "hybrids.csv")
    records = []
    with torch.no_grad():
        for path in sorted((folder / "checkpoints").glob("*/*.pt")):
            cohort = path.parent.name
            saved = torch.load(path, map_location="cpu", weights_only=True)
            code, depth = saved["target_code"], saved["depth"]
            bits = torch.tensor(list(itertools.product((0., 1.), repeat=2**depth)), dtype=torch.float64)
            target = bits.sum(-1) % 2 if code == 6 else bits.prod(-1) if code == 8 else (bits.sum(-1) > 0).double()
            select = ((points.cohort == cohort) & (points.arm == saved["arm"]) &
                      (points.target_gate_code == code) & (points.step == saved["step"]))
            endpoint = points[select].sort_values("seed")
            for mask in range(1 << depth):
                independent = independent_forward(bits, saved["layers"], saved["temperature"], mask)
                reference = mixed_tree_forward(bits, saved["layers"], gate_table(dtype=torch.float64),
                                                saved["temperature"], mask)
                torch.testing.assert_close(independent, reference, rtol=0, atol=1e-12)
                labels_a, labels_b = independent >= .5, reference >= .5
                differences = labels_a != labels_b
                assert not bool((differences & ((reference-.5).abs() > 1e-12)).any())
                accuracy = (labels_b == target.bool()).double().mean(-1).numpy()
                exact_reference = accuracy == 1
                exact_independent = (labels_a == target.bool()).all(-1).numpy()
                stored = hybrids[(hybrids.cohort == cohort) & (hybrids.arm == saved["arm"]) &
                                  (hybrids.target_gate_code == code) & (hybrids.step == saved["step"]) &
                                  (hybrids.hard_mask == mask)].sort_values("seed")
                np.testing.assert_allclose(accuracy, stored.accuracy, rtol=0, atol=1e-12)
                assert exact_reference.tolist() == stored.exact.tolist()
                if mask == 0:
                    assert exact_reference.tolist() == endpoint.soft_exact.tolist()
                if mask == (1 << depth)-1:
                    assert exact_independent.tolist() == endpoint.hard_exact.tolist()
                    assert not bool(differences.any())
                records.append(dict(cohort=cohort, snapshot=path.name, hard_mask=mask,
                                    num_seeds=len(endpoint),
                                    maximum_output_difference=float((independent-reference).abs().max()),
                                    threshold_label_disagreements=int(differences.sum()),
                                    exact_classification_disagreements=int((exact_reference != exact_independent).sum()),
                                    passed=True))
    table = pd.DataFrame(records)
    table.to_csv(folder / "independent_verification.csv", index=False)
    assert table.snapshot.size == 240
    assert len(points[["cohort", "arm", "target_family", "seed"]].drop_duplicates()) == 1800
    assert manifest["new_training_trajectories"] == 1500
    print(f"Verified {len(records)} snapshot/mask combinations; source and previous-data hashes unchanged")
    print(f"Boundary label disagreements: {table.threshold_label_disagreements.sum()}; "
          f"exact-classification disagreements: {table.exact_classification_disagreements.sum()}")


if __name__ == "__main__":
    main()
