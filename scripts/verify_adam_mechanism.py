"""Independent endpoint replay through the original layered-tree implementation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from dlgn_trainability.circuits import exhaustive_inputs, hard_tree_forward, soft_tree_forward
from dlgn_trainability.gates import gate_table


def verify():
    torch.set_num_threads(4)
    bits=exhaustive_inputs(8,torch.float64)
    truth=gate_table(dtype=torch.float64)
    target=bits.sum(-1)%2
    checks=[]
    memory=[]
    max_loss_error=max_soft_margin_error=max_p_error=0.
    for study in ("adam_state_20261123","adam_geometry_20261123"):
        folder=ROOT/"results"/study
        manifest=json.loads((folder/"manifest.json").read_text())
        assert manifest["status"]=="complete"
        for key in ("sources","protected","factorial_hashes"):
            for name,digest in manifest.get(key,{}).items():
                assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        for cohort in manifest["cohorts"]:
            if study.startswith("adam_state"):
                eligibility=pd.read_csv(folder/f"{cohort}_eligibility.csv").eligible.to_numpy()
                branch=torch.load(folder/f"{cohort}_branch.pt",weights_only=False)
                state=branch["adam"]["state"][0]
                gradient=torch.load(folder/f"{cohort}_r000_vectors.pt",weights_only=False)["gradient"]
                inherited=.999*state["exp_avg_sq"]
                fraction=inherited/(inherited+.001*gradient.square()+1e-300)
                ratio=state["exp_avg_sq"]/(gradient.square()+1e-30)
                memory.append(dict(cohort=cohort,
                    median_seed_coordinate_median_inherited_fraction=float(
                        fraction.flatten(1).median(-1).values[eligibility].median()),
                    median_seed_coordinate_median_old_v_over_g_squared=float(
                        ratio.flatten(1).median(-1).values[eligibility].median())))
            for arm in manifest["arms"]:
                if study.startswith("adam_state"):
                    logits=torch.load(folder/f"{cohort}_{arm}_vectors.pt",weights_only=False)["final_logits"]
                else:
                    logits=torch.load(folder/f"{cohort}_{arm}_final.pt",weights_only=False)
                # This implementation predates the new runner and uses layered
                # einsums rather than its explicit wire-wise interpolation.
                layers=[logits[:,:4],logits[:,4:6],logits[:,6:7]]
                with torch.no_grad():
                    hard=hard_tree_forward(bits,layers,truth)
                    soft=soft_tree_forward(bits,layers,truth,1.)
                    labels=target.unsqueeze(0).expand_as(soft)
                    recovered=(hard==labels).all(-1)
                    soft_ok=((soft>=.5)==labels.bool()).all(-1)
                    loss=F.binary_cross_entropy(soft.clamp(0,1),labels,reduction="none").mean(-1)
                    margin=((soft-.5)*(2*labels-1)).min(-1).values
                frame=pd.read_csv(folder/f"{cohort}_{arm}.csv")
                frame=frame[frame.step==3000].sort_values("seed")
                np.testing.assert_array_equal(recovered.numpy(),frame.hard_exact)
                np.testing.assert_array_equal(soft_ok.numpy(),frame.soft_exact)
                loss_error=float(np.max(np.abs(loss.numpy()-frame.loss.to_numpy())))
                margin_error=float(np.max(np.abs(margin.numpy()-frame.worst_soft_margin.to_numpy())))
                assert loss_error<1e-12 and margin_error<1e-12
                max_loss_error=max(max_loss_error,loss_error)
                max_soft_margin_error=max(max_soft_margin_error,margin_error)
                checks.append(dict(study=study,cohort=cohort,arm=arm,n=len(frame),
                                   success=int(recovered.sum()),loss_error=loss_error,margin_error=margin_error))
        effects=pd.read_csv(folder/"paired_effects.csv")
        for row in effects.itertuples():
            p=binomtest(row.wins,row.wins+row.losses,p=.5).pvalue if row.wins+row.losses else 1.
            error=abs(p-row.exact_p)
            assert error<1e-12
            max_p_error=max(max_p_error,error)
    output=ROOT/"output/adam_mechanism_20261123"
    output.mkdir(parents=True,exist_ok=True)
    result=dict(status="passed",endpoint_checks=len(checks),individual_endpoints=sum(r["n"] for r in checks),
        maximum_loss_error=max_loss_error,maximum_margin_error=max_soft_margin_error,
        maximum_exact_p_error=max_p_error,checks=checks,memory=memory,
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/"independent_verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="checks"},indent=2))


if __name__=="__main__":verify()
