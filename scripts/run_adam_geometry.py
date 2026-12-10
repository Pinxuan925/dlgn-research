"""Cross native candidate update direction and length on independent new seeds."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from run_adam_state import (ROOT, CHECKPOINTS, diagnostics, fit_branch, gradient_at,
                            protected_files, sha)
sys.path.insert(0,str(ROOT/"src"))
from dlgn_trainability.adam_state import intervene_state, vector_cosine
from dlgn_trainability.circuits import CircuitConfig, _make_logits, exhaustive_inputs
from dlgn_trainability.gates import gate_table
from run_closeout_controls import target_labels

GEOMETRY_ARMS=("keep","reset_v","length_only","direction_only")


def combine_delta(keep,reset,arm):
    """Euclidean length matching is within seed across all gate coordinates."""
    if arm=="keep":return keep
    if arm=="reset_v":return reset
    norm_k=keep.flatten(1).norm(dim=-1)
    norm_r=reset.flatten(1).norm(dim=-1)
    if arm=="length_only":
        return keep*(norm_r/norm_k.clamp_min(1e-300)).reshape(-1,1,1)
    if arm=="direction_only":
        return reset*(norm_k/norm_r.clamp_min(1e-300)).reshape(-1,1,1)
    raise ValueError(arm)


def geometry_branch(initial,state,cohort,arm,bits,truth,labels):
    live=initial.clone().requires_grad_(True)
    shadows=[initial.clone().requires_grad_(True) for _ in range(2)]
    optimizers=[torch.optim.Adam([p],lr=.05) for p in shadows]
    optimizers[0].load_state_dict(intervene_state(state,"r000"))
    optimizers[1].load_state_dict(intervene_state(state,"r010"))
    original_v=state["state"][0]["exp_avg_sq"]
    records=[]
    max_m_error=max_v_error=max_t_error=0.

    def record(step,extra=None):
        values=diagnostics(live,bits,truth,labels)
        for i in range(len(live)):
            row=dict(cohort=cohort,seed=cohort+i,arm=arm,step=step)
            row.update({k:v[i].item() for k,v in values.items()})
            if extra:row.update({k:v[i].item() for k,v in extra.items()})
            records.append(row)

    record(100)
    for step in range(101,3001):
        _,gradient=gradient_at(live,bits,truth,labels)
        before=live.detach().clone()
        for shadow,opt in zip(shadows,optimizers):
            with torch.no_grad():shadow.copy_(before)
            shadow.grad=gradient
            opt.step()
        d_keep=shadows[0].detach()-before
        d_reset=shadows[1].detach()-before
        actual=combine_delta(d_keep,d_reset,arm)
        with torch.no_grad():
            if arm=="keep":live.copy_(shadows[0])
            elif arm=="reset_v":live.copy_(shadows[1])
            else:live.add_(actual)
        if step in CHECKPOINTS:
            if not bool(torch.isfinite(live).all()):
                raise FloatingPointError(f"Nonfinite geometry logits: {cohort}/{arm}/{step}")
            states=[o.state[p] for p,o in zip(shadows,optimizers)]
            m_error=float((states[0]["exp_avg"]-states[1]["exp_avg"]).abs().max())
            t_error=float((states[0]["step"]-states[1]["step"]).abs())
            v_error=float((states[0]["exp_avg_sq"]-states[1]["exp_avg_sq"]-
                           .999**(step-100)*original_v).abs().max())
            max_m_error=max(max_m_error,m_error)
            max_t_error=max(max_t_error,t_error)
            max_v_error=max(max_v_error,v_error)
            assert m_error==0 and t_error==0 and v_error<1e-13
            record(step,dict(update_norm=actual.flatten(1).norm(dim=-1),
                             candidate_keep_norm=d_keep.flatten(1).norm(dim=-1),
                             candidate_reset_norm=d_reset.flatten(1).norm(dim=-1),
                             candidate_cosine=vector_cosine(d_keep,d_reset)))
    return pd.DataFrame(records),live.detach(),dict(max_m_error=max_m_error,max_t_error=max_t_error,
                                                  max_v_identity_error=max_v_error)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=ROOT/"results/adam_geometry_20261123")
    args=parser.parse_args()
    if args.output_dir.exists():raise FileExistsError("Use a fresh result directory")
    torch.set_num_threads(4)
    bits=exhaustive_inputs(8,torch.float64)
    truth=gate_table(dtype=torch.float64)
    labels=target_labels(bits,"parity")
    args.output_dir.mkdir(parents=True)
    sources=[Path(__file__),ROOT/"scripts/run_adam_state.py",ROOT/"src/dlgn_trainability/adam_state.py",
             ROOT/"docs/ADAM_GEOMETRY_PROTOCOL_20261123.md",ROOT/"scripts/run_closeout_controls.py",
             ROOT/"src/dlgn_trainability/circuits.py",ROOT/"src/dlgn_trainability/gates.py"]
    factorial=ROOT/"results/adam_state_20261123"
    factorial_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(factorial.iterdir()) if p.is_file()}
    frozen=protected_files()
    manifest=dict(status="running",cohorts=[90000,100000],seeds_per_cohort=100,
                  arms=list(GEOMETRY_ARMS),branch_step=100,final_step=3000,
                  sources={str(p.relative_to(ROOT)):sha(p) for p in sources},
                  protected=frozen,factorial_hashes=factorial_hashes,torch=torch.__version__)
    manifest_path=args.output_dir/"manifest.json"
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    started=time.perf_counter()
    checks=[]
    try:
        for cohort in manifest["cohorts"]:
            config=CircuitConfig(seed_start=cohort,num_seeds=100,steps=3000)
            logits=torch.cat(_make_logits(config,3,torch.float64),dim=1).detach().requires_grad_(True)
            opt=torch.optim.Adam([logits],lr=.05)
            for _ in range(100):
                _,g=gradient_at(logits,bits,truth,labels)
                logits.grad=g
                opt.step()
            initial,state=logits.detach().clone(),copy.deepcopy(opt.state_dict())
            initial_metrics=diagnostics(initial,bits,truth,labels)
            pd.DataFrame(dict(seed=np.arange(cohort,cohort+100),
                eligible=(~initial_metrics["hard_exact"]).numpy())).to_csv(
                    args.output_dir/f"{cohort}_eligibility.csv",index=False)
            torch.save(dict(logits=initial,adam=state),args.output_dir/f"{cohort}_branch.pt")
            for arm in GEOMETRY_ARMS:
                print(f"START cohort={cohort} arm={arm}",flush=True)
                frame,final,check=geometry_branch(initial,state,cohort,arm,bits,truth,labels)
                if arm in ("keep","reset_v"):
                    native_arm="r000" if arm=="keep" else "r010"
                    native,_,_,native_final=fit_branch(initial,state,native_arm,cohort,bits,truth,labels)
                    torch.testing.assert_close(final,native_final,atol=0,rtol=0)
                    np.testing.assert_array_equal(frame[frame.step==3000].hard_exact,
                                                  native[native.step==3000].hard_exact)
                    check["native_max_parameter_error"]=float((final-native_final).abs().max())
                checks.append(dict(cohort=cohort,arm=arm,**check))
                frame.to_csv(args.output_dir/f"{cohort}_{arm}.csv",index=False)
                torch.save(final,args.output_dir/f"{cohort}_{arm}_final.pt")
                print(f"DONE cohort={cohort} arm={arm} hard={frame[frame.step==3000].hard_exact.sum()}/100 "
                      f"elapsed={time.perf_counter()-started:.1f}s",flush=True)
        pd.DataFrame(checks).to_csv(args.output_dir/"validation_checks.csv",index=False)
        assert protected_files()==frozen
        assert {name:sha(ROOT/name) for name in factorial_hashes}==factorial_hashes
        manifest.update(status="complete",elapsed_seconds=time.perf_counter()-started)
    except BaseException as error:
        manifest.update(status="failed",error=repr(error),elapsed_seconds=time.perf_counter()-started)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("COMPLETE",flush=True)


if __name__=="__main__":main()
