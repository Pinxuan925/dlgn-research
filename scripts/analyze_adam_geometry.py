"""Fixed paired endpoint analysis of the update-geometry intervention."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_adam_state import ROOT, bootstrap_interval, holm
from analyze_circuit_followup import exact_paired_p, wilson
from run_adam_geometry import GEOMETRY_ARMS

CONTRASTS=(
    ("reset_v_minus_keep","keep","reset_v"),
    ("length_only_minus_keep","keep","length_only"),
    ("direction_only_minus_keep","keep","direction_only"),
    ("reset_v_minus_length_only","length_only","reset_v"),
    ("reset_v_minus_direction_only","direction_only","reset_v"),
)


def analyze(folder):
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"]=="complete"
    for group in ("sources","protected","factorial_hashes"):
        for name,digest in manifest[group].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    checks=pd.read_csv(folder/"validation_checks.csv")
    assert (checks.max_m_error==0).all() and (checks.max_t_error==0).all()
    assert checks.max_v_identity_error.max()<1e-13
    assert (checks.native_max_parameter_error.dropna()==0).all()
    rng=np.random.default_rng(231124)
    rates,effects,early=[],[],[]
    for cohort in manifest["cohorts"]:
        eligibility=pd.read_csv(folder/f"{cohort}_eligibility.csv").set_index("seed").eligible
        data=pd.concat([pd.read_csv(folder/f"{cohort}_{arm}.csv") for arm in GEOMETRY_ARMS])
        assert not data.duplicated(["seed","arm","step"]).any()
        assert (data.groupby(["arm","step"]).size()==100).all()
        initial=data[data.step==100].pivot(index="seed",columns="arm",values="loss")
        assert initial.sub(initial["keep"],axis=0).abs().max().max()==0
        end=data[data.step==3000].pivot(index="seed",columns="arm",values="hard_exact").astype(int)
        assert list(end.index)==list(range(cohort,cohort+100))
        selected=end.loc[eligibility[eligibility].index]
        for population,frame in (("eligible",selected),("all",end)):
            for arm in GEOMETRY_ARMS:
                n,k=len(frame),int(frame[arm].sum())
                lo,hi=wilson(k,n)
                rates.append(dict(cohort=cohort,population=population,arm=arm,n=n,success=k,rate=k/n,
                                  wilson_low=lo,wilson_high=hi))
        rows=[]
        for name,control,treatment in CONTRASTS:
            delta=(selected[treatment]-selected[control]).to_numpy()
            wins,losses=int((delta>0).sum()),int((delta<0).sum())
            lo,hi=bootstrap_interval(delta,rng)
            rows.append(dict(cohort=cohort,comparison=name,control=control,treatment=treatment,
                n=len(selected),control_success=int(selected[control].sum()),
                treatment_success=int(selected[treatment].sum()),difference=float(delta.mean()),
                wins=wins,losses=losses,bootstrap_low=lo,bootstrap_high=hi,
                exact_p=exact_paired_p(wins,losses)))
        for row,p in zip(rows,holm([r["exact_p"] for r in rows])):row["holm_p"]=p
        effects.extend(rows)
        first=data[data.step==101].set_index("seed").loc[eligibility[eligibility].index]
        for arm,group in first.groupby("arm"):
            early.append(dict(cohort=cohort,arm=arm,
                median_norm=float(group.update_norm.median()),
                median_keep_norm=float(group.candidate_keep_norm.median()),
                median_reset_norm=float(group.candidate_reset_norm.median()),
                median_candidate_cosine=float(group.candidate_cosine.median())))
    outputs={"rates":pd.DataFrame(rates),"paired_effects":pd.DataFrame(effects),
             "first_update_summary":pd.DataFrame(early)}
    for name,frame in outputs.items():frame.to_csv(folder/f"{name}.csv",index=False)
    summary={name:frame.to_dict(orient="records") for name,frame in outputs.items()}
    summary["analysis_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (folder/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(outputs["rates"].query("population == 'eligible'").to_string(index=False))
    print(outputs["paired_effects"].to_string(index=False))
    print(outputs["first_update_summary"].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--result-dir",type=Path,default=ROOT/"results/adam_geometry_20261123")
    analyze(parser.parse_args().result_dir)
