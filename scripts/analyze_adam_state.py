"""Recalculate all predeclared paired Adam-state contrasts from per-seed data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from dlgn_trainability.adam_state import ARMS, vector_cosine
from analyze_circuit_followup import exact_paired_p, wilson

CONTRASTS = (
    ("full_restart", "r000", "r111"),
    ("m_only", "r000", "r100"),
    ("v_only", "r000", "r010"),
    ("t_only", "r000", "r001"),
    ("m_at_full", "r011", "r111"),
    ("v_at_full", "r101", "r111"),
    ("t_at_full", "r110", "r111"),
)


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        (len(order)-np.arange(len(order)))*pvalues[order]))
    return adjusted


def bootstrap_interval(differences, rng):
    differences = np.asarray(differences, dtype=float)
    draws = rng.choice(differences, size=(10000,len(differences)), replace=True).mean(-1)
    return np.quantile(draws,[.025,.975])


def analyze(folder):
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise RuntimeError("Training must be complete")
    for name, expected in manifest["protected"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    for name, expected in manifest["sources"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    rates, effects, factor_rows, early_rows, formula_checks = [], [], [], [], []
    rng = np.random.default_rng(231123)
    for cohort in manifest["cohorts"]:
        eligibility = pd.read_csv(folder/f"{cohort}_eligibility.csv").set_index("seed").eligible
        frames = [pd.read_csv(folder/f"{cohort}_{arm}.csv") for arm in ARMS]
        data = pd.concat(frames,ignore_index=True)
        assert not data.duplicated(["seed","arm","step"]).any()
        assert (data.groupby(["arm","step"]).size()==100).all()
        initial = data[data.step==100].pivot(index="seed",columns="arm",values="loss")
        assert initial.sub(initial["r000"],axis=0).abs().max().max()==0
        start_ok = data[data.step==100].pivot(index="seed",columns="arm",values="hard_exact")
        assert (start_ok.eq(start_ok["r000"],axis=0)).all().all()
        np.testing.assert_array_equal(eligibility.loc[start_ok.index],~start_ok.r000)
        end = data[data.step==3000].pivot(index="seed",columns="arm",values="hard_exact")
        assert list(end.index)==list(range(cohort,cohort+100))
        selected = end.loc[eligibility[eligibility].index].astype(int)
        for population, frame in (("eligible",selected),("all",end.astype(int))):
            for arm in ARMS:
                n,k=len(frame),int(frame[arm].sum())
                lo,hi=wilson(k,n)
                rates.append(dict(cohort=cohort,population=population,arm=arm,n=n,success=k,
                                  rate=k/n,wilson_low=lo,wilson_high=hi))
        cohort_effects=[]
        for name,control,treatment in CONTRASTS:
            delta=(selected[treatment]-selected[control]).to_numpy()
            lo,hi=bootstrap_interval(delta,rng)
            wins,losses=int((delta>0).sum()),int((delta<0).sum())
            cohort_effects.append(dict(cohort=cohort,comparison=name,control=control,treatment=treatment,
                n=len(delta),control_success=int(selected[control].sum()),
                treatment_success=int(selected[treatment].sum()),difference=delta.mean(),
                wins=wins,losses=losses,bootstrap_low=lo,bootstrap_high=hi,
                exact_p=exact_paired_p(wins,losses)))
        adjusted=holm([row["exact_p"] for row in cohort_effects])
        for row,p in zip(cohort_effects,adjusted):
            row["holm_p"]=p
        effects.extend(cohort_effects)
        # Paired factorial effects average over all levels of the other factors.
        for subset,name in (((0,),"m"),((1,),"v"),((2,),"t"),
                            ((0,1),"m:v"),((0,2),"m:t"),((1,2),"v:t"),
                            ((0,1,2),"m:v:t")):
            value=np.zeros(len(selected))
            for arm in ARMS:
                sign=np.prod([1 if arm[j+1]=="1" else -1 for j in subset])
                value+=sign*selected[arm].to_numpy()/(2**(3-len(subset)))
            lo,hi=bootstrap_interval(value,rng)
            factor_rows.append(dict(cohort=cohort,term=name,n=len(value),effect=value.mean(),
                                    bootstrap_low=lo,bootstrap_high=hi))
        vectors={arm:torch.load(folder/f"{cohort}_{arm}_vectors.pt",weights_only=False) for arm in ARMS}
        first=data[data.step==101].set_index(["arm","seed"])
        eligible_mask=eligibility.to_numpy()
        for arm in ARMS:
            vec=vectors[arm]
            error=float((vec["actual_update"]-vec["predicted_update"]).abs().max())
            assert error<=3e-14
            torch.testing.assert_close(vec["gradient"],vectors["r000"]["gradient"],atol=0,rtol=0)
            formula_checks.append(dict(cohort=cohort,arm=arm,maximum_formula_error=error))
            frame=first.loc[arm].loc[eligibility[eligibility].index]
            row=dict(cohort=cohort,arm=arm,n=len(frame))
            for column in ["pre_gradient_norm","update_norm","cosine_negative_gradient",
                           "actual_loss_change","alignment_change","linear_loss_change"]:
                row["median_"+column]=float(frame[column].median())
            update=vec["actual_update"]
            for ref,label in (("r000","continuation"),("r111","full_restart")):
                other=vectors[ref]["actual_update"]
                ratio=update.flatten(1).norm(dim=-1)/other.flatten(1).norm(dim=-1).clamp_min(1e-300)
                row["median_norm_ratio_to_"+label]=float(ratio[eligible_mask].median())
                row["median_cosine_to_"+label]=float(vector_cosine(update,other)[eligible_mask].median())
            early_rows.append(row)
    outputs={"rates":pd.DataFrame(rates),"paired_effects":pd.DataFrame(effects),
             "factorial_effects":pd.DataFrame(factor_rows),"first_update_summary":pd.DataFrame(early_rows),
             "formula_checks":pd.DataFrame(formula_checks)}
    for name,frame in outputs.items():
        frame.to_csv(folder/f"{name}.csv",index=False)
    summary={name:frame.to_dict(orient="records") for name,frame in outputs.items()}
    summary["analysis_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary["uncertainty"]="Paired seed-bootstrap percentile 95%; Holm over seven contrasts per cohort"
    (folder/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(outputs["rates"].query("population == 'eligible'").to_string(index=False))
    print(outputs["paired_effects"].to_string(index=False))
    print(outputs["first_update_summary"].to_string(index=False))
    return outputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--result-dir",type=Path,default=ROOT/"results/adam_state_20261123")
    args=parser.parse_args()
    analyze(args.result_dir)


if __name__=="__main__":
    main()
