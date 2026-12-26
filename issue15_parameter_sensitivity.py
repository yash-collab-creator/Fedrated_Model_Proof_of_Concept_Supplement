"""Issue 15 BDF parameter sensitivity; 10 matched seeds per dataset/setting."""
from pathlib import Path
import argparse, sys, time
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from issue15_rigorous_validation import run_one

SETTINGS=[
    (0.25,0.45,"low_debt_strength"),
    (0.75,0.15,"slow_freshness_decay"),
    (0.75,0.45,"pilot_default"),
    (0.75,0.80,"fast_freshness_decay"),
    (1.50,0.45,"high_debt_strength"),
]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--datasets',nargs='+',default=['breast_cancer','heart_statlog'])
    ap.add_argument('--seeds',nargs='+',type=int,default=list(range(10)))
    ap.add_argument('--alpha',type=float,default=0.5)
    ap.add_argument('--scenario',default='severe')
    ap.add_argument('--rounds',type=int,default=25)
    ap.add_argument('--clients',type=int,default=10)
    ap.add_argument('--local-epochs',type=int,default=2)
    ap.add_argument('--heart-data-file',default=str(HERE/'heart_statlog_10seed'/'heart.dat'))
    ap.add_argument('--output-dir',default=str(HERE/'issue15_validation_final'))
    a=ap.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]; t0=time.time()
    for ds in a.datasets:
      for lam,gam,label in SETTINGS:
       for seed in a.seeds:
        r=run_one(ds,seed,a.scenario,a.alpha,a.rounds,a.clients,a.local_epochs,
                  lambda_b=lam,gamma_s=gam,heart_data_file=a.heart_data_file,
                  methods=['bdf_combined'])
        for x in r: x['parameter_setting']=label
        rows.extend(r)
        pd.DataFrame(rows).to_csv(out/'issue15_sensitivity_raw_partial.csv',index=False)
        print(f'{ds} {label} seed={seed} elapsed={time.time()-t0:.1f}s',flush=True)
    raw=pd.DataFrame(rows); raw.to_csv(out/'issue15_sensitivity_raw.csv',index=False)
    summary=(raw.groupby(['dataset','scenario','alpha','parameter_setting','lambda_b','gamma_s'])
             .agg(n_seeds=('seed','nunique'),global_macro_f1_mean=('global_macro_f1','mean'),
                  global_macro_f1_sd=('global_macro_f1','std'),mean_client_f1_mean=('mean_client_macro_f1','mean'),
                  worst_client_f1_mean=('worst_client_macro_f1','mean'),
                  influence_l1_mean=('influence_l1_from_uniform','mean')).reset_index())
    summary.to_csv(out/'issue15_sensitivity_summary.csv',index=False)
    print(summary.to_string(index=False))
if __name__=='__main__':main()
