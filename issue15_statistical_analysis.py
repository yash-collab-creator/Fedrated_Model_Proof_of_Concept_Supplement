"""Seed-paired tests, bootstrap intervals and Holm correction for Issue 15."""
from pathlib import Path
import argparse
import numpy as np, pandas as pd
from scipy import stats
HERE=Path(__file__).resolve().parent
ROOT=HERE/'issue15_validation_final'
METRICS=['global_macro_f1','mean_client_macro_f1','worst_client_macro_f1','influence_l1_from_uniform']
COMPARATORS=['fedavg_available','freshness_only','debt_only','participation_history','reliability_aware','participation_fair_selection','raaa_reference']

def holm(pvals):
 p=np.asarray(pvals,float);p=np.where(np.isfinite(p),p,1.0);n=len(p);order=np.argsort(p);adj=np.empty(n);running=0.0
 for rank,idx in enumerate(order):
  running=max(running,min(1.0,(n-rank)*p[idx]));adj[idx]=running
 return adj

def paired_test(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d)
 t=stats.ttest_rel(a,b,nan_policy='omit')
 try:w=stats.wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='auto')
 except (ValueError,ZeroDivisionError):w=type('R',(),{'statistic':0.0,'pvalue':1.0})()
 if not np.isfinite(w.pvalue):w=type('R',(),{'statistic':0.0,'pvalue':1.0})()
 rng=np.random.default_rng(1729+n);boot=np.mean(rng.choice(d,size=(2000,n),replace=True),axis=1)
 lo,hi=np.quantile(boot,[.025,.975])
 return {'n_pairs':n,'mean_difference':d.mean(),'sd_difference':d.std(ddof=1),
         'bootstrap_ci95_low':lo,'bootstrap_ci95_high':hi,'paired_t':t.statistic,
         'paired_t_p':t.pvalue,'wilcoxon_stat':w.statistic,'wilcoxon_p':w.pvalue}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['breast_cancer','heart_statlog']);ap.add_argument('--phase',required=True,choices=['core','ablation','sensitivity']);a=ap.parse_args()
 ds=a.dataset
 if a.phase in ('core','ablation'):
  raw=pd.read_csv(ROOT/'issue15_core_raw_runs.csv');raw=raw[raw.dataset==ds]
  rows=[]
  for keys,g in raw.groupby(['dataset','scenario','alpha']):
   pv={m:g[g.method==m].set_index('seed').sort_index() for m in g.method.unique()}
   comps=COMPARATORS if a.phase=='core' else ['debt_only','freshness_only']
   for comp in comps:
    for metric in METRICS:
     st=paired_test(pv['bdf_combined'][metric],pv[comp][metric])
     rows.append(dict(zip(['dataset','scenario','alpha'],keys),comparison=f'bdf_combined - {comp}',metric=metric,**st))
  out=pd.DataFrame(rows);out['holm_p_wilcoxon']=holm(out.wilcoxon_p);out['holm_significant_0_05']=out.holm_p_wilcoxon<.05
  name=f'issue15_{a.phase}_{ds}.csv'
  out.to_csv(ROOT/name,index=False)
  print(ds,a.phase,'tests',len(out),'min raw p',out.wilcoxon_p.min(),'min Holm p',out.holm_p_wilcoxon.min(),'significant',int(out.holm_significant_0_05.sum()))
 else:
  raw=pd.read_csv(ROOT/'issue15_sensitivity_raw.csv');raw=raw[raw.dataset==ds]
  rows=[]
  for keys,g in raw.groupby(['dataset']):
   pv={k:v.set_index('seed').sort_index() for k,v in g.groupby('parameter_setting')}
   for setting in ['low_debt_strength','slow_freshness_decay','fast_freshness_decay','high_debt_strength']:
    for metric in METRICS:
     st=paired_test(pv[setting][metric],pv['pilot_default'][metric])
     rows.append({'dataset':ds,'comparison':f'{setting} - pilot_default','metric':metric,**st})
  out=pd.DataFrame(rows);out['holm_p_wilcoxon_by_metric']=np.nan
  for metric,ix in out.groupby('metric').groups.items():out.loc[ix,'holm_p_wilcoxon_by_metric']=holm(out.loc[ix,'wilcoxon_p'])
  name=f'issue15_sensitivity_tests_{ds}.csv';out.to_csv(ROOT/name,index=False)
  print(ds,'sensitivity tests',len(out),'min raw p',out.wilcoxon_p.min())
if __name__=='__main__':main()
