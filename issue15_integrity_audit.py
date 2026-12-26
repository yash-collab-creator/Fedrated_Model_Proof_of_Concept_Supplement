"""Integrity checks for the final Issue 15 experiment archive."""
from pathlib import Path
import json
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE/'issue15_validation_final'
raw=pd.read_csv(ROOT/'issue15_core_raw_runs.csv')
part=pd.read_csv(ROOT/'issue15_partition_audit.csv')
sens=pd.read_csv(ROOT/'issue15_sensitivity_raw.csv')
core_stats=pd.read_csv(ROOT/'issue15_core_all.csv')
ablation=pd.read_csv(ROOT/'issue15_ablation_all.csv')
sens_stats=pd.read_csv(ROOT/'issue15_sensitivity_tests.csv')
checks={}
checks['core_rows_1280']=len(raw)==1280
checks['eight_methods']=raw.method.nunique()==8
checks['all_10_seeds_per_condition']=bool((raw.groupby(['dataset','scenario','alpha','method']).seed.nunique()==10).all())
checks['no_duplicate_run_keys']=not raw.duplicated(['dataset','scenario','alpha','seed','method']).any()
checks['sixteen_conditions']=raw.groupby(['dataset','scenario','alpha']).ngroups==16
checks['all_generated_updates_delivered']=bool((raw.delivered_updates==raw.successful_generated_updates).all())
checks['BDF_debt_bounded']=raw[raw.method=='bdf_combined'].max_debt_at_end.max()<=2.0
checks['RAAA_synchronous_no_staleness']=bool((raw[raw.method=='raaa_reference'].max_delivered_staleness==0).all())
checks['partition_rows_80']=len(part)==80
checks['all_10_clients_retained']=bool((part.n_clients==10).all())
checks['train_test_coverage_complete']=bool(((part.global_train==part.sum_client_train)&(part.global_test==part.sum_client_test)).all())
checks['all_client_test_shards_have_both_classes']=bool((part.clients_with_both_test_classes==10).all())
checks['sensitivity_rows_100']=len(sens)==100
checks['core_paired_tests_448']=len(core_stats)==448
checks['ablation_tests_128']=len(ablation)==128
checks['sensitivity_tests_32']=len(sens_stats)==32
checks['no_core_comparison_significant_after_holm']=not bool(core_stats.holm_significant_0_05.any())
checks['no_ablation_comparison_significant_after_holm']=not bool((ablation.holm_p_wilcoxon<0.05).any())
checks['no_sensitivity_comparison_significant_after_holm']=not bool((sens_stats.holm_p_wilcoxon_by_metric<0.05).any())
checks={k: bool(v) for k,v in checks.items()}
report={'checks':checks,'passed':int(sum(checks.values())),'total':len(checks),'status':'PASS' if all(checks.values()) else 'FAIL'}
(ROOT/'issue15_integrity_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if not all(checks.values()): raise SystemExit(1)
