"""Issue 9 audit for the revised global/client train-test partition protocol."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import expanded_federated_experiments as fl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "issue9_partition_audit"
OUT.mkdir(exist_ok=True)

specs = [
    ("breast_cancer", ROOT / "issue9_breast_cancer_5seed" / "raw_runs.csv", 10, [0.1], list(range(5)), None),
    ("heart_statlog", ROOT / "issue9_heart_statlog_5seed" / "raw_runs.csv", 5, [0.1, 100.0], list(range(5)), ROOT / "heart_statlog_10seed" / "heart.dat"),
]
manifest=[]
checks=[]
raw_checks=[]
for dataset, raw_path, n_clients, alphas, seeds, heart_file in specs:
    raw=pd.read_csv(raw_path)
    expected= len(seeds)*4*len(alphas)
    raw_check={"dataset":dataset,"raw_rows":len(raw),"expected_rows":expected,
               "unique_seed_method_alpha":len(raw.drop_duplicates(["seed","method","alpha"])),
               "complete_seed_panel":len(raw)==expected}
    checks.append(raw_check); raw_checks.append(raw_check)
    X,y=fl.load_benchmark_dataset(dataset, str(heart_file) if heart_file else None)
    for alpha in alphas:
        for seed in seeds:
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=seed,stratify=y)
            scaler=StandardScaler().fit(Xtr)
            Xtr=scaler.transform(Xtr).astype(np.float32); Xte=scaler.transform(Xte).astype(np.float32)
            clients=fl.make_clients(Xtr,ytr,Xte,yte,n_clients,alpha,seed)
            train_ids=[i for c in clients for i in c["X_train"]] # count-only check below
            train_total=sum(c["train_size"] for c in clients)
            test_total=sum(c["test_size"] for c in clients)
            assert train_total==len(ytr), (dataset,alpha,seed,train_total,len(ytr))
            assert test_total==len(yte), (dataset,alpha,seed,test_total,len(yte))
            assert len(clients)==n_clients
            assert min(c["test_size"] for c in clients)>=min(8,len(yte)//n_clients)
            for c in clients:
                assert c["test_class_0"]>=1 and c["test_class_1"]>=1
                manifest.append({"dataset":dataset,"alpha":alpha,"seed":seed,
                    "client_id":c["client_id"],"train_size":c["train_size"],"test_size":c["test_size"],
                    "train_class_0":c["train_class_0"],"train_class_1":c["train_class_1"],
                    "test_class_0":c["test_class_0"],"test_class_1":c["test_class_1"],
                    "partition_attempts":c["partition_attempts"]})
            checks.append({"dataset":dataset,"alpha":alpha,"seed":seed,
                "n_clients":len(clients),"train_records_assigned":train_total,
                "global_train_records":len(ytr),"test_records_assigned":test_total,
                "global_test_records":len(yte),"min_client_test_size":min(c["test_size"] for c in clients),
                "all_clients_have_both_test_classes":all(c["test_class_0"]>0 and c["test_class_1"]>0 for c in clients)})

pd.DataFrame(manifest).to_csv(OUT/"client_partition_manifest.csv",index=False)

ci_rows=[]; test_rows=[]
for dataset, raw_path, n_clients, alphas, seeds, heart_file in specs:
    d=pd.read_csv(raw_path)
    for alpha in alphas:
        g=d[d.alpha==alpha]
        for method,gm in g.groupby("method"):
            for metric in ["test_macro_f1","mean_client_f1","worst_client_f1"]:
                x=gm[metric].dropna().to_numpy(float)
                if not len(x): continue
                lo,hi=stats.t.interval(.95,len(x)-1,loc=x.mean(),scale=stats.sem(x)) if len(x)>1 else (np.nan,np.nan)
                ci_rows.append({"dataset":dataset,"alpha":alpha,"method":method,"metric":metric,
                    "n":len(x),"mean":x.mean(),"sd":x.std(ddof=1) if len(x)>1 else np.nan,
                    "ci95_low":lo,"ci95_high":hi})
        for m1,m2,metric,label in [
            ("fedavg","centralized","test_macro_f1","FedAvg_vs_Centralised_global_MacroF1"),
            ("fedavg","local_only","mean_client_f1","FedAvg_vs_LocalOnly_mean_client_F1")]:
            a=g[g.method==m1].set_index("seed")[metric]
            b=g[g.method==m2].set_index("seed")[metric]
            pair=pd.concat([a,b],axis=1).dropna()
            diff=(pair.iloc[:,0]-pair.iloc[:,1]).to_numpy(float)
            t_p=float(stats.ttest_rel(pair.iloc[:,0],pair.iloc[:,1]).pvalue) if len(diff)>1 and np.std(diff)>0 else 1.0
            w_p=float(stats.wilcoxon(diff).pvalue) if len(diff)>0 and np.any(diff) else 1.0
            test_rows.append({"dataset":dataset,"alpha":alpha,"comparison":label,"metric":metric,
                "n_pairs":len(diff),"mean_paired_difference":float(diff.mean()),
                "paired_t_p":t_p,"wilcoxon_p":w_p})

# Holm correction across all reported paired comparisons, separately by test family.
tests=pd.DataFrame(test_rows)
for col in ["paired_t_p","wilcoxon_p"]:
    tests[col+"_holm"] = np.nan
    for _,idx in tests.groupby("comparison").groups.items():
        pvals=tests.loc[idx,col].to_numpy(float); order=np.argsort(pvals); m=len(pvals)
        adj=np.empty(m); running=0.0
        for rank,pos in enumerate(order):
            running=max(running,(m-rank)*pvals[pos]); adj[pos]=min(1.0,running)
        tests.loc[idx,col+"_holm"]=adj

tests.to_csv(OUT/"paired_tests_holm.csv",index=False)
pd.DataFrame(ci_rows).to_csv(OUT/"confidence_intervals.csv",index=False)
pd.DataFrame(checks).to_csv(OUT/"partition_validation_checks.csv",index=False)
report={
 "scope":"Re-analysis of the new Issue 9 baseline runs; not a rerun of the legacy broad stress grid.",
 "protocol":"Stratified global 80/20 split; class-wise Dirichlet partition of all global training records; independent disjoint allocation of all global test records to client test shards; no client dropped; fixed two-class Macro-F1.",
 "datasets":{
  "breast_cancer":{"seeds":5,"clients":10,"methods":4,"alpha":[0.1],"rounds":50},
  "heart_statlog":{"seeds":5,"clients":5,"methods":4,"alpha":[0.1,100.0],"rounds":50}},
 "raw_record_checks":raw_checks,
 "partition_checks_passed":True,
 "important_interpretation":"Five-seed comparisons are exploratory. Client test shards are disjoint subsets of the global held-out test set and each contains both classes with at least eight observations where dataset/client arithmetic permits. Paired seed is the inferential unit; clients and test rows are not independent replicates.",
 "limitations":[
  "The five-seed Heart rerun and five-seed Breast Cancer rerun supersede the earlier ten-seed baseline tables because the partition/evaluation protocol changed.",
  "The earlier five-seed dropout/connectivity/noise stress grid has not been rerun under the Issue 9 protocol and remains legacy exploratory evidence; do not combine it with the new baseline metrics.",
  "The new client-level metrics are calculated on small synthetic client test shards; they are not estimates of real healthcare-site performance.",
  "No patient-level or clinical inference is justified."
 ]
}
(OUT/"issue9_validation_report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
