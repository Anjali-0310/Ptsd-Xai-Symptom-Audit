import numpy as np, pandas as pd, json, time, os
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import run_reproducible_analysis as mod

df = pd.read_csv("results/normalized_source_data_902.csv")
X = df[mod.FEATURES].copy()
y = df["target_pcl_ge10"].astype(int)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=mod.SEED)

def cv_auc_for_labels(yarr, seed_offset=0):
    pp = np.full(len(yarr), np.nan)
    for f, (tr, te) in enumerate(cv.split(X, yarr), 1):
        m = mod.make_model("XGBoost", mod.SEED + seed_offset + f)
        m.fit(X.iloc[tr], yarr.iloc[tr])
        pp[te] = mod.positive_probability(m, X.iloc[te])
    return float(roc_auc_score(yarr, pp))

t0=time.time()
observed=cv_auc_for_labels(y,10000)
rng=np.random.default_rng(mod.SEED+404)
values=[]
for i in range(1000):
    yp=pd.Series(rng.permutation(np.asarray(y)), index=y.index)
    values.append(cv_auc_for_labels(yp,20000+i*10))
    if (i+1)%100==0:
        print(f"permutation {i+1}/1000 complete; elapsed={time.time()-t0:.1f}s", flush=True)
p=(1+sum(v>=observed for v in values))/(len(values)+1)
out={"observed_auc_3fold":observed,"n_permutations":1000,
     "null_auc_mean":float(np.mean(values)),
     "null_auc_95th_percentile":float(np.quantile(values,.95)),
     "null_auc_max":float(np.max(values)),
     "empirical_p_value_plus_one":float(p),
     "protocol":"Separate single 3-fold stratified cross-validation; each permutation refits XGBoost with the same model configuration and fold design. This is distinct from primary repeated 5x5 CV and does not establish external generalization.",
     "elapsed_seconds":time.time()-t0}
pd.DataFrame({"permutation":np.arange(1,1001),"auc":values}).to_csv("results/label_permutation_auc_3fold_1000.csv",index=False)
with open("results/label_permutation_test_3fold_1000.json","w") as f: json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
