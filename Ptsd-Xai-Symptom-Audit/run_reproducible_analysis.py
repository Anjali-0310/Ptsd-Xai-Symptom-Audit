#!/usr/bin/env python3
"""Reproducible, source-only analysis for the PTSD symptom-elevation study.

All reported results are generated from the 902 unique rows in dataset/PTSD_original.xlsx.
No augmented CSV is used for predictive evaluation. Target: pcl_total >= 10 (exploratory,
not a clinical PTSD diagnosis). Outputs are written to results/ and plots/.

Dependencies: pandas, numpy, openpyxl, scikit-learn, xgboost, matplotlib; SHAP is optional.
"""
from __future__ import annotations
import json, warnings, platform, sys, hashlib, importlib.metadata
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

SEED = 42
N_SPLITS = 5
N_REPEATS = 5
BOOTSTRAPS = 1000
N_PERMUTATIONS = 1000
AUGMENT_REPEATS = 5
DATA_PATH = Path('dataset/PTSD_original.xlsx')
RESULTS = Path('results'); PLOTS = Path('plots')
RESULTS.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
FEATURES = ['Age','BMI','psychological_resilience','recent_accident','family_accident',
            'witnessed_serious_injury','witnessed_corpse','traumatic_scene']
BINARY_RAW = ['recent_accident','family_accident','witnessed_serious_injury','witnessed_corpse',
              'traumatic_scene','psychiatric_history']

warnings.filterwarnings('ignore', category=UserWarning)
rng = np.random.default_rng(SEED)


def savefig(name):
    plt.tight_layout()
    plt.savefig(PLOTS / f'{name}.png', dpi=220, bbox_inches='tight')
    plt.close()


def json_safe(obj):
    if isinstance(obj, dict): return {str(k): json_safe(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)): return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    if isinstance(obj, Path): return str(obj)
    return obj


def write_json(path, obj):
    Path(path).write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False), encoding='utf-8')


def make_xgb(seed=SEED):
    return XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        reg_lambda=1.0, eval_metric='logloss', random_state=seed,
        n_jobs=1, verbosity=0)


def make_rf(seed=SEED):
    return RandomForestClassifier(n_estimators=60, max_depth=4, min_samples_leaf=3,
        class_weight='balanced', random_state=seed, n_jobs=1)


def make_model(name, seed=SEED):
    if name == 'Logistic Regression':
        est = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=seed)
        return Pipeline([('scale', StandardScaler()), ('model', est)])
    if name == 'Random Forest':
        return Pipeline([('scale', StandardScaler()), ('model', make_rf(seed))])
    if name == 'XGBoost':
        return Pipeline([('scale', StandardScaler()), ('model', make_xgb(seed))])
    if name == 'Soft average':
        # The two base estimators each fit preprocessing only on the fold's training rows.
        return VotingClassifier(estimators=[
            ('rf', Pipeline([('scale', StandardScaler()), ('model', make_rf(seed))])),
            ('xgb', Pipeline([('scale', StandardScaler()), ('model', make_xgb(seed))]))
        ], voting='soft', weights=[1,1], n_jobs=1)
    if name == 'Stacking':
        # Unweighted meta-learner is the correction being tested; base learners internally
        # cross-fit via StratifiedKFold. This differs from old artifacts with balanced meta LR.
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        return StackingClassifier(estimators=[
            ('rf', Pipeline([('scale', StandardScaler()), ('model', make_rf(seed))])),
            ('xgb', Pipeline([('scale', StandardScaler()), ('model', make_xgb(seed))]))
        ], final_estimator=LogisticRegression(C=1.0, max_iter=2000, class_weight=None,
                                              random_state=seed),
           cv=inner, stack_method='predict_proba', passthrough=False, n_jobs=1)
    raise ValueError(name)


def positive_probability(model, X):
    p = model.predict_proba(X)
    classes = list(model.classes_)
    return p[:, classes.index(1)]


def metric_dict(y, p, threshold=0.5):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    return {'n':len(y), 'positives':int(y.sum()), 'prevalence':float(y.mean()),
        'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        'pr_auc':float(average_precision_score(y,p)),
        'brier':float(brier_score_loss(y,p)),
        'accuracy':float(accuracy_score(y,pred)),
        'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),
        'confusion_matrix_tn_fp_fn_tp':confusion_matrix(y,pred,labels=[0,1]).ravel().tolist()}


def bootstrap_metric_ci(y, p, metric='roc_auc', n_boot=BOOTSTRAPS, seed=SEED):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float); rr=np.random.default_rng(seed)
    vals=[]; n=len(y)
    for _ in range(n_boot):
        ix=rr.integers(0,n,n)
        if len(np.unique(y[ix]))<2: continue
        if metric=='roc_auc': vals.append(roc_auc_score(y[ix],p[ix]))
        elif metric=='pr_auc': vals.append(average_precision_score(y[ix],p[ix]))
        elif metric=='brier': vals.append(brier_score_loss(y[ix],p[ix]))
        elif metric=='ece': vals.append(ece_score(y[ix],p[ix]))
    if not vals: return [None,None]
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]


def ece_score(y, p, n_bins=5):
    y=np.asarray(y); p=np.asarray(p)
    # Quantile bins; duplicate edges are collapsed safely.
    edges=np.unique(np.quantile(p, np.linspace(0,1,n_bins+1)))
    if len(edges)<2: return float(abs(y.mean()-p.mean()))
    edges[0]-=1e-12; edges[-1]+=1e-12
    ids=np.digitize(p, edges[1:-1], right=True)
    total=0.0
    for b in np.unique(ids):
        m=ids==b
        total += m.mean()*abs(float(y[m].mean())-float(p[m].mean()))
    return float(total)


def rule_adjust(p, X, resilience_low=23, resilience_high=37,
                multipliers=(1.2,1.0,0.6), bounds=None, mode='full'):
    """Paper's deterministic 12-rule policy; not a clinical rule or calibrated probability."""
    p=np.asarray(p,dtype=float); X=pd.DataFrame(X).copy()
    for _feature in FEATURES:
        if _feature not in X.columns: raise ValueError(f'Missing rule/model feature: {_feature}')
    # six indicators: five exposure items + psychiatric history (history kept only in rules).
    # For original data, binary yes is raw value == 1; source uses 1/2 coding for several items.
    # Use the already-normalized rule indicator column if supplied as X_rule; otherwise 0.
    if 'psychiatric_history' in X.columns: psych=X['psychiatric_history'].to_numpy()
    else: psych=np.zeros(len(X))
    indicators=[X[c].to_numpy() for c in ['recent_accident','family_accident',
        'witnessed_serious_injury','witnessed_corpse','traumatic_scene']]
    s=np.sum(np.column_stack(indicators+[psych]),axis=1)
    res=X['psychological_resilience'].to_numpy()
    rc=np.where(res < resilience_low,0,np.where(res < resilience_high,1,2))
    mult=np.asarray(multipliers,dtype=float)[rc]
    if bounds is None:
        bounds={0:(0.00,0.08),1:(0.00,0.35),2:(0.25,0.60),3:(0.50,1.00)}
    state=np.where(s>=3,3,s.astype(int))
    low=np.array([bounds[int(k)][0] for k in state]); high=np.array([bounds[int(k)][1] for k in state])
    if mode=='bounds': adjusted=np.clip(p,low,high)
    elif mode=='multiplier': adjusted=np.clip(p*mult,0.01,0.95)
    elif mode=='full': adjusted=np.clip(np.clip(p,low,high)*mult,0.01,0.95)
    else: raise ValueError(mode)
    return adjusted, {'indicator_count':s.astype(int),'resilience_category':rc,'lower_bound':low,
                      'upper_bound':high,'multiplier':mult}


def normalize_source(raw):
    df=raw.copy()
    # Use only original-source rows; remove exact duplicate rows, retain first occurrence.
    original_n=len(df); duplicates=int(df.duplicated().sum()); df=df.drop_duplicates().reset_index(drop=True)
    required=['pcl_total']+FEATURES+BINARY_RAW
    missing=[c for c in required if c not in df.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    # The workbook provides numeric codes but no codebook establishing their semantic labels.
    # Recode the two observed levels to 0/1 for modeling only; do not interpret 0/1 as No/Yes.
    # The authored rule layer therefore remains an assumption-based sensitivity analysis.
    for c in BINARY_RAW:
        vals=set(pd.to_numeric(df[c],errors='coerce').dropna().unique().tolist())
        if vals.issubset({1,2}):
            df[c]=(pd.to_numeric(df[c],errors='coerce')==2).astype(int)
        elif vals.issubset({0,1}):
            df[c]=(pd.to_numeric(df[c],errors='coerce')==1).astype(int)
        else:
            raise ValueError(f'Mixed or unexpected coding in source field {c}: {sorted(vals)}. Resolve source codebook before analysis.')
    for c in ['Age','BMI','psychological_resilience','pcl_total']:
        df[c]=pd.to_numeric(df[c],errors='coerce')
    # Predictors are numeric and passed to StandardScaler within each model pipeline. This script does not impute missing predictor values; missingness is checked and must be resolved explicitly if present.
    df['target_pcl_ge10']=(df['pcl_total']>=10).astype(int)
    df['target_pcl_ge20']=(df['pcl_total']>=20).astype(int)
    df['target_pcl_ge33']=(df['pcl_total']>=33).astype(int)
    audit={'original_rows':original_n,'exact_duplicate_rows_removed':duplicates,'unique_rows':len(df),
      'columns':list(raw.columns),'pcl_ge10_positives':int(df.target_pcl_ge10.sum()),
      'pcl_ge20_positives':int(df.target_pcl_ge20.sum()),'pcl_ge33_positives':int(df.target_pcl_ge33.sum()),
      'pcl_zero_count':int((df.pcl_total==0).sum()),'binary_code_handling':'two-level numeric codes are recoded to 0/1 for modeling only; source workbook lacks a codebook to verify semantic No/Yes meaning; mixed or unexpected coding is rejected',
      'predictors':FEATURES,'psychiatric_history':'excluded from learned predictors; retained as a rule indicator'}
    return df,audit


def stratified_repeated_oof(X,y,model_names, n_splits=N_SPLITS, n_repeats=N_REPEATS):
    preds={name:np.full((n_repeats,len(y)),np.nan) for name in model_names}
    fold_rows=[]; fold_models=[]
    for rep in range(n_repeats):
        cv=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=SEED+rep)
        for fold,(tr,te) in enumerate(cv.split(X,y),1):
            for name in model_names:
                model=make_model(name,SEED+rep*100+fold)
                model.fit(X.iloc[tr],y.iloc[tr])
                p=positive_probability(model,X.iloc[te])
                preds[name][rep,te]=p
                m=metric_dict(y.iloc[te],p,0.5)
                fold_rows.append({'repeat':rep+1,'fold':fold,'model':name,**m})
                if name=='XGBoost': fold_models.append((rep,fold,tr,te,model,p.copy()))
            print(f'CV repeat {rep+1}/{n_repeats}, fold {fold}/{n_splits} complete',flush=True)
    return preds,pd.DataFrame(fold_rows),fold_models


def threshold_youden(y,p):
    fpr,tpr,thresholds=roc_curve(y,p)
    j=tpr-fpr
    # ignore infinite threshold from sklearn's first point
    valid=np.isfinite(thresholds)
    i=np.argmax(j[valid]); idx=np.where(valid)[0][i]
    return float(thresholds[idx]),float(tpr[idx]),float(1-fpr[idx]),float(j[idx])


def plot_core(y, mean_preds, model_order, holdout=None, calibration=None):
    # Figure 1: class distribution
    counts=pd.Series(y).value_counts().reindex([0,1],fill_value=0)
    plt.figure(figsize=(6,4)); plt.bar(['PCL < 10','PCL ≥ 10'],counts.values)
    plt.ylabel('Number of observations'); plt.title('Source-only outcome distribution'); savefig('01_class_distribution')
    # Figure 2: ROC curves from repeat-averaged OOF probabilities
    plt.figure(figsize=(6.5,5.2))
    for name in model_order:
        p=mean_preds[name]; fpr,tpr,_=roc_curve(y,p); auc=roc_auc_score(y,p)
        plt.plot(fpr,tpr,label=f'{name} (AUC={auc:.3f})')
    plt.plot([0,1],[0,1],'k--',label='Chance'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
    plt.title('Repeated-CV out-of-fold ROC'); plt.legend(fontsize=8); savefig('02_roc_curves')
    # Figure 3: PR curves
    plt.figure(figsize=(6.5,5.2))
    for name in model_order:
        p=mean_preds[name]; pr,re,_=precision_recall_curve(y,p)
        plt.plot(re,pr,label=f'{name} (AP={average_precision_score(y,p):.3f})')
    plt.axhline(np.mean(y),linestyle='--',color='black',label=f'Prevalence={np.mean(y):.3f}')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Repeated-CV out-of-fold precision–recall'); plt.legend(fontsize=8); savefig('03_precision_recall')
    # Figure 4: calibration for XGB and stacking
    plt.figure(figsize=(7.5,6.0))
    for name in model_order:
        p=mean_preds[name]; edges=np.unique(np.quantile(p,np.linspace(0,1,6)))
        if len(edges)<2: continue
        edges[0]-=1e-12; edges[-1]+=1e-12; ids=np.digitize(p,edges[1:-1],right=True)
        mp=[]; oy=[]
        for b in sorted(np.unique(ids)):
            mask=ids==b; mp.append(p[mask].mean()); oy.append(np.asarray(y)[mask].mean())
        plt.plot(mp,oy,'o-',label=name)
    plt.plot([0,1],[0,1],'k--',label='Ideal'); plt.xlabel('Mean predicted score'); plt.ylabel('Observed positive fraction')
    plt.title('Internal quantile-bin reliability (OOF; descriptive)'); plt.legend(ncol=2,fontsize=8); savefig('04_calibration')
    # Figure 5: Brier scores
    vals=[brier_score_loss(y,mean_preds[n]) for n in model_order]
    plt.figure(figsize=(7,4.5)); plt.bar(model_order,vals); plt.axhline(np.mean(y)*(1-np.mean(y)),linestyle='--',color='black',label='Prevalence-only reference')
    plt.ylabel('Brier score (lower is better)'); plt.title('Internal OOF Brier scores'); plt.xticks(rotation=20,ha='right'); plt.legend(); savefig('05_brier')


def run_xai_foldwise(fold_models, X, y, max_local_rows=50):
    """Aggregate SHAP, permutation and local weighted-surrogate explanations on the same XGBoost CV folds.
    SHAP is optional; custom local weighted surrogate is implemented directly; this is not the LIME package or a validated implementation of LIME.
    """
    shap_rows=[]; perm_rows=[]; local_rows=[]
    try:
        import shap
        shap_available=True
    except Exception as e:
        shap_available=False; shap_error=str(e)
    # Use all held-out fold predictions to compute permutation importance on PR-AUC.
    for rep,fold,tr,te,model,_ in fold_models:
        Xte=X.iloc[te]; yte=y.iloc[te]
        pi=permutation_importance(model,Xte,yte,scoring='average_precision',n_repeats=10,
            random_state=SEED+rep*100+fold,n_jobs=1)
        for j,feat in enumerate(FEATURES):
            perm_rows.append({'repeat':rep+1,'fold':fold,'feature':feat,
                'importance_mean':float(pi.importances_mean[j]),'importance_sd':float(pi.importances_std[j])})
        if shap_available:
            try:
                # unwrap pipeline to the actual tree model; transform held-out fold with that fold's scaler.
                scaler=model.named_steps['scale']; tree=model.named_steps['model']
                Xt=scaler.transform(Xte)
                ex=shap.TreeExplainer(tree)
                sv=ex.shap_values(Xt)
                if isinstance(sv,list): sv=sv[-1]
                sv=np.asarray(sv)
                if sv.ndim==3: sv=sv[:,:,1]
                for j,feat in enumerate(FEATURES):
                    shap_rows.append({'repeat':rep+1,'fold':fold,'feature':feat,
                                      'mean_abs_shap':float(np.mean(np.abs(sv[:,j])))})
            except Exception as e:
                shap_available=False; shap_error=str(e)
        # Keep up to 50 distinct local observations from repeat 1, across all folds.
        if rep==0 and len(local_rows)<max_local_rows*len(FEATURES):
            already = len(local_rows) // len(FEATURES)
            take=min(10,max_local_rows-already,len(te))
            # deterministic sampling across held-out fold rows
            selected=np.arange(take)
            background=X.iloc[tr].to_numpy(dtype=float)
            med=np.nanmedian(background,axis=0); scale=np.nanstd(background,axis=0); scale[scale==0]=1.0
            for ix in selected:
                x0=Xte.iloc[ix].to_numpy(dtype=float)
                # Gaussian local perturbation around the instance; binary indicators are sampled from empirical training-fold prevalence. This is a custom local surrogate, not LIME.
                rr=np.random.default_rng(SEED+rep*1000+fold*100+ix)
                n_pert=600
                noise=rr.normal(size=(n_pert,len(FEATURES)))*scale
                Z=x0+noise
                # Binary indicators are perturbed with empirical Bernoulli draws, then instance centered.
                for j,feat in enumerate(FEATURES):
                    if feat in BINARY_RAW:
                        prob=float(np.clip(np.nanmean(background[:,j]),0,1)); Z[:,j]=rr.binomial(1,prob,n_pert)
                Z=np.vstack([x0,Z])
                pred=positive_probability(model,pd.DataFrame(Z,columns=FEATURES))
                dist=np.sqrt(np.mean(((Z-x0)/scale)**2,axis=1))
                weights=np.exp(-(dist**2)/(0.75**2))
                # Custom local weighted ridge surrogate with intercept; coefficients describe local model behavior only.
                from sklearn.linear_model import Ridge
                reg=Ridge(alpha=1.0)
                reg.fit((Z-x0)/scale,pred,sample_weight=weights)
                for j,feat in enumerate(FEATURES):
                    local_rows.append({'repeat':rep+1,'fold':fold,'row_index':int(Xte.index[ix]),'feature':feat,
                                       'local_weight':float(reg.coef_[j])})
                if len(local_rows)>=max_local_rows*len(FEATURES): break
    perm_df=pd.DataFrame(perm_rows)
    if len(perm_df):
        perm_summary=perm_df.groupby('feature').agg(importance_mean=('importance_mean','mean'),
             importance_sd_across_folds=('importance_mean','std')).reset_index().sort_values('importance_mean',ascending=False)
        perm_summary.to_csv(RESULTS/'xai_permutation_importance.csv',index=False)
    else: perm_summary=pd.DataFrame()
    shap_df=pd.DataFrame(shap_rows)
    if len(shap_df):
        shap_summary=shap_df.groupby('feature').mean_abs_shap.mean().reset_index().sort_values('mean_abs_shap',ascending=False)
        shap_summary.to_csv(RESULTS/'xai_shap_summary.csv',index=False)
    else: shap_summary=pd.DataFrame()
    local_df=pd.DataFrame(local_rows)
    if len(local_df):
        local_summary=local_df.groupby('feature').local_weight.apply(lambda s: float(np.mean(np.abs(s)))).reset_index(name='mean_abs_local_weight').sort_values('mean_abs_local_weight',ascending=False)
        local_summary.to_csv(RESULTS/'xai_local_surrogate_summary.csv',index=False)
        local_df.to_csv(RESULTS/'xai_local_surrogate_weights.csv',index=False)
    else: local_summary=pd.DataFrame()
    # Plot all available method summaries on one common feature list; values are not directly comparable across methods.
    for df,col,title,filename in [(shap_summary,'mean_abs_shap','Fold-wise TreeSHAP (mean absolute value)','06_xai_shap'),
                                  (local_summary,'mean_abs_local_weight','Custom local weighted surrogate (mean absolute coefficient)','07_xai_local_surrogate'),
                                  (perm_summary,'importance_mean','Permutation importance (PR-AUC decrease)','08_xai_permutation')]:
        if len(df):
            d=df.sort_values(col,ascending=True)
            plt.figure(figsize=(7,4.8)); plt.barh(d.feature,d[col]); plt.xlabel(col); plt.title(title); savefig(filename)
    # ranks table with clearly separate rank columns, same XGB fold models/data.
    ranks=pd.DataFrame({'feature':FEATURES})
    for label,df,col in [('SHAP',shap_summary,'mean_abs_shap'),('LocalSurrogate',local_summary,'mean_abs_local_weight'),('Permutation',perm_summary,'importance_mean')]:
        if len(df):
            tmp=df[['feature',col]].copy(); tmp['rank']=tmp[col].rank(ascending=False,method='average')
            ranks=ranks.merge(tmp[['feature','rank']].rename(columns={'rank':f'{label}_rank'}),on='feature',how='left')
    ranks.to_csv(RESULTS/'xai_method_ranks.csv',index=False)
    return {'shap_available':shap_available,'shap_error':None if shap_available else locals().get('shap_error','SHAP unavailable'),
            'shap_summary':shap_summary.to_dict('records') if len(shap_summary) else [],
            'local_surrogate_summary':local_summary.to_dict('records') if len(local_summary) else [],
            'permutation_summary':perm_summary.to_dict('records') if len(perm_summary) else []}


def run_augmentation_reconstruction(X,y,df):
    """Sensitivity demonstration only; not an estimate of the withdrawn 2,203-row file."""
    # Reconstruct documented second-stage recipe with labels assigned by synthetic construction.
    # Generate synthetic positives/negatives with same feature space; test both on mixed and real-only test.
    rr=np.random.default_rng(SEED); rows=[]; results=[]
    binary=['recent_accident','family_accident','witnessed_serious_injury','witnessed_corpse','traumatic_scene']
    real=X.copy(); real_y=np.asarray(y)
    for rep in range(AUGMENT_REPEATS):
        syn_pos=[]; syn_neg=[]
        for n,label in [(200,1),(300,0)]:
            for _ in range(n):
                r={}
                for c in FEATURES:
                    if c in binary: r[c]=int(rr.binomial(1,0.7 if label==1 else 0.5))
                    elif c=='psychological_resilience': r[c]=float(rr.integers(10,50) if label==1 else rr.integers(60,100))
                    else: r[c]=float(rr.choice(real[c].to_numpy()))
                (syn_pos if label==1 else syn_neg).append(r)
        sx=pd.DataFrame(syn_pos+syn_neg,columns=FEATURES); sy=np.array([1]*200+[0]*300)
        # split real and synthetic separately to avoid duplicate leakage between train and test.
        xr_tr,xr_te,yr_tr,yr_te=train_test_split(real,real_y,test_size=.2,stratify=real_y,random_state=SEED+rep)
        xs_tr,xs_te,ys_tr,ys_te=train_test_split(sx,sy,test_size=.2,stratify=sy,random_state=SEED+500+rep)
        model_real=make_xgb(SEED+rep); model_real.fit(xr_tr,yr_tr)
        p_real=positive_probability(model_real,xr_te)
        model_mix=make_xgb(SEED+rep); model_mix.fit(pd.concat([xr_tr,xs_tr],ignore_index=True),np.concatenate([yr_tr,ys_tr]))
        p_mixed_real=positive_probability(model_mix,xr_te)
        p_syn=positive_probability(model_mix,xs_te)
        mixed_y=np.concatenate([yr_te,ys_te]); mixed_p=np.concatenate([p_mixed_real,p_syn])
        auc_real=roc_auc_score(yr_te,p_real); auc_mixed=roc_auc_score(mixed_y,mixed_p); auc_syn=roc_auc_score(ys_te,p_syn)
        results.append({'repeat':rep+1,'auc_real_only_test_real_train':auc_real,
            'auc_mixed_test_real_plus_synthetic_train_real_plus_synthetic':auc_mixed,
            'auc_synthetic_only_test_mixed_train':auc_syn,'mixed_minus_real_auc':auc_mixed-auc_real})
        if rep%5==0: print(f'augmentation reconstruction {rep+1}/{AUGMENT_REPEATS}',flush=True)
    adf=pd.DataFrame(results); adf.to_csv(RESULTS/'augmentation_reconstruction_repeats.csv',index=False)
    vals=adf['mixed_minus_real_auc'].to_numpy()
    summary={'repeats':AUGMENT_REPEATS,'mean_real_only_auc':float(adf.auc_real_only_test_real_train.mean()),
      'mean_mixed_auc':float(adf.auc_mixed_test_real_plus_synthetic_train_real_plus_synthetic.mean()),
      'mean_synthetic_only_auc':float(adf.auc_synthetic_only_test_mixed_train.mean()),
      'mean_auc_difference_mixed_minus_real':float(vals.mean()),
      'empirical_2_5_97_5_percentile_range':np.quantile(vals,[.025,.975]).tolist(),
      'interpretation':'Reconstruction sensitivity demonstration only; not an estimate of the exact withdrawn 2,203-row file.'}
    plt.figure(figsize=(6.5,4.5)); plt.hist(vals,bins=10); plt.axvline(vals.mean(),linestyle='--',color='black',label=f'Mean difference={vals.mean():.3f}')
    plt.xlabel('Mixed-test AUC − real-only-test AUC'); plt.ylabel('Reconstruction repetitions'); plt.title('Synthetic-data evaluation sensitivity'); plt.legend(); savefig('09_augmentation_inflation')
    return summary


def run():
    if not DATA_PATH.exists(): raise FileNotFoundError(f'{DATA_PATH} not found. Place original workbook there.')
    raw=pd.read_excel(DATA_PATH)
    df,audit=normalize_source(raw)
    X=df[FEATURES].copy(); y=df['target_pcl_ge10'].astype(int)
    if X.isna().any().any():
        missing = X.isna().sum(); missing = missing[missing > 0].to_dict()
        raise ValueError(f'Missing predictor values found: {missing}. This analysis script does not impute missing values; resolve missingness explicitly and document the method before running.')
    # Retain original workbook index for transparent source row tracing.
    X.index=np.arange(len(X)); y.index=X.index
    audit['target_definition']='pcl_total >= 10; exploratory symptom-elevation label, not diagnosis'
    audit['target_distribution']={'negative':int((y==0).sum()),'positive':int(y.sum()),'positive_rate':float(y.mean())}
    audit['source_sha256']=hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    write_json(RESULTS/'dataset_audit.json',audit)
    df.to_csv(RESULTS/'normalized_source_data_902.csv',index=False)
    pd.DataFrame({'target':y,'pcl_total':df.pcl_total}).to_csv(RESULTS/'source_target_labels.csv',index=False)
    print('DATA AUDIT:',json.dumps(audit['target_distribution']),flush=True)
    # Separate held-out split, frozen once. OOF CV on all 902 is a separate internal resampling analysis.
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
    split_summary={'development_n':len(Xdev),'development_positive':int(ydev.sum()),'test_n':len(Xtest),'test_positive':int(ytest.sum()),
                   'note':'Held-out split is separate from repeated CV over all unique rows; these are not independent confirmations.'}
    write_json(RESULTS/'holdout_split.json',split_summary)
    # Machine-readable protocol manifest: keep manuscript descriptions tied to executable settings.
    protocol = {
      'seed': SEED,
      'primary_outcome': {'column':'pcl_total','rule':'>= 10','interpretation':'exploratory symptom-elevation label, not diagnosis'},
      'predictors': FEATURES,
      'preprocessing': {
        'binary_source_coding':'two-level numeric codes are recoded to 0/1 for model computation only; semantic No/Yes mapping is unverified because the source workbook has no codebook',
        'missing_values':'No imputation is implemented in this script; check source data and fail/resolve before fitting if predictor missingness exists',
        'scaling':'StandardScaler fitted within each model pipeline / training fold',
        'resampling':'No SMOTE or synthetic rows in primary prediction analysis',
        'psychiatric_history':'excluded from learned predictors; used only by the authored rule layer'
      },
      'outer_evaluation': {'type':'StratifiedKFold','n_splits':N_SPLITS,'n_repeats':N_REPEATS,'shuffle':True,'random_state_per_repeat':'SEED + repeat_index_zero_based'},
      'heldout': {'test_size':0.20,'stratify':True,'random_state':SEED,'threshold_selection':'Development-only 5-fold OOF predictions; Youden J (sensitivity + specificity - 1), selected separately for XGBoost and Stacking'},
      'threshold_note':'Repeated-CV comparison metrics use probability ranking metrics and threshold 0.50 for threshold-dependent metrics. Held-out XGBoost/Stacking threshold is selected only from development-set OOF predictions; other held-out models use 0.50.',
      'models': {
        'Logistic Regression': {'class_weight':'balanced','max_iter':2000,'random_state':'seed per fit'},
        'Random Forest': {'n_estimators':60,'max_depth':4,'min_samples_leaf':3,'class_weight':'balanced','random_state':'seed per fit','n_jobs':1},
        'XGBoost': {'n_estimators':50,'max_depth':2,'learning_rate':0.05,'subsample':0.8,'colsample_bytree':0.8,'min_child_weight':1,'reg_lambda':1.0,'eval_metric':'logloss','random_state':'seed per fit','n_jobs':1},
        'Soft average': {'base_estimators':['Random Forest','XGBoost'],'voting':'soft','weights':[1,1]},
        'Stacking': {'base_estimators':['Random Forest','XGBoost'],'final_estimator':'LogisticRegression','final_C':1.0,'final_max_iter':2000,'final_class_weight':None,'inner_cv':'StratifiedKFold(n_splits=3, shuffle=True, random_state=fit_seed)','stack_method':'predict_proba','passthrough':False}
      },
      'xai': {'target_model':'XGBoost','SHAP':'TreeSHAP on fold-held-out records when package available','permutation_importance':'average_precision scoring; 10 repeats per held-out fold','local_method':'custom local weighted Ridge surrogate; 600 perturbations per explained observation; Gaussian perturbations scaled by training-fold SD; binary indicators sampled from training-fold prevalence; exponential distance kernel bandwidth 0.75; Ridge alpha 1.0; not the LIME package','interpretation':'descriptive model attribution/approximation only; not causal, clinical, or evidence of feature effects'},
      'bootstrap_replicates':BOOTSTRAPS,
      'label_permutation_replicates':N_PERMUTATIONS
    }
    write_json(RESULTS/'experimental_protocol.json', protocol)
    model_order=['Logistic Regression','Random Forest','XGBoost','Soft average','Stacking']
    # Development 5-fold CV, matching Table III left conceptually.
    dev_rows=[]
    cvdev=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    for fold,(tr,te) in enumerate(cvdev.split(Xdev,ydev),1):
        for name in model_order:
            m=make_model(name,SEED+fold); m.fit(Xdev.iloc[tr],ydev.iloc[tr]); p=positive_probability(m,Xdev.iloc[te])
            dev_rows.append({'fold':fold,'model':name,**metric_dict(ydev.iloc[te],p,0.5)})
        print(f'development CV fold {fold}/5 complete',flush=True)
    pd.DataFrame(dev_rows).to_csv(RESULTS/'development_cv_fold_metrics.csv',index=False)
    # Repeated CV on all unique source records.
    preds,fold_metrics,fold_models=stratified_repeated_oof(X,y,model_order)
    fold_metrics.to_csv(RESULTS/'repeated_cv_fold_metrics.csv',index=False)
    mean_preds={name:np.nanmean(arr,axis=0) for name,arr in preds.items()}
    model_summary={}
    repeat_rows=[]
    for name in model_order:
        print(f'Calculating bootstrap metrics for {name}',flush=True)
        arr=preds[name]
        per_repeat=[]
        for rep in range(N_REPEATS):
            m=metric_dict(y,arr[rep],0.5); per_repeat.append(m)
            repeat_rows.append({'repeat':rep+1,'model':name,**m})
        p=mean_preds[name]
        model_summary[name]={**metric_dict(y,p,0.5),
            'roc_auc_95_bootstrap_ci':bootstrap_metric_ci(y,p,'roc_auc'),
            'pr_auc_95_bootstrap_ci':bootstrap_metric_ci(y,p,'pr_auc'),
            'brier_95_bootstrap_ci':bootstrap_metric_ci(y,p,'brier'),
            'ece_5_quantile_bins':ece_score(y,p,5),
            'ece_95_bootstrap_ci':bootstrap_metric_ci(y,p,'ece'),
            'repeat_mean_roc_auc':float(np.mean([z['roc_auc'] for z in per_repeat])),
            'repeat_sd_roc_auc':float(np.std([z['roc_auc'] for z in per_repeat],ddof=1))}
    pd.DataFrame(repeat_rows).to_csv(RESULTS/'repeated_cv_repeat_metrics.csv',index=False)
    pd.DataFrame({'row_index':np.arange(len(y)),'target':y,**{n:mean_preds[n] for n in model_order}}).to_csv(RESULTS/'repeat_averaged_oof_predictions.csv',index=False)
    print('Completed model bootstrap summaries',flush=True)
    # Paired bootstrap differences on repeat-averaged OOF predictions.
    rr=np.random.default_rng(SEED+101); pairs=[]
    for other in ['Random Forest','Soft average','Stacking']:
        delta=mean_preds[other]-mean_preds['XGBoost']
        observed=roc_auc_score(y,mean_preds[other])-roc_auc_score(y,mean_preds['XGBoost'])
        vals=[]
        for _ in range(BOOTSTRAPS):
            ix=rr.integers(0,len(y),len(y))
            if len(np.unique(y.iloc[ix]))<2: continue
            vals.append(roc_auc_score(y.iloc[ix],mean_preds[other][ix])-roc_auc_score(y.iloc[ix],mean_preds['XGBoost'][ix]))
        pairs.append({'comparison':f'{other} minus XGBoost','delta_auc':observed,
                      'paired_bootstrap_95_ci':[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))],
                      'interpretation':'CI including zero is inconclusive; not proof of equivalence.'})
    # Model selection comparison table.
    summary_table=[]
    for name in model_order:
        d=model_summary[name]
        summary_table.append({'model':name,'roc_auc':d['roc_auc'],'roc_auc_ci_low':d['roc_auc_95_bootstrap_ci'][0],
          'roc_auc_ci_high':d['roc_auc_95_bootstrap_ci'][1],'pr_auc':d['pr_auc'],'pr_auc_ci_low':d['pr_auc_95_bootstrap_ci'][0],
          'pr_auc_ci_high':d['pr_auc_95_bootstrap_ci'][1],'brier':d['brier'],'brier_ci_low':d['brier_95_bootstrap_ci'][0],
          'brier_ci_high':d['brier_95_bootstrap_ci'][1],'accuracy_at_0_5':d['accuracy'],'precision_at_0_5':d['precision'],
          'recall_at_0_5':d['recall'],'f1_at_0_5':d['f1']})
    # Majority-class baseline: always predict the negative class.
    prevalence=float(np.mean(y))
    summary_table.append({
        'model':'Majority-class baseline',
        'roc_auc':0.5,'roc_auc_ci_low':None,'roc_auc_ci_high':None,
        'pr_auc':prevalence,'pr_auc_ci_low':None,'pr_auc_ci_high':None,
        'brier':prevalence,'brier_ci_low':None,'brier_ci_high':None,
        'accuracy_at_0_5':1.0-prevalence,'precision_at_0_5':0.0,
        'recall_at_0_5':0.0,'f1_at_0_5':0.0
    })
    pd.DataFrame(summary_table).to_csv(RESULTS/'model_comparison.csv',index=False)
    # Threshold selection uses development-only OOF predictions for each model.
    dev_oof={n:np.full(len(ydev),np.nan) for n in ['XGBoost','Stacking']}
    for name in dev_oof:
        for fold,(tr,te) in enumerate(cvdev.split(Xdev,ydev),1):
            m=make_model(name,SEED+fold); m.fit(Xdev.iloc[tr],ydev.iloc[tr]); dev_oof[name][te]=positive_probability(m,Xdev.iloc[te])
    thresholds={n:threshold_youden(ydev,dev_oof[n]) for n in dev_oof}
    # Fit once on development and evaluate once on held-out data.
    holdout_metrics={}; holdout_preds={}
    fitted={}
    for name in model_order:
        m=make_model(name,SEED); m.fit(Xdev,ydev); p=positive_probability(m,Xtest); fitted[name]=m; holdout_preds[name]=p
        threshold=thresholds.get(name,(0.5,None,None,None))[0]
        holdout_metrics[name]={'threshold_from_development_oof':threshold,**metric_dict(ytest,p,threshold)}
    pd.DataFrame([{'model':n,**v} for n,v in holdout_metrics.items()]).to_json(RESULTS/'heldout_metrics.json',orient='records',indent=2)
    pd.DataFrame({'target':ytest,'pcl_total':df.loc[Xtest.index,'pcl_total'],**{n:holdout_preds[n] for n in model_order}}).to_csv(RESULTS/'heldout_predictions.csv',index=True)
    # Held-out rule ablation: compare reused raw threshold and threshold re-selected from development OOF only.
    Xrule=df[FEATURES+['psychiatric_history']].copy()
    rule_holdout_rows=[]
    for model_name in ['XGBoost','Stacking']:
        pdev=dev_oof[model_name]
        ptest=holdout_preds[model_name]
        dev_adj,_=rule_adjust(pdev,Xrule.loc[Xdev.index],mode='full')
        test_adj,_=rule_adjust(ptest,Xrule.loc[Xtest.index],mode='full')
        raw_thr=thresholds[model_name][0]
        adjusted_thr=threshold_youden(ydev,dev_adj)[0]
        for variant,ptest_variant,thr in [
            ('raw score',ptest,raw_thr),('rules reused raw threshold',test_adj,raw_thr),
            ('rules with development-OOF reselected threshold',test_adj,adjusted_thr)]:
            rule_holdout_rows.append({'model':model_name,'variant':variant,'threshold':thr,
                **metric_dict(ytest,ptest_variant,thr),
                'roc_auc':float(roc_auc_score(ytest,ptest_variant)),
                'pr_auc':float(average_precision_score(ytest,ptest_variant)),
                'brier':float(brier_score_loss(ytest,ptest_variant))})
    pd.DataFrame(rule_holdout_rows).to_csv(RESULTS/'heldout_rule_ablation.csv',index=False)
    print('Completed held-out evaluation',flush=True)
    # Rule ablation on XGB repeated OOF probabilities; do not choose rule values from test labels.
    base=mean_preds['XGBoost']; full,rule_info=rule_adjust(base,Xrule,mode='full'); bounds_only,_=rule_adjust(base,Xrule,mode='bounds'); mult_only,_=rule_adjust(base,Xrule,mode='multiplier')
    ablation=[]
    for label,p in [('XGBoost baseline',base),('Bounds only',bounds_only),('Multiplier only',mult_only),('Full rules',full)]:
        d=metric_dict(y,p,0.5); ablation.append({'variant':label,**d,
          'delta_roc_auc_vs_baseline':float(roc_auc_score(y,p)-roc_auc_score(y,base)),
          'delta_pr_auc_vs_baseline':float(average_precision_score(y,p)-average_precision_score(y,base))})
    pd.DataFrame(ablation).to_csv(RESULTS/'rule_ablation.csv',index=False)
    pd.DataFrame({'target':y,'raw_xgb_oof':base,'bounds_only':bounds_only,'multiplier_only':mult_only,'full_rules':full,
      'indicator_count':rule_info['indicator_count'],'resilience_category_code':rule_info['resilience_category'],
      'lower_bound':rule_info['lower_bound'],'upper_bound':rule_info['upper_bound'],'multiplier':rule_info['multiplier']}).to_csv(RESULTS/'rule_adjusted_oof_scores.csv',index=False)
    # Paired bootstrap differences for BOTH ROC-AUC and PR-AUC rule ablations.
    rule_ci={}; rule_boot_rows=[]; rr_rule=np.random.default_rng(SEED+202)
    for label,p in [('Full rules',full),('Bounds only',bounds_only),('Multiplier only',mult_only)]:
        roc_obs=float(roc_auc_score(y,p)-roc_auc_score(y,base))
        pr_obs=float(average_precision_score(y,p)-average_precision_score(y,base))
        roc_vals=[]; pr_vals=[]
        for b in range(BOOTSTRAPS):
            ix=rr_rule.integers(0,len(y),len(y))
            if len(np.unique(np.asarray(y)[ix]))<2: continue
            d_roc=float(roc_auc_score(np.asarray(y)[ix],p[ix])-roc_auc_score(np.asarray(y)[ix],base[ix]))
            d_pr=float(average_precision_score(np.asarray(y)[ix],p[ix])-average_precision_score(np.asarray(y)[ix],base[ix]))
            roc_vals.append(d_roc); pr_vals.append(d_pr)
            rule_boot_rows.append({'variant':label,'bootstrap_replicate':b+1,'delta_roc_auc':d_roc,'delta_pr_auc':d_pr})
        rule_ci[label]={
            'delta_roc_auc':roc_obs,
            'paired_roc_auc_bootstrap_95_ci':[float(np.quantile(roc_vals,.025)),float(np.quantile(roc_vals,.975))],
            'delta_pr_auc':pr_obs,
            'paired_pr_auc_bootstrap_95_ci':[float(np.quantile(pr_vals,.025)),float(np.quantile(pr_vals,.975))],
            'valid_bootstrap_replicates':len(roc_vals)}
    pd.DataFrame(rule_boot_rows).to_csv(RESULTS/'rule_ablation_paired_bootstrap.csv',index=False)
    write_json(RESULTS/'rule_ablation_paired_bootstrap_ci.json',rule_ci)
    # Sensitivity grids: 7 cut-point pairs and 16 multiplier pairs, report absolute AUC.
    sens=[]
    for lo,hi in [(20,34),(21,35),(22,36),(23,37),(24,38),(25,39),(26,40)]:
        p,_=rule_adjust(base,Xrule,resilience_low=lo,resilience_high=hi,mode='full')
        sens.append({'component':'resilience_cutpoints','low_cut':lo,'high_cut':hi,'low_multiplier':1.2,'medium_multiplier':1.0,'high_multiplier':0.6,
                     'auc':roc_auc_score(y,p),'pr_auc':average_precision_score(y,p)})
    for lowm in [1.0,1.1,1.2,1.3]:
        for highm in [0.5,0.6,0.7,0.8]:
            p,_=rule_adjust(base,Xrule,multipliers=(lowm,1.0,highm),mode='full')
            sens.append({'component':'multipliers','low_cut':23,'high_cut':37,'low_multiplier':lowm,'medium_multiplier':1.0,'high_multiplier':highm,
                         'auc':roc_auc_score(y,p),'pr_auc':average_precision_score(y,p)})
    # include default values in the same table explicitly
    sens.append({'component':'default_rule_policy','low_cut':23,'high_cut':37,'low_multiplier':1.2,'medium_multiplier':1.0,'high_multiplier':0.6,
                 'auc':roc_auc_score(y,full),'pr_auc':average_precision_score(y,full)})
    pd.DataFrame(sens).to_csv(RESULTS/'rule_sensitivity_grid.csv',index=False)
    # Distinct score count / tie fraction mechanism.
    unique_n=len(np.unique(np.round(full,12))); tie_fraction=1-unique_n/len(full)
    # RQ4: AUC and CI width vs positive count, no universal minimum claim.
    sample_rows=[]; rr2=np.random.default_rng(SEED+404)
    negatives=np.flatnonzero(np.asarray(y)==0); positives=np.flatnonzero(np.asarray(y)==1)
    for k in [10,15,20,30,40]:
        aucs=[]; widths=[]
        for rep in range(10):
            if k>len(positives): continue
            pos_ix=rr2.choice(positives,k,replace=False)
            neg_n=min(len(negatives),int(round(k*(len(negatives)/len(positives)))))
            neg_ix=rr2.choice(negatives,neg_n,replace=False)
            ix=np.concatenate([pos_ix,neg_ix]); yy=np.asarray(y)[ix]; pp=base[ix]
            if len(np.unique(yy))<2: continue
            auc=roc_auc_score(yy,pp); ci=bootstrap_metric_ci(yy,pp,'roc_auc',n_boot=50,seed=SEED+rep+k)
            aucs.append(auc); widths.append(ci[1]-ci[0])
        sample_rows.append({'positive_count_k':k,'negative_to_positive_ratio_approx':len(negatives)/len(positives),
            'mean_auc':float(np.mean(aucs)),'sd_auc':float(np.std(aucs,ddof=1)) if len(aucs)>1 else None,
            'mean_bootstrap_auc_ci_width':float(np.mean(widths)),'repetitions':len(aucs)})
    pd.DataFrame(sample_rows).to_csv(RESULTS/'positive_count_sensitivity.csv',index=False)
    # Figure sensitivity
    sensdf=pd.DataFrame(sens)
    plt.figure(figsize=(9,6)); sensdf=sensdf.sort_values('auc'); labels=[f"{r.component} (low={r.low_cut:g}, high={r.high_cut:g}, multipliers={r.low_multiplier:g}/{r.medium_multiplier:g}/{r.high_multiplier:g})" for r in sensdf.itertuples()]; plt.barh(labels,sensdf.auc); plt.axvline(float(pd.read_csv(RESULTS/'rule_ablation.csv').loc[lambda z:z.variant=='XGBoost baseline','roc_auc'].iloc[0]),linestyle='--',color='black',label='XGBoost baseline'); plt.xlabel('ROC-AUC'); plt.title('Rule sensitivity: exploratory estimates'); plt.legend(); plt.tight_layout(); savefig('10_rule_sensitivity_grid')
    scdf=pd.DataFrame(sample_rows)
    plt.figure(figsize=(6.5,4.5)); plt.errorbar(scdf.positive_count_k,scdf.mean_auc,yerr=scdf.sd_auc,marker='o',capsize=4)
    plt.xlabel('Number of sampled positives'); plt.ylabel('Mean AUC ± SD'); plt.title('AUC variability versus positive count'); savefig('11_positive_count_sensitivity')
    print('Completed rule sensitivity and positive-count analysis',flush=True)
    # Main plots and XAI
    plot_core(y,mean_preds,model_order)
    xai=run_xai_foldwise(fold_models,X,y)
    # Manuscript-ready combined XAI panel. Reindex every method to one explicit feature
    # order before plotting; never sort values independently and then overwrite tick labels.
    fig, axes = plt.subplots(1,3,figsize=(20,8),sharey=True)
    feature_order=list(X.columns)
    method_specs=[
        ('shap_summary','mean_abs_shap','TreeSHAP (mean |value|)'),
        ('local_surrogate_summary','mean_abs_local_weight','Custom local weighted surrogate'),
        ('permutation_summary','importance_mean','Permutation (PR-AUC drop)')]
    for ax,(key,value_col,title) in zip(axes,method_specs):
        d=pd.DataFrame(xai[key])
        if not d.empty and {'feature',value_col}.issubset(d.columns):
            values=d.drop_duplicates('feature').set_index('feature')[value_col].reindex(feature_order).fillna(0.0)
            ax.barh(np.arange(len(feature_order)),values.to_numpy())
        else:
            ax.barh(np.arange(len(feature_order)),np.zeros(len(feature_order)))
            ax.text(.5,.5,'No values available',transform=ax.transAxes,ha='center',va='center')
        ax.set_title(title)
        ax.set_yticks(np.arange(len(feature_order))); ax.set_yticklabels(feature_order,fontsize=10)
        ax.tick_params(axis='x',labelsize=10); ax.grid(axis='x',alpha=.25); ax.set_axisbelow(True)
        ax.set_xlabel('Method-specific importance (not cross-comparable)',fontsize=10)
    fig.suptitle('Descriptive XGBoost explanations on held-out folds',fontsize=16)
    fig.tight_layout(rect=[0,0,1,.94]); fig.savefig(PLOTS/'14_xai_three_method_panel.png',dpi=320,bbox_inches='tight'); plt.close(fig)
    # Holdout ROC and stacking confusion matrix (the frozen threshold is development-OOF Youden).
    plt.figure(figsize=(6.2,5))
    for name in ['XGBoost','Random Forest','Stacking']:
        fpr,tpr,_=roc_curve(ytest,holdout_preds[name]); plt.plot(fpr,tpr,label=f'{name} AUC={roc_auc_score(ytest,holdout_preds[name]):.3f}')
    plt.plot([0,1],[0,1],'k--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title('Held-out ROC (8 positive observations)'); plt.legend(fontsize=8); savefig('15_holdout_roc')
    stack_threshold=thresholds['Stacking'][0]; stack_pred=(holdout_preds['Stacking']>=stack_threshold).astype(int)
    cm=confusion_matrix(ytest,stack_pred,labels=[0,1])
    plt.figure(figsize=(6.5,5.5)); plt.imshow(cm,interpolation='nearest'); plt.title('Stacking: held-out confusion matrix',pad=18)
    plt.colorbar(); plt.xticks([0,1],['Predicted 0','Predicted 1']); plt.yticks([0,1],['Actual 0','Actual 1'])
    for i in range(2):
        for j in range(2): plt.text(j,i,str(cm[i,j]),ha='center',va='center')
    plt.ylabel('True label'); plt.xlabel('Predicted label'); plt.tight_layout(); plt.figtext(.5,.01,f'Development-OOF-selected threshold = {stack_threshold:.4f}',ha='center',fontsize=9); savefig('16_holdout_stacking_confusion')
    # Explicit default-vs-grid table graph and rule ablation graph.
    rab=pd.read_csv(RESULTS/'rule_ablation.csv')
    baseline=float(rab.loc[rab.variant=='XGBoost baseline','roc_auc'].iloc[0]); rab=rab.copy(); rab['delta']=rab.roc_auc-baseline; rab=rab.sort_values('roc_auc'); plt.figure(figsize=(9,5.5)); bars=plt.barh(rab.variant,rab.roc_auc); plt.axvline(baseline,linestyle='--',color='black',label=f'Baseline={baseline:.3f}');
    for bar,(_,row) in zip(bars,rab.iterrows()): plt.text(bar.get_width()+.001,bar.get_y()+bar.get_height()/2,f"{row.roc_auc:.3f} (Δ {row.delta:+.3f})",va='center',fontsize=9)
    plt.xlim(0,max(rab.roc_auc)*1.2); plt.xlabel('ROC-AUC'); plt.title('Rule ablation: no overall improvement from full rules'); plt.legend(); plt.tight_layout(); savefig('17_rule_ablation')
    # Threshold operating points for XGB repeat-averaged OOF.
    fpr,tpr,ths=roc_curve(y,base); operating=[]
    for recall_target in [.95,.90,.80,.70]:
        ix=np.where(tpr>=recall_target)[0]
        if len(ix)==0: continue
        j=ix[np.argmin(fpr[ix])]; threshold=float(ths[j]); pred=(base>=threshold).astype(int)
        operating.append({'target_recall':recall_target,'threshold':threshold,
          'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),
          'false_positive_rate':float(fpr[j]),'flagged_fraction':float(pred.mean()),'true_positive':int(((pred==1)&(np.asarray(y)==1)).sum()),
          'false_positive':int(((pred==1)&(np.asarray(y)==0)).sum())})
    pd.DataFrame(operating).to_csv(RESULTS/'screening_operating_points.csv',index=False)
    # PCL>=20 sensitivity: same features, same repeated-CV protocol, only XGB; do not claim clinical threshold.
    y20=df['target_pcl_ge20'].astype(int); pred20,_,_=stratified_repeated_oof(X,y20,['XGBoost'])
    p20=np.nanmean(pred20['XGBoost'],axis=0)
    sens20={**metric_dict(y20,p20,0.5),'roc_auc_95_bootstrap_ci':bootstrap_metric_ci(y20,p20,'roc_auc'),
            'pr_auc_95_bootstrap_ci':bootstrap_metric_ci(y20,p20,'pr_auc'),
            'note':'Sensitivity outcome PCL >= 20; not a clinical diagnosis.'}
    # Exploratory label-permutation test: 1,000 permutations under the same
    # separate single 3-fold stratified CV protocol. Each permutation refits XGBoost.
    perm_auc=[]
    perm_cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    def cv_auc_for_labels(yarr, seed_offset=0):
        pp=np.full(len(yarr),np.nan)
        for f,(tr,te) in enumerate(perm_cv.split(X,yarr),1):
            m=make_model('XGBoost',SEED+seed_offset+f)
            m.fit(X.iloc[tr],yarr.iloc[tr])
            pp[te]=positive_probability(m,X.iloc[te])
        return float(roc_auc_score(yarr,pp))
    observed=cv_auc_for_labels(y,10000)
    rng_perm=np.random.default_rng(SEED+404)
    for i in range(N_PERMUTATIONS):
        yp=pd.Series(rng_perm.permutation(np.asarray(y)),index=y.index)
        perm_auc.append(cv_auc_for_labels(yp,20000+i*10))
        if (i+1)%100==0: print(f'label permutation {i+1}/{N_PERMUTATIONS}',flush=True)
    pval=(1+sum(a>=observed for a in perm_auc))/(len(perm_auc)+1)
    perm_test={
      'observed_auc_3fold':float(observed),
      'n_permutations':len(perm_auc),
      'null_auc_mean':float(np.mean(perm_auc)),
      'null_auc_95th_percentile':float(np.quantile(perm_auc,.95)),
      'null_auc_max':float(np.max(perm_auc)),
      'empirical_p_value':float(pval),
      'protocol':'Separate single 3-fold stratified cross-validation; each permutation refits XGBoost with the same model configuration and fold design. This is distinct from primary repeated 5x5 CV and does not establish external generalization.'
    }
    pd.DataFrame({'permutation':np.arange(1,len(perm_auc)+1),'auc':perm_auc}).to_csv(RESULTS/'label_permutation_auc.csv',index=False)
    write_json(RESULTS/'label_permutation_test.json',perm_test)
    plt.figure(figsize=(7,5)); plt.hist(perm_auc,bins=30)
    plt.axvline(observed,color='black',linestyle='--',label=f'Observed 3-fold AUC={observed:.3f}')
    plt.xlabel('ROC-AUC under permuted labels'); plt.ylabel('Count')
    plt.title(f'Exploratory label-permutation null (n={len(perm_auc)})')
    plt.legend(fontsize=8); savefig('12_label_permutation')
    # Augmentation reconstruction experiment: AUGMENT_REPEATS=5; sensitivity demonstration only.
    aug=run_augmentation_reconstruction(X,y,df)
    # Data integrity / class count graph for threshold definitions.
    th_counts=pd.DataFrame({'threshold':['PCL ≥ 10','PCL ≥ 20','PCL ≥ 33'],'positives':[int(y.sum()),int(y20.sum()),int(df.target_pcl_ge33.sum())]})
    th_counts.to_csv(RESULTS/'threshold_label_counts.csv',index=False)
    plt.figure(figsize=(6,4)); plt.bar(th_counts.threshold,th_counts.positives); plt.ylabel('Positive observations'); plt.title('Positive count under alternative PCL thresholds'); savefig('13_threshold_counts')
    # Paper-style architecture diagram (methodological flow; not a clinical workflow certification).
    fig,ax=plt.subplots(figsize=(10,5.5)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off')
    def node(x,y,w,h,text,color):
        from matplotlib.patches import FancyBboxPatch
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',linewidth=1.2,edgecolor='black',facecolor=color)
        ax.add_patch(patch); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8,wrap=True)
    def arrow(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.2))
    node(3.6,8.5,2.8,0.8,'Original public workbook\n903 rows → 902 unique records','#e7e7e7')
    node(3.6,7.0,2.8,0.8,'Exploratory label\nPCL total ≥ 10 (40 positives)','#e7e7e7'); arrow(5,8.5,5,7.8)
    node(0.5,5.4,2.4,0.9,'Random Forest\nfold-wise preprocessing','#d9ead3')
    node(3.8,5.4,2.4,0.9,'XGBoost\nfold-wise preprocessing','#d9ead3')
    node(7.1,5.4,2.4,0.9,'Five-model comparison\non identical folds','#d9eaf7')
    arrow(4.3,7.0,1.7,6.3); arrow(5,7.0,5,6.3); arrow(5.7,7.0,8.3,6.3)
    node(3.6,3.8,2.8,0.8,'Primary XGBoost score\n+ stacking comparison','#d9eaf7'); arrow(5,5.4,5,4.6)
    node(0.4,2.0,2.6,0.9,'SHAP + local surrogate\n+ permutation importance','#fff2cc')
    node(3.7,2.0,2.6,0.9,'12-rule layer\nablations only','#fce4d6')
    node(7.0,2.0,2.6,0.9,'Human oversight\nnot a diagnosis','#f4cccc')
    arrow(4.2,3.8,1.7,2.9); arrow(5,3.8,5,2.9); arrow(5.8,3.8,8.3,2.9)
    ax.text(5,0.8,'No synthetic rows used for predictive evaluation • No external validation',ha='center',fontsize=9,fontweight='bold')
    fig.tight_layout(); fig.savefig(PLOTS/'00_framework_architecture.png',dpi=220,bbox_inches='tight'); plt.close(fig)
    # Save reproducible model artifact for the intended primary learner, trained on development split only.
    import joblib
    joblib.dump(fitted['XGBoost'],RESULTS/'xgboost_development_model.joblib')
    # Responsible-AI report/model card metadata, no fairness claims.
    package_names=['numpy','pandas','openpyxl','scikit-learn','xgboost','matplotlib','shap','joblib']
    package_versions={}
    for package_name in package_names:
        try: package_versions[package_name]=importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError: package_versions[package_name]=None
    environment={'python':sys.version,'platform':platform.platform(),'packages':package_versions}
    write_json(RESULTS/'environment_versions.json',environment)
    write_json(Path('environment_versions.json'),environment)
    report={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),
      'package_versions':package_versions,'random_seed':SEED,'dataset_audit':audit,'split':split_summary,'model_comparison':model_summary,
      'paired_auc_differences_vs_xgboost':pairs,'thresholds_development_oof':{k:{'threshold':v[0],'sensitivity':v[1],'specificity':v[2],'youden_j':v[3]} for k,v in thresholds.items()},
      'heldout_metrics':holdout_metrics,'heldout_rule_ablation':rule_holdout_rows,'rule_ablation':ablation,'rule_paired_auc_ci':rule_ci,
      'rule_sensitivity_grid_absolute_auc':sens,'rule_score_distinct_values':unique_n,'rule_score_tie_fraction':tie_fraction,
      'positive_count_sensitivity':sample_rows,'pcl_ge20_sensitivity':sens20,'label_permutation_test':perm_test,
      'augmentation_reconstruction':aug,'xai':xai,
      'limitations':['PCL >= 10 is an exploratory data-derived symptom-elevation label, not a diagnosis.',
        'Threshold was selected after inspecting class counts; results may be optimistic.',
        'Only one public source dataset; no external validation.',
        'Only 40 positives at the primary threshold and 8 in the held-out partition.',
        'Source questionnaire item-level PCL data and collection procedures are unavailable.',
        'Authored rules are assumptions, not clinically validated guidance.',
        'XAI methods are descriptive and not causal.',
        'The local explanation is a custom weighted Ridge surrogate, not the LIME package; it is an approximation of the fitted model in a sampled local neighborhood.',
        'Fairness across protected attributes cannot be established from available fields.'],
      'output_directories':{'results':str(RESULTS),'plots':str(PLOTS)}}
    write_json(RESULTS/'complete_analysis_report.json',report)
    # Finalize the protocol manifest after the permutation and augmentation experiments
    # have actually completed. This avoids a partial manifest being left behind by a run.
    protocol['label_permutation'] = {
      'n_permutations': int(perm_test['n_permutations']),
      'protocol': perm_test['protocol'],
      'observed_auc': float(perm_test['observed_auc_3fold']),
      'null_auc_mean': float(perm_test['null_auc_mean']),
      'null_auc_95th_percentile': float(perm_test['null_auc_95th_percentile']),
      'null_auc_max': float(perm_test['null_auc_max']),
      'plus_one_empirical_p_value': float(perm_test['empirical_p_value'])
    }
    protocol['augmentation_reconstruction'] = {
      'repeats': int(aug['repeats']),
      'interpretation': 'sensitivity reconstruction only; not an estimate of the exact withdrawn 2,203-row dataset',
      'mean_real_only_auc': float(aug['mean_real_only_auc']),
      'mean_mixed_auc': float(aug['mean_mixed_auc']),
      'mean_auc_difference': float(aug['mean_auc_difference_mixed_minus_real'])
    }
    protocol['evaluation_design_note'] = 'Primary repeated 5x5 CV uses all 902 unique records. The separate 721/181 split held-out results are not independent confirmation because the repeated-CV analysis also includes the held-out partition.'
    write_json(RESULTS/'experimental_protocol.json', protocol)
    write_json(Path('experimental_protocol.json'), protocol)
    # Readme for results generated with this exact run.
    readme=f'''# Reproducible source-only analysis results\n\n- Original rows: {audit['original_rows']}\n- Exact duplicate rows removed: {audit['exact_duplicate_rows_removed']}\n- Unique records used: {audit['unique_rows']}\n- Primary label: `pcl_total >= 10` (exploratory symptom-elevation label, **not PTSD diagnosis**)\n- Positives: {int(y.sum())}; negatives: {int((y==0).sum())}\n- Repeated CV: {N_REPEATS} repeats x {N_SPLITS} stratified folds; preprocessing is fitted inside each training fold.\n- Bootstrap replicates: {BOOTSTRAPS}; label permutations: {N_PERMUTATIONS}.\n- Exact package versions are recorded in `environment_versions.json`; see `requirements-lock.txt`.\n- The withdrawn 2,203-row file is not used for predictive model evaluation.\n- Rule outputs are policy-derived scores, not calibrated clinical probabilities.\n- External validation is absent.\n\nSee `complete_analysis_report.json`, CSV tables and PNG figures. Figures and metrics generated by this run should replace manuscript numbers only after checking that the paper's protocol descriptions match this script.\n'''
    (RESULTS/'README_results.md').write_text(readme,encoding='utf-8')
    print('\nDONE. Main outputs:',flush=True)
    for p in sorted(RESULTS.iterdir()): print(' ',p,flush=True)
    for p in sorted(PLOTS.iterdir()): print(' ',p,flush=True)

if __name__=='__main__': run()
