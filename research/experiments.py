"""Retrospective four-class, chronological binary anomaly and healthy power experiments."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error, root_mean_squared_error,
                             average_precision_score, make_scorer)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from preprocess import BASIC,ELEC,EXTRA,W,CLASSES

P=Path('work')
MARCH,APRIL='2022-03-01','2022-04-01'
ENC={v:k for k,v in enumerate(CLASSES)}
SEED=42
sets={'6 raw':BASIC,'22 electrical':ELEC,'31 combined':ELEC+EXTRA}

def folds_for(d):
    markers=d.loc[d.y.ne('Normal')].groupby('day').y.agg(['first','nunique'])
    assert markers['nunique'].eq(1).all()
    # Split a positive day as a whole; alternate dates per class so the two
    # uniform-shading days are not accidentally sent to the same test fold.
    mapping={day:i%2 for _,group in markers.groupby('first') for i,day in enumerate(sorted(group.index))}
    dates=pd.to_datetime(d.day)
    block=((dates-dates.min()).dt.days//7)%2
    f=d.day.map(mapping).fillna(block).astype(int)
    assert d.assign(f=f).groupby('day').f.nunique().eq(1).all()
    for fold in (0,1):assert set(d.y[f.eq(fold)])==set(CLASSES)
    return f

def resample(dev, max_normal=6000):
    n=dev.loc[dev.y.eq('Normal')]
    p=dev.loc[dev.y.ne('Normal')]
    return pd.concat([n.sample(min(len(n),max_normal),random_state=SEED),p]).sort_index()

def models():
    imp=lambda m:make_pipeline(SimpleImputer(strategy='median'),m)
    scl=lambda m:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m)
    return {
     'Always Normal':imp(DummyClassifier(strategy='constant',constant=0)),
     'Logistic Regression':scl(LogisticRegression(C=1,class_weight='balanced',max_iter=800,random_state=SEED)),
     'Decision Tree':imp(DecisionTreeClassifier(max_depth=9,min_samples_leaf=15,class_weight='balanced',random_state=SEED)),
     'Random Forest':imp(RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=8,
                  class_weight='balanced',random_state=SEED,n_jobs=4)),
     'RBF SVM':scl(SVC(C=2,class_weight='balanced',gamma='scale',cache_size=320,random_state=SEED)),
     'KNN':scl(KNeighborsClassifier(n_neighbors=9,weights='distance',n_jobs=4)),
     'XGBoost':imp(XGBClassifier(n_estimators=110,max_depth=4,learning_rate=.10,subsample=.9,
                   colsample_bytree=.9,eval_metric='mlogloss',random_state=SEED,n_jobs=4))}

def supervised(d):
    d=d.copy(); d['fold']=folds_for(d)
    grouping=(d.groupby(['fold','y']).agg(minutes=('y','size'),days=('day','nunique')).reset_index())
    grouping.to_csv(P/'grouped_fold_support.csv',index=False)
    fold_manifest=d.groupby('day').fold.first().rename('heldout_fold').reset_index()
    fold_manifest.to_csv(P/'grouped_day_manifest.csv',index=False)
    rows=[]; detail=[]; matrices=[]; perms=[]; errors=[]
    for fold in (0,1):
        train=resample(d[d.fold.ne(fold)])
        test=d[d.fold.eq(fold)]
        assert set(train.day).isdisjoint(set(test.day))
        y=train.y.map(ENC); true=test.y.map(ENC)
        for feature_set, names in sets.items():
            for name, mdl in models().items():
                if feature_set!='22 electrical' and name!='Random Forest':continue
                if name=='XGBoost':
                    mdl.fit(train[names],y,xgbclassifier__sample_weight=compute_sample_weight('balanced',y))
                else: mdl.fit(train[names],y)
                pred=mdl.predict(test[names])
                rows.append({'fold':fold,'features':feature_set,'model':name,'train_minutes':len(train),
                   'test_minutes':len(test),'accuracy':accuracy_score(true,pred),
                   'macro_f1':f1_score(true,pred,average='macro',zero_division=0),
                   'balanced_accuracy':balanced_accuracy_score(true,pred)})
                if feature_set=='22 electrical' or name=='Random Forest':
                    rep=classification_report(true,pred,labels=range(4),target_names=CLASSES,output_dict=True,zero_division=0)
                    detail.extend(dict(fold=fold,features=feature_set,model=name,condition=c,**rep[c]) for c in CLASSES)
                    cm=confusion_matrix(true,pred,labels=range(4))
                    matrices.extend({'fold':fold,'features':feature_set,'model':name,'actual':CLASSES[i],'predicted':CLASSES[j],
                                     'minutes':int(cm[i,j])} for i in range(4) for j in range(4))
                    if name=='Random Forest' and feature_set=='31 combined':
                        display=['2022-02-14','2022-02-15','2022-03-09','2022-05-19']
                        demo=test.assign(predicted=pd.Series(pred,index=test.index).map(dict(enumerate(CLASSES))))
                        demo.loc[demo.day.isin(display),['bin_end','Pg','y','predicted']].to_csv(P/f'subtype_replay_fold_{fold}.csv',index=False)
                    if name=='Random Forest' and feature_set=='22 electrical':
                        small=resample(test,max_normal=2500)
                        pi=permutation_importance(mdl,small[names],small.y.map(ENC),n_repeats=3,random_state=42,n_jobs=1,
                             scoring=make_scorer(f1_score,average='macro',zero_division=0))
                        perms.extend({'fold':fold,'feature':f,'macro_f1_drop':v} for f,v in zip(names,pi.importances_mean))
                        prediction=test.assign(predicted=pd.Series(pred,index=test.index).map(dict(enumerate(CLASSES))))
                        tab=(prediction.loc[prediction.y.ne(prediction.predicted)]
                             .groupby(['y','predicted']).size().rename('minutes').reset_index()
                             .sort_values('minutes',ascending=False).head(8).assign(fold=fold))
                        errors.append(tab)
            print('Done',fold,feature_set,flush=True)
    scores=pd.DataFrame(rows)
    scores.to_csv(P/'multiclass_by_fold.csv',index=False)
    summary=scores.groupby(['features','model'],as_index=False)[['accuracy','macro_f1','balanced_accuracy']].mean()
    summary.to_csv(P/'multiclass_mean.csv',index=False)
    pd.DataFrame(detail).to_csv(P/'class_metrics_by_fold.csv',index=False)
    pd.DataFrame(matrices).to_csv(P/'multiclass_confusions.csv',index=False)
    pd.DataFrame(perms).groupby('feature').macro_f1_drop.mean().sort_values(ascending=False).to_csv(P/'rf_permutation.csv')
    pd.concat(errors).to_csv(P/'rf_top_errors.csv',index=False)
    print(summary.sort_values('macro_f1',ascending=False).to_string(index=False),flush=True)

def chrono(d):
    train=d[d.day.lt(MARCH)&d.y.eq('Normal')]
    val=d[d.day.ge(MARCH)&d.day.lt(APRIL)]
    test=d[d.day.ge(APRIL)]
    iso=make_pipeline(SimpleImputer(strategy='median'),IsolationForest(n_estimators=100,contamination='auto',
                      random_state=SEED,n_jobs=4))
    iso.fit(train[ELEC].sample(min(len(train),16000),random_state=SEED))
    negative=np.sort(-iso.score_samples(val.loc[val.y.eq('Normal'),ELEC]))
    cut=float(negative[len(negative)-1-int(.01*len(negative))])
    score=-iso.score_samples(test[ELEC]); yt=test.y.ne('Normal'); flag=score>cut
    ntn,nfp,nfn,ntp=confusion_matrix(yt,flag,labels=[False,True]).ravel()
    anomaly={'test_minutes':len(test),'tn':int(ntn),'fp':int(nfp),'fn':int(nfn),'tp':int(ntp),
      'fault_recall':float(ntp/(ntp+nfn)),'false_alarm_rate':float(nfp/(ntn+nfp)),
      'average_precision':float(average_precision_score(yt,score)),'validation_cut':cut}
    (P/'isolation_forest.json').write_text(json.dumps(anomaly,indent=2))
    common=W+['peer_pg']; models={'weather':['GTI','DTI','TA'],'weather_plus_peer':['GTI','DTI','TA','peer_pg']}
    ht=train.dropna(subset=common+['Pg'])
    hv=val.dropna(subset=common+['Pg']); htst=test.dropna(subset=common+['Pg'])
    fits=[]; loss=[]
    sample=None
    for name, fields in models.items():
        m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=20,min_samples_leaf=40,
                                      early_stopping=False,random_state=SEED).fit(ht[fields],ht.Pg)
        for split,p in [('March validation',hv),('April-May test',htst)]:
            expected=np.maximum(0,m.predict(p[fields])); normal=p.y.eq('Normal'); fault=p.y.ne('Normal')
            fits.append(dict(model=name,split=split,healthy_train_minutes=len(ht),healthy_eval_minutes=int(normal.sum()),
                        mae_w=mean_absolute_error(p.Pg[normal],expected[normal]),
                        rmse_w=root_mean_squared_error(p.Pg[normal],expected[normal])))
            if split=='April-May test':
                deficit=np.maximum(0,expected-p.Pg)
                loss.append(dict(model=name,valid_labeled_shading_minutes=int(fault.sum()),
                      expected_total_kwh=float(expected[fault].sum()/60000),
                      measured_total_kwh=float(p.Pg[fault].sum()/60000),
                      estimated_positive_deficit_kwh=float(deficit[fault].sum()/60000)))
                if sample is None: sample=p[['bin_end','day','Pg','y']].copy()
                sample['expected_'+name+'_pg_w']=expected
                sample['positive_deficit_'+name+'_w']=deficit
    sample.loc[sample.day.eq('2022-05-19')].to_csv(P/'archived_expected_power_example.csv',index=False)
    pd.DataFrame(fits).to_csv(P/'healthy_power_comparison.csv',index=False)
    pd.DataFrame(loss).to_csv(P/'observed_deficit.csv',index=False)
    print(anomaly);print(pd.DataFrame(fits).to_string(index=False));print(pd.DataFrame(loss).to_string(index=False))

if __name__=='__main__':
    d=pd.read_csv(P/'aligned_minutes.csv.gz',float_precision='round_trip')
    d['bin_end']=pd.to_datetime(d.bin_end,utc=True).dt.tz_convert('Indian/Reunion')
    d=d.loc[d.eligible].reset_index(drop=True)
    # Cohort for the ablation keeps the same days/minutes; missing covariates
    # are handled by the training-only imputer. The regressors require both feeds.
    supervised(d); chrono(d)
