"""Learned tank balance probe: predict hourly level change of each tank from measured flows/statuses + hour of day.
Fit on Dataset03 first 80%, calibrate |residual| threshold on Dataset03 last 20%, evaluate on Dataset04. Test set not used."""
import pandas as pd, numpy as np, sys, os
REPO=sys.argv[1] if len(sys.argv)>1 else '.'
RAW=os.path.join(REPO,'data','raw')+os.sep
def load(f):
    d=pd.read_csv(RAW+f); d.columns=d.columns.str.strip(); d.index=pd.to_datetime(d['DATETIME'],format='%d/%m/%y %H'); return d
d3=load('BATADAL_dataset03.csv'); d4=load('BATADAL_dataset04.csv')
gt=pd.read_csv(os.path.join(REPO,'data','ground_truth_attacks.csv'))
d3=d3.round(2)  # precision harmonisation
flows=[c for c in d3.columns if c.startswith('F_')]; stats=[c for c in d3.columns if c.startswith('S_')]
def X(d):
    h=pd.get_dummies(d.index.hour).astype(float).values
    return np.hstack([d[flows].values, d[stats].values, h, np.ones((len(d),1))])
n=len(d3); tr=slice(1,int(.8*n)); ca=slice(int(.8*n),n)
lab=pd.Series(False,index=d4.index)
for r in gt[gt.dataset=='Dataset04'].itertuples(): lab|=(d4.index>=r.start_time)&(d4.index<=r.end_time)
alarm=pd.DataFrame(index=d4.index)
for T in ['T1','T2','T3','T4','T5','T6','T7']:
    y3=d3['L_'+T].diff().values; x3=X(d3)
    lam=1.0; A=x3[tr]; b=y3[tr]
    w=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@b)
    rc=np.abs(y3[ca]-x3[ca]@w); thr=np.quantile(rc,0.998)
    r4=np.abs(d4['L_'+T].diff().values - X(d4)@w)
    alarm[T]=np.nan_to_num(r4)>thr
    r2=1-np.var(y3[ca]-x3[ca]@w)/np.var(y3[ca])
    print(f"{T}: R2(cal)={r2:.2f} thr={thr:.3f} DS04 alarm hours: attack {int(alarm[T][lab].sum())}, normal {int(alarm[T][~lab].sum())}")
any_=alarm.any(axis=1)
print("any-tank: normal-hour false alarms", int(any_[~lab].sum()), "of", int((~lab).sum()))
for r in gt[gt.dataset=='Dataset04'].itertuples():
    m=(d4.index>=r.start_time)&(d4.index<=r.end_time); f=alarm[m].sum(); f=f[f>0].to_dict()
    print(f"A{r.attack_id} [{r.target_component}] {int(any_[m].sum())}/{m.sum()} {f}")
