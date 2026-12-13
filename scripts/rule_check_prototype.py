"""PLC state-consistency check for BATADAL (prototype, 6 Dec 2026).
Rule: a pump/valve controlled by a tank must be ON (open) when the tank is below its ON threshold
and OFF (closed) when above its OFF threshold (thresholds from CTOWN.INP [CONTROLS]).
Development data only: Dataset03 (false alarms) and Dataset04 (validation). The test set is not touched.
Section 2 (dead-band switching) is kept to document that it is NOT usable: it fires thousands of times on normal data.
"""
import pandas as pd, numpy as np, sys, os
# Run from the repository root:  python rule_check.py   (or pass the repo path: python rule_check.py /path/to/x-resillience-wds)
REPO=sys.argv[1] if len(sys.argv)>1 else '.'
RAW=os.path.join(REPO,'data','raw')+os.sep
RULES=[('PU1','T1',4,6.3),('PU2','T1',1,4.5),('V2','T2',.5,5.5),('PU4','T3',3,5.3),('PU5','T3',1,3.5),
       ('PU6','T4',2,3.5),('PU7','T4',3,4.5),('PU8','T5',1.5,4),('PU10','T7',2.5,4.8),('PU11','T7',1,3)]
def load(f):
    d=pd.read_csv(RAW+f); d.columns=d.columns.str.strip()
    d['t']=pd.to_datetime(d['DATETIME'],format='%d/%m/%y %H'); return d.set_index('t')
def violations(d,tol):
    out=pd.DataFrame(index=d.index)
    for a,T,lo,hi in RULES:
        L=d['L_'+T]; S=d['S_'+a]
        out[a]=((L<lo-tol)&(S==0))|((L>hi+tol)&(S==1))
    return out
gt=pd.read_csv(os.path.join(REPO,'data','ground_truth_attacks.csv'))
d3=load('BATADAL_dataset03.csv'); d4=load('BATADAL_dataset04.csv')
for tol in [0.0,0.1,0.25,0.5]:
    v3=violations(d3,tol); v4=violations(d4,tol)
    any3=v3.any(axis=1); any4=v4.any(axis=1)
    lab=pd.Series(False,index=d4.index)
    hits=[]
    for r in gt[gt.dataset=='Dataset04'].itertuples():
        m=(d4.index>=r.start_time)&(d4.index<=r.end_time); lab|=m
        hits.append(f"A{r.attack_id}:{int(any4[m].sum())}/{m.sum()}")
    fp4=any4[~lab].sum()
    print(f"tol={tol}: DS03 alarm hours {any3.sum()}/{len(d3)} by asset {v3.sum()[v3.sum()>0].to_dict()} | DS04 FP {fp4}/{(~lab).sum()} | {' '.join(hits)}")

print("\n--- with unexplained switching, and which assets fire ---")
def violations2(d,tol):
    out=pd.DataFrame(index=d.index)
    for a,T,lo,hi in RULES:
        L=d['L_'+T]; S=d['S_'+a]; Lp=L.shift(1); Sp=S.shift(1)
        state=((L<lo-tol)&(S==0))|((L>hi+tol)&(S==1))
        on_wo=(Sp==0)&(S==1)&(Lp>lo+tol)&(L>lo+tol)      # switched ON though level never below ON threshold
        off_wo=(Sp==1)&(S==0)&(Lp<hi-tol)&(L<hi-tol)     # switched OFF though level never above OFF threshold
        out[a]=state|on_wo|off_wo
    return out
for tol in [0.0,0.1,0.25]:
    v3=violations2(d3,tol); v4=violations2(d4,tol)
    lab=pd.Series(False,index=d4.index); rows=[]
    for r in gt[gt.dataset=='Dataset04'].itertuples():
        m=(d4.index>=r.start_time)&(d4.index<=r.end_time); lab|=m
        fired=v4[m].sum(); fired=fired[fired>0].to_dict()
        rows.append(f"A{r.attack_id}[{r.target_component}] {int(v4[m].any(axis=1).sum())}/{m.sum()} {fired}")
    print(f"tol={tol}: DS03 alarms {int(v3.any(axis=1).sum())} {v3.sum()[v3.sum()>0].to_dict()} | DS04 FP hours {int(v4[~lab].any(axis=1).sum())} {v4[~lab].sum()[v4[~lab].sum()>0].to_dict()}")
    for x in rows: print('   ',x)

print("\n--- state rule only: which asset fires, first alarm delay ---")
v4=violations(d4,0.0)
for r in gt[gt.dataset=='Dataset04'].itertuples():
    m=(d4.index>=r.start_time)&(d4.index<=r.end_time)
    sub=v4[m]; fired=sub.sum(); fired=fired[fired>0].to_dict()
    first=sub.any(axis=1); delay=(first.values.argmax() if first.any() else None)
    print(f"A{r.attack_id} target={r.target_component:4s} type={r.attack_type[:8]:8s} hours={int(first.sum())}/{m.sum()} delay_h={delay} assets={fired} sensors={r.affected_sensors}")
lab=pd.Series(False,index=d4.index)
for r in gt[gt.dataset=='Dataset04'].itertuples(): lab|=(d4.index>=r.start_time)&(d4.index<=r.end_time)
pred=v4.any(axis=1); tp=(pred&lab).sum(); fp=(pred&~lab).sum(); fn=(~pred&lab).sum()
p=tp/(tp+fp); rc=tp/(tp+fn); print(f"hour-level DS04: P={p:.3f} R={rc:.3f} F1={2*p*rc/(p+rc):.3f}")
