"""Create checksum-traceable, causally aligned local-time one-minute features."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
S=['Ia','Ig','Pg','Va','Vg','Fg']
W=['GTI','DTI','TA','TPV']
LABEL={0.:'Normal',1.:'Uniform shading',2.1:'Constant partial',2.2:'Constant partial',
       2.3:'Constant partial',3.1:'Constant partial',3.2:'Constant partial',4.:'Intermittent partial'}
CLASSES=list(dict.fromkeys(LABEL.values()))
BASIC=S
ELEC=S+['dc_w','eff_proxy','dc_ac_w','ac_apparent_ratio']+['d_'+c for c in S]+[s+c for c in ['Pg','Ia','Va'] for s in ('avg3_','std3_')]
EXTRA=W+['direct_tilt','diffuse_fraction','temp_delta','watts_per_gti','peer_pg']
def ratio(a,b,floor):return a/b.where(b.ge(floor))
def electrical(path, labeled):
    d=pd.read_csv(path,usecols=['time']+(S+['Fault'] if labeled else ['Pg']))
    if not d.time.str.endswith('+04:00').all():raise ValueError('Unexpected timestamp offset')
    if d.time.duplicated().any():raise ValueError('Duplicate electric timestamps')
    d=d.loc[d.time.lt('2022-06-01')].copy()
    d['bin']=d.time.str[:16]
    g=d.groupby('bin',sort=True)
    if not labeled:
        return g.Pg.agg(peer_pg='mean',peer_n='count')
    assert set(d.Fault.dropna())==set(LABEL)
    # Fault runs are checked before collapsing. Grouped folds split whole local days.
    d=d.sort_values('time')
    dt=pd.to_datetime(d.time,utc=True)
    positive=d.Fault.gt(0)
    iid=(positive & (~positive.shift(fill_value=False)|dt.diff().dt.total_seconds().gt(60))).cumsum()
    assert d.loc[positive].groupby(iid[positive]).time.apply(lambda s:s.str[:10].nunique()).max()==1
    z=g[S].mean()
    z['n']=g.size()
    z['y']=g.Fault.first().map(LABEL)
    pure=g.Fault.nunique().eq(1)&g.Fault.count().eq(z.n)
    z['pure']=pure
    z['eligible']=pure&z.n.ge(6)
    return z

def weather(path):
    pieces=[]
    for ch in pd.read_csv(path,usecols=['time',*W],chunksize=1_000_000):
        ch=ch[ch.time.lt('2022-06-01')].copy()
        if ch.empty:continue
        assert ch.time.str.endswith('+04:00').all()
        ch['bin']=ch.time.str[:16]
        agg=ch.groupby('bin')[W].agg(['sum','count'])
        pieces.append(agg)
    z=pd.concat(pieces).groupby(level=0).sum()
    vals={c:z[c]['sum'].div(z[c]['count'].where(z[c]['count'].ge(30))) for c in W}
    return pd.DataFrame(vals)
def make_features(raw):
    d=raw.sort_index().copy()
    d['bin_start']=pd.to_datetime(d.index,format='%Y-%m-%d %H:%M').tz_localize('Indian/Reunion')
    d['bin_end']=d.bin_start+pd.Timedelta(minutes=1)
    d['day']=d.bin_start.dt.strftime('%Y-%m-%d')
    # Measurements in undersampled bins cannot seed changes or rolling statistics.
    d.loc[d.n.lt(6),S]=np.nan
    d['dc_w']=d.Va*d.Ia
    d['eff_proxy']=ratio(d.Pg,d.dc_w,50)
    d['dc_ac_w']=d.dc_w-d.Pg
    d['ac_apparent_ratio']=ratio(d.Pg,d.Vg*d.Ig,50)
    # Day is the evaluation group: no feature can span two held-out groups.
    seg=(d.day.ne(d.day.shift()) | d.bin_start.diff().ne(pd.Timedelta(minutes=1))).cumsum()
    for c in S:
        d['d_'+c]=d.groupby(seg)[c].diff()
    for c in ['Pg','Ia','Va']:
        r=d.groupby(seg)[c].rolling(3,min_periods=3)
        d['avg3_'+c]=r.mean().droplevel(0)
        d['std3_'+c]=r.std().droplevel(0)
    d['direct_tilt']=d.GTI-d.DTI
    d['diffuse_fraction']=ratio(d.DTI,d.GTI,50)
    d['temp_delta']=d.TPV-d.TA
    d['watts_per_gti']=ratio(d.Pg,d.GTI,50)
    d.loc[d.peer_n.lt(6),'peer_pg']=np.nan
    return d
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('dt1','dt2','dt3'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('work'));a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    source={}
    paths={key:getattr(a,key) for key in ('dt1','dt2','dt3')}
    for key,path in paths.items():
        with path.open('rb') as f: source[key]={'md5':hashlib.file_digest(f,'md5').hexdigest(),'bytes':path.stat().st_size}
    (a.out/'data_sources.json').write_text(json.dumps(source,indent=2))
    assert source['dt2']['md5']=='3648438f944539a68ab872fcaa81d76a'
    print('Fingerprints verified for this run',flush=True)
    labeled=electrical(a.dt2,True)
    print('Labeled electrical bins',len(labeled),flush=True)
    peer=electrical(a.dt3,False)
    wx=weather(a.dt1)
    d=make_features(labeled.join(peer).join(wx))
    assert len(ELEC)==22
    d.to_csv(a.out/'aligned_minutes.csv.gz',index=False)
    use=d[d.eligible]
    counts=use.groupby('y').agg(minutes=('y','size'),days_with_class=('day','nunique'))
    counts.to_csv(a.out/'class_support.csv')
    audit={'observed_inverter_minute_bins':len(d),'eligible_labeled_bins':int(d.eligible.sum()),
       'excluded_uncertain_or_mixed_bins':int((~d.pure).sum()),'undersampled_bins':int(d.n.lt(6).sum()),
       'eligible_with_weather':int(use[W].notna().all(axis=1).sum()),
       'eligible_with_reference':int(use.peer_pg.notna().sum()),
       'electrical_features':len(ELEC),'combined_features':len(ELEC+EXTRA)}
    (a.out/'alignment_audit.json').write_text(json.dumps(audit,indent=2))
    print(counts.to_string());print(audit)
if __name__=='__main__':main()
