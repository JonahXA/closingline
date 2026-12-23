"""Every number in reports/LIVE-2026-12.md: live forecasts vs the backtest,
scored against the same bookmaker. Run `closingline ingest` first, then this
from the repo root."""
import pandas as pd, numpy as np
from closingline import data
from closingline.predict import load_all_predictions
from closingline.significance import _bootstrap,_diebold_mariano
K=["Div","Date","HomeTeam","AwayTeam"]; P=['p_home','p_draw','p_away']
r=data.load_results(); r['Date']=r['Date'].dt.date.astype(str)
def dv(d,c):
    q=1/d[c].astype(float).to_numpy(); return q/q.sum(1,keepdims=True)
def br(p,o): return ((p-np.eye(3)[o])**2).sum(1)
def out(d): return np.select([d.FTHG>d.FTAG,d.FTHG==d.FTAG],[0,1],2)
def rep(name,d,src):
    d=d.dropna(subset=src).sort_values('Date'); o=out(d); mk=br(dv(d,src),o); mo=br(d[P].to_numpy(float),o); x=mo-mk
    lo,hi,p=_bootstrap(x); print(f"{name:46s} n={len(d):5d} model {mo.mean():.4f} mkt {mk.mean():.4f} gap {x.mean():+.5f} ({100*x.mean()/mk.mean():.2f}%) CI[{lo:+.4f},{hi:+.4f}] p={p:.4f} DM p={_diebold_mariano(x)[1]:.4f}"); return x
PS=['PSCH','PSCD','PSCA'];B=['B365CH','B365CD','B365CA'];A=['AvgCH','AvgCD','AvgCA']
O=[c for c in PS+B+A if c in r]
bt=pd.read_csv('reports/backtest.csv'); bt=bt[bt.model=='ensemble'].drop(columns=['FTHG','FTAG']).merge(r[K+['FTHG','FTAG']+O],on=K); print('bt',len(bt))
rep('BT pinnacle close',bt,PS); x365=rep('BT bet365 close',bt,B); rep('BT avg close',bt,A)
c=bt.dropna(subset=PS+B); rep(' same matches: pinnacle',c,PS); rep(' same matches: bet365',c,B)
mo=bt.Date.str[5:7].astype(int); fh=bt[mo.isin([9,10,11,12])]; xf=rep('BT bet365, Sep-Dec only',fh,B)
for s,a,b in [('23/24','2023-07','2024-07'),('24/25','2024-07','2025-07'),('25/26','2025-07','2026-07')]: rep(f'  BT bet365 Sep-Dec {s}',fh[(fh.Date>=a)&(fh.Date<b)],B)
p=load_all_predictions(); p['Date']=p.Date.dt.date.astype(str)
L=p.merge(r[K+['Time','FTHG','FTAG']+O],on=K); ko=pd.to_datetime(L.Date+' '+L.Time).dt.tz_localize('Europe/London').dt.tz_convert('UTC'); L['ok']=pd.to_datetime(L.generated_at,utc=True,format='ISO8601')<ko
E_=L[L.model=='ensemble']; rep('LIVE all, bet365',E_,B); xl=rep('LIVE valid only, bet365',E_[E_.ok],B); rep('LIVE valid only, avg close',E_[E_.ok],A)
for m in sorted(L.model.unique()): rep(f'  live {m}',L[(L.model==m)&L.ok],B)
for d in sorted(L.Div.unique()): rep(f'  live ensemble {d}',E_[E_.ok&(E_.Div==d)],B)
for mth in ['09','10','11','12']: rep(f'  live ensemble month {mth}',E_[E_.ok&(E_.Date.str[5:7]==mth)],B)
def diff(a,b): 
    d=a.mean()-b.mean(); se=np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)); return d,se,d/se
print('live-BT365',diff(xl,x365)); print('live-BT365 SepDec',diff(xl,xf)); sd=xl.std(ddof=1); g=x365.mean()
print('sd',sd,'n for 80% power at BT gap',(2.8*sd/g)**2,'at live gap',(2.8*sd/xl.mean())**2,'power now', __import__('scipy.stats').stats.norm.sf(1.96-g/(sd/np.sqrt(len(xl)))))
