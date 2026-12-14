"""Fixed-signal M15 execution sensitivity for the validation-ranked comparator.
No model retraining, trade reselection, or parameter changes.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ml_edge_research import ROOT,OUT,RISK


def replay():
    name=json.loads((OUT/'locked_selection.json').read_text())['champion']
    tape=pd.read_csv(OUT/f'trades_{name}.csv',parse_dates=['entry_time','exit_time'])
    samples=pd.read_csv(OUT/'samples.csv',parse_dates=['time']).set_index(['pair','time'])
    market={}
    for p in (ROOT/'data'/'H1').glob('*_H1.csv'):
        market[p.stem[:6]]=pd.read_csv(p,parse_dates=['time']).set_index('time')
    output=[];issues=[]
    for pair,group in tape.groupby('pair'):
        path=ROOT/'data'/'M15'/f'{pair}_M15.csv'
        if not path.exists():
            issues.append(dict(pair=pair,issue='missing_file',trades=len(group)));continue
        bars=pd.read_csv(path,parse_dates=['time']).set_index('time')
        ps=.01 if pair.endswith('JPY') else .0001
        floor=1. if 'USD' in pair else 2.
        def conv(t):
            if pair[3:]=='USD':return 1.
            q=pair[3:];qp=q+'USD' if q+'USD' in market else 'USD'+q
            prior=t.floor('h')-pd.Timedelta(hours=1)
            if prior not in market[qp].index:return None
            c=float(market[qp].at[prior,'close'])
            return c if qp.startswith(q) else 1/c
        for tr in group.itertuples():
            at=tr.entry_time;d=tr.direction;steps=pd.date_range(at,periods=17,freq='15min')
            if at not in bars.index:
                issues.append(dict(pair=pair,issue='missing_entry',entry_time=str(at)));continue
            ce=conv(at)
            if ce is None:continue
            stopdist=float(samples.at[(pair,at),'stop_pips'])*ps
            entry=float(bars.at[at,'open']);stop=entry-d*stopdist;target=entry+d*1.5*stopdist
            spread=max(float(market[pair].at[at-pd.Timedelta(hours=1),'spread'])/10,floor)
            maximum=spread;hit=None
            for j,t in enumerate(steps):
                if t not in bars.index:break
                b=bars.loc[t]
                if j==16:hit=(float(b.open),t,'time_exit');break
                maximum=max(maximum,float(b.spread)/10)
                if d*(b.open-stop)<=0:hit=(float(b.open),t,'gap_stop');break
                if d*(b.open-target)>=0:hit=(target,t,'target_gap');break
                sh=b.low<=stop if d==1 else b.high>=stop
                th=b.high>=target if d==1 else b.low<=target
                if sh or th:
                    hit=(stop if sh else target,t+pd.Timedelta(minutes=15),
                         'ambiguous_stop' if sh and th else ('stop' if sh else 'target'));break
            if hit is None:
                issues.append(dict(pair=pair,issue='incomplete_path',entry_time=str(at)));continue
            price,xt,reason=hit;cx=conv(xt)
            if cx is None:
                issues.append(dict(pair=pair,issue='missing_conversion',entry_time=str(at)));continue
            pv1,pv2=100000*ps*ce,100000*ps*cx
            risk=stopdist/ps*pv1
            gross=d*(price-entry)/ps*pv2/risk
            cost=((spread/2+.3)*pv1+(maximum/2+.3)*pv2+7)/risk
            output.append(dict(pair=pair,entry_time=at,exit_time_m15=xt,reason_m15=reason,
                               h1_r=tr.net_r,m15_r=gross-cost,difference_r=gross-cost-tr.net_r))
    result=pd.DataFrame(output);result.to_csv(OUT/'m15_replay_trades.csv',index=False)
    pd.DataFrame(issues).to_csv(OUT/'m15_replay_issues.csv',index=False)
    summary=[]
    for year in (2025,2026):
        r=result[result.entry_time.dt.year==year]
        summary.append(dict(year=year,trades=len(r),h1_return_pct=float(r.h1_r.sum()*RISK),
                            m15_return_pct=float(r.m15_r.sum()*RISK),
                            changed_outcomes=int((r.difference_r.abs()>.01).sum())))
    payload=dict(model=name,selected_trades=len(tape),replayed_trades=len(result),issues=issues,annual=summary,
                 limitation='Fixed-signal bar replay, not historical bid/ask tick execution; no missing-data repair.')
    (OUT/'m15_replay_summary.json').write_text(json.dumps(payload,indent=2,default=str))
    print(json.dumps(payload,indent=2,default=str))


if __name__=='__main__':replay()
