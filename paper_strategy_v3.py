"""Paper-inspired Tube + ternary rules + GA + ANN. Research only; no orders.
See paper_strategy_v3_protocol.md for frozen settings and source limitations.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import joblib
from phase_9_ga_mssr import RULES, _atr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'/'paper_strategy_v3'
PAIRS=['EURUSD','GBPUSD','AUDUSD','USDCAD']
SEED=20261104
PARAMS=[(20,),(10,50),(12,26),(10,50),(20,),(14,),(14,50),(14,50),
        (20,1.5),(20,),(14,30,70),(14,20,80),(20,2),(20,2),(20,1.5),(9,26)]
PERIODS={'train':('2025-11-01','2026-04-24'),'validation':('2026-05-01','2026-07-01'),
         'test':('2026-07-01','2026-10-31')}

def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')


def tube_endpoint(prices, seconds, anchor, prior_range, bandwidth=600, multiplier=50., ns=300):
    """Exact telescope of uniform signed crossings on a fixed session grid.
    Sums of sign differences telescope to endpoints even with intermediate reversals.
    Searchsorted handles equality as sign(0)=0, matching the explicit definition.
    """
    prices=np.asarray(prices,float);seconds=np.asarray(seconds,int)
    grid=anchor-2*prior_range+np.arange(1,ns+1)*4*prior_range/ns
    slopes=prior_range/14400*np.r_[np.tan(np.pi*np.arange(1,10)/20),-np.tan(np.pi*np.arange(1,10)/20)]
    aggregate=np.zeros(len(prices))
    for slope in slopes:
        residual=prices-slope*seconds
        less=np.searchsorted(grid,residual,side='left')
        leq=np.searchsorted(grid,residual,side='right')
        aggregate+=ns-less-leq
    lookup={int(t):i for i,t in enumerate(seconds)}
    result=np.full(len(prices),np.nan)
    for i,t in enumerate(seconds):
        j=lookup.get(int(t-bandwidth))
        if j is not None:
            result[i]=-multiplier*(aggregate[i]-aggregate[j])/(2*len(slopes)*bandwidth)
    return result


def build():
    timeline=pd.date_range('2025-11-01','2026-10-31',freq='min',inclusive='left')
    timeline=timeline[(timeline.dayofweek<5)&(timeline.hour>=12)&((timeline.hour<16)|((timeline.hour==16)&(timeline.minute==0)))]
    daydates=pd.bdate_range('2025-11-01','2026-10-30')
    dayids=daydates.get_indexer(timeline.normalize())
    prices=np.full((len(timeline),4,5),np.nan) # bid open, high, low, close, spread PRICE
    candidates=[];features=[];issues=[];hashes={}
    for pi,pair in enumerate(PAIRS):
        log('Build causal Tube / M5 rules / M1 paths: '+pair)
        path=ROOT/'data'/'M1'/f'{pair}_M1.csv'
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        d=pd.read_csv(path,parse_dates=['time']).set_index('time').sort_index()
        if d.index.duplicated().any():raise ValueError('duplicate timestamps')
        if not ((d.low<=d[['open','close']].min(axis=1))&(d.high>=d[['open','close']].max(axis=1))).all():raise ValueError('OHLC')
        d['sp']=np.maximum(d.spread.to_numpy()/10,.5)*.0001
        aligned=d.reindex(timeline)
        prices[:,pi,:]=aligned[['open','high','low','close','sp']].to_numpy()
        m5=d.resample('5min',closed='left',label='right').agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),count=('close','size'))
        m5=m5[m5['count']==5]
        feats=pd.DataFrame({name:fn(m5,*par) for (name,(fn,_)),par in zip(RULES.items(),PARAMS)})
        atr=_atr(m5,14)
        session=d[(d.index.hour>=12)&(d.index.hour<16)]
        summary=session.groupby(session.index.normalize()).agg(hi=('high','max'),lo=('low','min'),n=('close','size'))
        valid=summary[summary.n>=230]
        prior_ranges=valid.hi-valid.lo
        for day,minute in session.groupby(session.index.normalize()):
            if day<pd.Timestamp('2025-11-01') or day>=pd.Timestamp('2026-10-31') or day.dayofweek>=5:continue
            t0=day+pd.Timedelta(hours=12);end=day+pd.Timedelta(hours=16)
            j=prior_ranges.index.searchsorted(day)-1
            if j<0 or t0 not in d.index:continue
            rng=float(prior_ranges.iloc[j])
            if rng<=0:continue
            # Current first quote anchors the grid. Every subsequent endpoint is a completed M1 close.
            tt=pd.DatetimeIndex([t0]).append(minute.index+pd.Timedelta(minutes=1))
            mids=np.r_[float(d.at[t0,'open']+d.at[t0,'sp']/2),minute.close.to_numpy()+minute.sp.to_numpy()/2]
            sec=((tt-t0).total_seconds()).astype(int)
            osc=tube_endpoint(mids,sec,mids[0],rng)
            os=pd.Series(osc,index=tt)
            for at in pd.date_range(t0+pd.Timedelta(minutes=10),t0+pd.Timedelta(hours=3,minutes=30),freq='5min'):
                if at not in d.index or at not in os.index or at not in feats.index:continue
                o=float(os.at[at])
                if not np.isfinite(o) or abs(o)<.8:continue
                prev=at-pd.Timedelta(minutes=1)
                if prev not in d.index:continue
                spread=float(d.at[prev,'sp']);bid=float(d.at[at,'open'])
                if spread/.0001>2.:continue
                rules=feats.loc[at].to_numpy(float)
                if not np.isfinite(rules).all() or not np.isfinite(atr.at[at]):continue
                direction=1 if o>0 else -1
                conv=1/bid if pair=='USDCAD' else 1.
                cost_pips=spread/.0001+1.+7/(10*conv)
                stop_pips=max(10.,2*float(atr.at[at])/.0001,4*cost_pips)
                stop=bid-direction*stop_pips*.0001
                risk_lot=(stop_pips*.0001+spread+.0001)*100000*conv+7
                # Candidate exits do not depend on filters or other positions.
                expiry=min(at+pd.Timedelta(minutes=60),end)
                xt=None;xp=None;reason='';exit_sp=None
                for now in pd.date_range(at,expiry,freq='min'):
                    if now not in d.index:
                        issues.append(dict(pair=pair,time=str(at),missing=str(now),issue='unpriceable_path'));break
                    b=d.loc[now]
                    if now>=expiry or (now>at and now.minute%5==0 and now in os.index and np.isfinite(os.at[now]) and direction*os.at[now]<.2):
                        xt=now;xp=float(b.open);exit_sp=float(d.at[now-pd.Timedelta(minutes=1),'sp']) if now-pd.Timedelta(minutes=1) in d.index else float(b.sp)
                        reason='timeout' if now>=expiry else 'tube_exit';break
                    if direction*(b.open-stop)<=0:
                        xt=now;xp=float(b.open);exit_sp=float(b.sp);reason='gap_stop';break
                    if (b.low<=stop if direction==1 else b.high>=stop):
                        xt=now+pd.Timedelta(minutes=1);xp=stop;exit_sp=float(b.sp);reason='stop';break
                if xt is None:continue
                entryidx=timeline.get_indexer([at])[0];exitidx=timeline.get_indexer([xt])[0]
                if entryidx<0 or exitidx<0:continue
                cx=1/xp if pair=='USDCAD' else 1.
                gross=(xp-bid)*direction*100000*cx
                costs=((spread if direction==1 else exit_sp)+.0001)*100000*cx+7
                candidates.append(dict(pair=pair,pi=pi,entry_time=at,exit_time=xt,entry_idx=entryidx,exit_idx=exitidx,
                    direction=direction,bid_entry=bid,spread_entry=spread,risk_lot=risk_lot,gross_lot=gross,cost_lot=costs,
                    net_r=(gross-costs)/risk_lot,stop_pips=stop_pips,tube=o,reason=reason))
                features.append(np.r_[rules*direction,abs(o),spread/.0001,stop_pips,cost_pips/stop_pips,
                                      (at.hour-12)+at.minute/60,rng/.0001,[float(pi==k) for k in range(4)]])
    meta=pd.DataFrame(candidates);order=meta.sort_values(['entry_time','pi']).index.to_numpy()
    meta=meta.iloc[order].reset_index(drop=True);X=np.asarray(features,float)[order]
    meta.to_csv(OUT/'candidates.csv',index=False);pd.DataFrame(issues).to_csv(OUT/'data_issues.csv',index=False)
    np.savez_compressed(OUT/'dataset.npz',X=X,prices=prices,dayids=dayids,times=timeline.asi8,dates=daydates.asi8)
    save('manifest.json',dict(input_hashes=hashes,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((ROOT/'paper_strategy_v3_protocol.md').read_bytes()).hexdigest(),
        candidates=len(meta),unpriceable_paths=len(issues),features=list(RULES)+['abs_tube','spread_pips','stop_pips','cost_r','hour','prior_range_pips']+PAIRS,
        ofi_available=False,replication='disclosed Tube heuristic with paper-inspired GA/ANN and deterministic masks'))
    return dict(X=X,prices=prices,dayids=dayids,times=timeline.asi8,dates=daydates.asi8),meta


@njit
def engine(C,admit,prices,dayids,start,end,ndays,cost_mult):
    """Minute-event replay; position sizing uses current cash, never future exits.
    Conservative simultaneous H/L bound drives circuit breaker. Cash and MTM
    costs include estimated round-turn charges while positions are open.
    """
    bal=5000.;peak=5000.;worst_dd=0.;daily=np.zeros(ndays);active=np.full(2,-1,np.int64);lots=np.zeros(2)
    used_idx=np.full(len(C),-1,np.int64);used_lots=np.zeros(len(C));used_exit=np.zeros(len(C),np.int64)
    used_gross=np.zeros(len(C));used_cost=np.zeros(len(C));used_reason=np.zeros(len(C),np.int64)
    used_slot=np.full(2,-1,np.int64);count=0;ci=0;day=-1;sod=5000.;blocked=False;halt=False
    while ci<len(C) and C[ci,0]<start:ci+=1
    for t in range(start,end):
        dd=dayids[t]
        if dd!=day:day=dd;sod=bal;blocked=False
        # Realizations known by this timestamp happen before new entries.
        for slot in range(2):
            k=active[slot]
            if k>=0 and C[k,1]<=t:
                gross=C[k,7]*lots[slot];cost=C[k,8]*lots[slot]*cost_mult
                bal+=gross-cost;u=used_slot[slot];used_exit[u]=int(C[k,1]);used_gross[u]=gross;used_cost[u]=cost
                active[slot]=-1
        eq=bal;loweq=bal
        for slot in range(2):
            k=active[slot]
            if k<0:continue
            pi=int(C[k,2]);dr=C[k,3];b=prices[t,pi,0]
            if not np.isfinite(b):continue
            spread=prices[max(start,t-1),pi,4]
            if not np.isfinite(spread):spread=C[k,5]
            cx=1/b if pi==3 else 1.
            cost=((C[k,5] if dr==1 else spread)+.0001)*100000*cx+7
            eq+=((b-C[k,4])*dr*100000*cx-cost*cost_mult)*lots[slot]
            adverse=b
            if t>start and t>int(C[k,0]):
                v=prices[t-1,pi,2 if dr==1 else 1]
                if np.isfinite(v):adverse=v
            loweq+=((adverse-C[k,4])*dr*100000*cx-cost*cost_mult)*lots[slot]
        peak=max(peak,eq);worst_dd=min(worst_dd,loweq-peak)
        if loweq<=sod-75 or loweq<=4600:
            blocked=True
            if loweq<=4600:halt=True
            for slot in range(2):
                k=active[slot]
                if k<0:continue
                pi=int(C[k,2]);b=prices[t,pi,0]
                if not np.isfinite(b):continue
                dr=C[k,3];spread=prices[max(start,t-1),pi,4]
                if not np.isfinite(spread):spread=C[k,5]
                cx=1/b if pi==3 else 1.
                gross=(b-C[k,4])*dr*100000*cx*lots[slot]
                cost=(((C[k,5] if dr==1 else spread)+.0001)*100000*cx+7)*lots[slot]*cost_mult
                bal+=gross-cost;u=used_slot[slot];used_exit[u]=t;used_gross[u]=gross;used_cost[u]=cost;used_reason[u]=1
                active[slot]=-1
        while ci<len(C) and C[ci,0]==t:
            if admit[ci] and not blocked and not halt:
                pi=int(C[ci,2]);same=False;slot=-1;margin=0.
                for s in range(2):
                    k=active[s]
                    if k<0:slot=s
                    else:
                        if int(C[k,2])==pi:same=True
                        # USD quote notional; USDCAD base USD.
                        margin+=lots[s]*100000*(1 if int(C[k,2])==3 else C[k,4])/50
                vol=np.floor(12.5/C[ci,6]*100)/100
                requirement=vol*100000*(1 if pi==3 else C[ci,4])/50
                if slot>=0 and not same and vol>=.01 and requirement+margin<=max(0.,eq)*.8:
                    active[slot]=ci;lots[slot]=vol;used_slot[slot]=count
                    used_idx[count]=ci;used_lots[count]=vol;count+=1
            ci+=1
        daily[dd]=bal
    return daily,worst_dd,used_idx[:count],used_lots[:count],used_exit[:count],used_gross[:count],used_cost[:count],used_reason[:count],halt


def run(data,meta,admit,period,cost_mult=1.):
    a,b=PERIODS[period];times=data['times'];dates=data['dates']
    start=int(np.searchsorted(times,pd.Timestamp(a).value));end=int(np.searchsorted(times,pd.Timestamp(b).value))
    C=meta[['entry_idx','exit_idx','pi','direction','bid_entry','spread_entry','risk_lot','gross_lot','cost_lot']].to_numpy(float)
    out=engine(C,np.asarray(admit,bool),data['prices'],data['dayids'],start,end,len(dates),cost_mult)
    cash,dd,ix,lots,ext,gross,cost,forced,halt=out
    mask=(dates>=pd.Timestamp(a).value)&(dates<pd.Timestamp(b).value)
    daily=np.diff(np.r_[5000.,cash[mask]])/5000*100
    trade_net=gross-cost
    curve=np.r_[5000,cash[mask]]
    sr=float(np.mean(daily)/np.std(daily,ddof=1)*np.sqrt(252)) if np.std(daily)>0 else 0.
    stat=dict(trades=len(ix),return_pct=float(trade_net.sum()/50),gross_usd=float(gross.sum()),cost_usd=float(cost.sum()),
        sharpe=sr,profit_factor=float(trade_net[trade_net>0].sum()/-trade_net[trade_net<0].sum()) if (trade_net<0).any() else None,
        realized_daily_dd_pct=float((curve-np.maximum.accumulate(curve)).min()/50),
        conservative_intraminute_dd_pct=float(dd/50),halted_overall=bool(halt),forced_exits=int(forced.sum()))
    tape=meta.iloc[ix].copy();tape['lots']=lots;tape['actual_exit_time']=pd.to_datetime(times[ext]);tape['gross_usd']=gross;tape['cost_usd']=cost;tape['net_usd']=trade_net;tape['forced_exit']=forced
    return stat,pd.Series(daily,index=pd.to_datetime(dates[mask])),tape


def ga_fit(data,meta):
    X=data['X'][:,:16];rng=np.random.default_rng(SEED);pop=rng.dirichlet(np.ones(16),size=24);history=[]
    def fitness(w):
        admit=X@w>=.15;stat,_,_=run(data,meta,admit,'train')
        score=stat['sharpe']+.1*stat['realized_daily_dd_pct'] if stat['trades']>=30 else -1000.
        history.append(dict(trial=len(history),fitness=score,**stat,weights=w.tolist()))
        return score
    scores=np.array([fitness(w) for w in pop])
    for generation in range(12):
        elite=pop[np.argsort(scores)[-6:]];kids=[]
        for _ in range(18):
            a,b=elite[rng.integers(0,6,2)];w=np.where(rng.random(16)<.5,a,b)
            w=np.clip(w+rng.normal(0,.025,16),0,None);w=w/w.sum() if w.sum()>0 else np.ones(16)/16
            kids.append(w)
        pop=np.vstack([elite,kids]);scores=np.array([fitness(w) for w in pop])
        log(f'GA generation {generation+1}/12 best training objective {scores.max():.3f}')
    save('ga_trials.json',history)
    return pop[np.argmax(scores)]


def bootstrap(values):
    n=len(values);rng=np.random.default_rng(SEED)
    ix=(rng.integers(n,size=(2000,int(np.ceil(n/10)),1))+np.arange(10))%n
    return np.quantile(np.asarray(values)[ix.reshape(2000,-1)[:,:n]].mean(axis=1),[.025,.975]).tolist()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'dataset.npz').exists():
        data=dict(np.load(OUT/'dataset.npz'));meta=pd.read_csv(OUT/'candidates.csv',parse_dates=['entry_time','exit_time'])
    else:data,meta=build()
    log(f'Candidates: {len(meta)}, training={(meta.entry_time<pd.Timestamp("2026-04-24")).sum()}')
    weights=ga_fit(data,meta);save('ga_weights.json',dict(zip(RULES,weights.tolist())))
    filters={'tube':np.ones(len(meta),bool),'equal_rules':data['X'][:,:16].mean(axis=1)>=.15,
             'ga_rules':data['X'][:,:16]@weights>=.15}
    tr=(meta.entry_time>=PERIODS['train'][0])&(meta.entry_time<PERIODS['train'][1])
    trials=[];best=None
    for variant,(hidden,alpha) in enumerate([((16,8),1.),((32,16),10.)]):
        log(f'Fit ANN {hidden}, alpha={alpha}')
        model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=hidden,alpha=alpha,
            learning_rate_init=.001,max_iter=250,early_stopping=False,random_state=SEED))
        model.fit(data['X'][tr],meta.loc[tr,'net_r'])
        pred=model.predict(data['X'])
        for threshold in (0.,.1,.2):
            stat,_,_=run(data,meta,pred>=threshold,'validation')
            score=stat['sharpe'] if stat['trades']>=30 else -1000.
            trials.append(dict(variant=variant,threshold=threshold,score=score,**stat))
            if best is None or score>best['score']:
                best=trials[-1];bestpred=pred;bestmodel=model
    save('ann_validation.json',trials);joblib.dump(bestmodel,OUT/'ann_model.joblib');np.save(OUT/'ann_predictions.npy',bestpred)
    filters['ann_filter']=bestpred>=best['threshold'];filters['ga_ann']=filters['ga_rules']&filters['ann_filter']
    validation={name:run(data,meta,admit,'validation')[0] for name,admit in filters.items()}
    eligible={name:s['sharpe'] for name,s in validation.items() if s['trades']>=30}
    winner=max(eligible,key=eligible.get) if eligible else 'tube'
    save('locked_selection.json',dict(comparator=winner,validation=validation,ann_choice=best,
        live_ready=False,positive_validation=validation[winner]['return_pct']>0,seed=SEED))
    log('Locked comparator: '+winner)
    results=[]
    for name,admit in filters.items():
        for period in PERIODS:
            for mult in ((1.,1.5,2.) if period=='test' else (1.,)):
                stat,daily,tape=run(data,meta,admit,period,mult)
                ci=bootstrap(daily.values)
                results.append(dict(strategy=name,period=period,cost_multiplier=mult,**stat,ci_low_daily_pct=ci[0],ci_high_daily_pct=ci[1]))
                if mult==1:
                    tape.to_csv(OUT/f'trades_{name}_{period}.csv',index=False);daily.rename('return_pct').to_csv(OUT/f'daily_{name}_{period}.csv',index_label='date')
                log(f'{name} {period} costs={mult} n={stat["trades"]} return={stat["return_pct"]:.3f}% SR={stat["sharpe"]:.3f}')
    pd.DataFrame(results).to_csv(OUT/'results.csv',index=False);save('results.json',results)
    selected=[r for r in results if r['strategy']==winner and r['period']=='test']
    save('decision.json',dict(comparator=winner,live_ready=False,
        validation_positive=validation[winner]['return_pct']>0,test_positive=selected[0]['return_pct']>0,
        double_cost_positive=selected[-1]['return_pct']>0,bootstrap_lower_positive=selected[0]['ci_low_daily_pct']>0,
        true_ofi=False,exact_paper_replication=False))


if __name__=='__main__':main()
