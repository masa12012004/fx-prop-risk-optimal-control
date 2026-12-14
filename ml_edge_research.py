"""Experiment 002. Run using python ml_edge_research.py.
Research only. Protocol is ml_experiment_v2.md. Never places orders.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'ml_edge_v2'
SEED = 20261104
CCYS = {'USD', 'EUR', 'GBP', 'JPY', 'CHF', 'CAD', 'AUD', 'NZD'}
FAMILIES = ['ridge', 'decision_tree', 'random_forest', 'extra_trees', 'lightgbm',
            'xgboost', 'ann', 'cnn', 'lstm', 'gru']
THRESHOLDS = [.05, .15, .30]
RISK = .5
torch.set_num_threads(2)


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')


def feature_frame(df):
    """Index is signal bar opening time; its full bar is available an hour later."""
    c, o, h, l = [df[k] for k in ('close', 'open', 'high', 'low')]
    r = np.log(c).diff()
    vol = r.rolling(72).std().clip(lower=1e-6)
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 6, 12, 24, 72, 120):
        f[f'ret{n}'] = np.log(c / c.shift(n)) / (vol * np.sqrt(n))
    for n in (6, 24, 72):
        f[f'vol{n}'] = r.rolling(n).std() / vol
        f[f'pos{n}'] = (c - l.rolling(n).min()) / (h.rolling(n).max() - l.rolling(n).min()).clip(lower=1e-7)
    f['skew24'] = r.rolling(24).skew()
    f['skew120'] = r.rolling(120).skew()
    f['body'] = (c - o) / c / vol
    f['range'] = (h - l) / c / vol
    f['upper_wick'] = (h - pd.concat([c, o], axis=1).max(axis=1)) / c / vol
    f['lower_wick'] = (pd.concat([c, o], axis=1).min(axis=1) - l) / c / vol
    f['logvol'] = np.log(vol)
    f['volume_ratio'] = df.tick_volume / df.tick_volume.rolling(24).mean().clip(lower=1)
    f['weekday_sin'] = np.sin(df.index.dayofweek * 2 * np.pi / 5)
    f['weekday_cos'] = np.cos(df.index.dayofweek * 2 * np.pi / 5)
    f['session'] = (df.index.hour >= 12).astype(float)
    gap = df.index.to_series().diff().dt.total_seconds().div(3600)
    seq = pd.DataFrame({'r': r / vol, 'range': (h-l)/c/vol, 'body': (c-o)/c/vol,
                        'volume': f.volume_ratio, 'gap': gap.clip(upper=72)/24}, index=df.index)
    return f.replace([np.inf, -np.inf], np.nan), seq


def outcome(bars, at, direction, stop_distance, ps, pv_entry, conv_exit):
    """Process 4 H1 bars from entry open, then close at next open."""
    entry = float(bars.loc[at, 'open'])
    stop, target = entry-direction*stop_distance, entry+direction*stop_distance*1.5
    floor_spread = bars.attrs['spread_floor']
    spread_entry = max(float(bars.loc[at-pd.Timedelta(hours=1), 'spread'])/10, floor_spread)
    maxspread = spread_entry
    reason, price, xt = 'time_exit', None, at+pd.Timedelta(hours=4)
    for j in range(5):
        t = at+pd.Timedelta(hours=j)
        if t not in bars.index:
            return None
        b = bars.loc[t]
        if j == 4:
            price = float(b.open)
            break
        maxspread = max(maxspread, float(b.spread)/10)
        if direction*(b.open-stop) <= 0:
            price, reason, xt = float(b.open), 'gap_stop', t
            break
        if direction*(b.open-target) >= 0:
            price, reason, xt = target, 'target_gap', t
            break
        sh = b.low <= stop if direction == 1 else b.high >= stop
        th = b.high >= target if direction == 1 else b.low <= target
        if sh or th:
            price = stop if sh else target
            reason = 'ambiguous_stop' if sh and th else ('stop' if sh else 'target')
            xt = t+pd.Timedelta(hours=1)
            break
    conv = conv_exit(xt)
    if conv is None or price is None:
        return None
    pv_exit = 100000*ps*conv
    risk_lot = stop_distance/ps*pv_entry
    gross = direction*(price-entry)/ps*pv_exit/risk_lot
    costs = ((spread_entry/2+.3)*pv_entry + (maxspread/2+.3)*pv_exit + 7)/risk_lot
    return gross, costs, xt, reason


def build_dataset():
    paths = sorted(p for p in (ROOT/'data'/'H1').glob('*_H1.csv')
                   if p.stem[:3] in CCYS and p.stem[3:6] in CCYS)
    market = {}
    for p in paths:
        df = pd.read_csv(p, parse_dates=['time']).set_index('time').sort_index()
        if df.index.duplicated().any():
            raise ValueError(f'duplicate times: {p}')
        if not ((df.low <= df[['open','close']].min(axis=1)) &
                (df.high >= df[['open','close']].max(axis=1)) & (df.low > 0)).all():
            raise ValueError(f'invalid OHLC: {p}')
        df.attrs['spread_floor'] = 1.0 if 'USD' in p.stem[:6] else 2.0
        market[p.stem[:6]] = df
    pairs = sorted(market)
    samples, xs, sequences, ys, gs, cs, exits = [], [], [], [], [], [], []
    issues = []
    feature_names = None
    for pair, df in market.items():
        log('features and execution labels: '+pair)
        ps = .01 if pair.endswith('JPY') else .0001
        f, seq = feature_frame(df)
        daily = df.groupby(df.index.normalize()).agg(high=('high','max'), low=('low','min'), count=('close','size'))
        daily = daily[(daily.index.dayofweek < 5) & (daily['count'] >= 20)]
        # Each value describes THAT completed day; retrieve strictly earlier date.
        adr = (daily.high-daily.low).rolling(20).mean()
        def conversion(at):
            quote = pair[3:]
            if quote == 'USD':
                return 1.0
            qpair = quote+'USD' if quote+'USD' in market else 'USD'+quote
            qt = at-pd.Timedelta(hours=1)
            qdf = market[qpair]
            if qt not in qdf.index:
                return None
            value = float(qdf.at[qt, 'close'])
            return value if qpair.startswith(quote) else 1/value
        for i in np.flatnonzero(np.isin(df.index.hour, [8,13]) & (df.index.dayofweek < 5)):
            at = df.index[i]
            if i < 144 or df.index[i-1] != at-pd.Timedelta(hours=1):
                continue
            ai = adr.index.searchsorted(at.normalize())-1
            if ai < 0 or not np.isfinite(adr.iloc[ai]):
                continue
            stop = .35*float(adr.iloc[ai])
            conv = conversion(at)
            if conv is None:
                issues.append(dict(pair=pair,time=str(at),issue='missing_entry_conversion'))
                continue
            pv = 100000*ps*conv
            cost_est = (max(float(df.spread.iloc[i-1])/10,df.attrs['spread_floor'])+.6+7/pv)/(stop/ps)
            if cost_est > .15:
                continue
            x = f.iloc[i-1].to_numpy(dtype=float)
            sq = seq.iloc[i-24:i].to_numpy(dtype=float)
            if not np.isfinite(x).all() or not np.isfinite(sq).all():
                continue
            result = [outcome(df,at,d,stop,ps,pv,conversion) for d in (1,-1)]
            if any(r is None for r in result):
                issues.append(dict(pair=pair,time=str(at),issue='missing_future_label'))
                continue
            onehot = [float(pair == p) for p in pairs]
            # Entry opening price is observed; no entry-bar high/low/close is used.
            gap = (df.open.iloc[i]-df.close.iloc[i-1])/stop
            x = np.r_[x, cost_est, gap, stop/ps, onehot]
            xs.append(x)
            sequences.append(sq)
            gs.append([r[0] for r in result]); cs.append([r[1] for r in result])
            ys.append([r[0]-r[1] for r in result])
            exits.append([r[2].value for r in result])
            samples.append(dict(time=at,pair=pair,stop_pips=stop/ps,
                                reason_long=result[0][3],reason_short=result[1][3]))
        feature_names = list(f.columns)+['cost_est_r','entry_gap_r','stop_pips']+['pair_'+p for p in pairs]
    meta = pd.DataFrame(samples)
    order = meta.sort_values(['time','pair']).index.to_numpy()
    meta = meta.iloc[order].reset_index(drop=True)
    meta.to_csv(OUT/'samples.csv',index=False)
    pd.DataFrame(issues).to_csv(OUT/'data_issues.csv',index=False)
    arrays = dict(X=np.asarray(xs,dtype=np.float32)[order], S=np.asarray(sequences,dtype=np.float32)[order],
                  Y=np.asarray(ys,dtype=np.float32)[order], G=np.asarray(gs,dtype=np.float32)[order],
                  C=np.asarray(cs,dtype=np.float32)[order], E=np.asarray(exits,dtype=np.int64)[order])
    np.savez_compressed(OUT/'dataset.npz',**arrays)
    save_json(OUT/'dataset_manifest.json',dict(features=feature_names,samples=len(meta),issues=len(issues),
              hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              label_description='long and short net R; H1 exit/conversion approximations'))
    return arrays, meta


class Net(nn.Module):
    def __init__(self, family, width, features):
        super().__init__()
        self.family = family
        self.context = nn.Sequential(nn.Linear(features,width),nn.ReLU(),nn.Dropout(.15))
        if family == 'cnn':
            self.encoder = nn.Sequential(nn.Conv1d(5,width,3,padding=1),nn.ReLU(),
                                         nn.Conv1d(width,width,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        elif family in ('lstm','gru'):
            self.encoder = (nn.LSTM if family == 'lstm' else nn.GRU)(5,width,batch_first=True)
        self.head = nn.Sequential(nn.Linear(width if family=='ann' else width*2,width),nn.ReLU(),nn.Linear(width,2))
    def forward(self,x,s):
        context = self.context(x)
        if self.family == 'ann':
            z = context
        else:
            temporal = self.encoder(s.transpose(1,2)).squeeze(-1) if self.family=='cnn' else self.encoder(s)[0][:,-1,:]
            z = torch.cat([context,temporal],dim=1)
        return self.head(z)


def fit_predict(family, variant, data, train, evaluate, save_path=None):
    X, S, Y = data['X'],data['S'],data['Y']
    torch.manual_seed(SEED); np.random.seed(SEED)
    if family in ('ann','cnn','lstm','gru'):
        sx, ss = StandardScaler().fit(X[train]), StandardScaler().fit(S[train].reshape(-1,5))
        xt = torch.tensor(np.clip(sx.transform(X[train]),-8,8),dtype=torch.float32)
        seq = torch.tensor(np.clip(ss.transform(S[train].reshape(-1,5)).reshape(-1,24,5),-8,8),dtype=torch.float32)
        yt = torch.tensor(Y[train],dtype=torch.float32)
        net = Net(family,16 if variant==0 else 32,X.shape[1])
        opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        loss_fn = nn.MSELoss()
        generator = torch.Generator().manual_seed(SEED)
        net.train()
        for epoch in range(12 if variant==0 else 20):
            for batch in torch.randperm(len(train),generator=generator).split(512):
                opt.zero_grad()
                loss = loss_fn(net(xt[batch],seq[batch]),yt[batch])
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1)
                opt.step()
        net.eval()
        preds=[]
        with torch.no_grad():
            for b in np.array_split(evaluate,max(1,int(np.ceil(len(evaluate)/2048)))):
                xx = torch.tensor(np.clip(sx.transform(X[b]),-8,8),dtype=torch.float32)
                sq = torch.tensor(np.clip(ss.transform(S[b].reshape(-1,5)).reshape(-1,24,5),-8,8),dtype=torch.float32)
                preds.append(net(xx,sq).numpy())
        if save_path:
            torch.save(dict(state=net.state_dict(),family=family,variant=variant,features=X.shape[1]),save_path.with_suffix('.pt'))
            joblib.dump((sx,ss),save_path.with_suffix('.scalers.joblib'))
        return np.concatenate(preds)
    if family == 'ridge':
        model = make_pipeline(StandardScaler(),Ridge(alpha=100 if variant==0 else 1000))
    elif family == 'decision_tree':
        model = DecisionTreeRegressor(max_depth=3 if variant==0 else 5,min_samples_leaf=150,random_state=SEED)
    elif family in ('random_forest','extra_trees'):
        cls = RandomForestRegressor if family=='random_forest' else ExtraTreesRegressor
        model = cls(n_estimators=120,max_depth=6 if variant==0 else 10,min_samples_leaf=100,
                    max_features=.7,n_jobs=2,random_state=SEED)
    elif family == 'lightgbm':
        model = MultiOutputRegressor(LGBMRegressor(n_estimators=160,learning_rate=.03,
                   num_leaves=7 if variant==0 else 15,min_child_samples=150,reg_lambda=10,
                   verbosity=-1,n_jobs=2,random_state=SEED))
    elif family == 'xgboost':
        model = MultiOutputRegressor(XGBRegressor(n_estimators=160,learning_rate=.03,
                   max_depth=2 if variant==0 else 4,min_child_weight=100,reg_lambda=20,
                   subsample=.8,colsample_bytree=.8,n_jobs=2,random_state=SEED,tree_method='hist'))
    else:
        raise ValueError(family)
    model.fit(X[train],Y[train])
    if save_path:
        joblib.dump(model,save_path.with_suffix('.joblib'))
    return model.predict(X[evaluate])


def select_trades(meta, predictions, threshold):
    chosen=[]
    direction = predictions.argmax(axis=1)
    score = predictions.max(axis=1)
    for _, group in meta.groupby('time',sort=True):
        accepted=0; exposure=Counter()
        # Fixed stable row index tie breaker, never use realized outcomes to rank.
        for idx in sorted(group.index,key=lambda i:(-score[i],i)):
            if score[idx] < threshold or accepted == 2:
                continue
            pair = meta.at[idx,'pair']; currencies=(pair[:3],pair[3:])
            if any(exposure[c] >= 2 for c in currencies):
                continue
            chosen.append((idx,int(direction[idx])))
            exposure.update(currencies); accepted+=1
    return chosen


def account_stats(meta, data, chosen, start, end, multiplier=1.0):
    days = pd.bdate_range(start,pd.Timestamp(end)-pd.Timedelta(days=1))
    daily = pd.Series(0.,index=days)
    records=[]
    for i,d in chosen:
        at=meta.at[i,'time']
        if not pd.Timestamp(start) <= at < pd.Timestamp(end):
            continue
        r=float(data['G'][i,d]-multiplier*data['C'][i,d])
        daily.at[at.normalize()] += r
        records.append(dict(entry_time=at,exit_time=pd.Timestamp(data['E'][i,d]),pair=meta.at[i,'pair'],
                            direction=1 if d==0 else -1,net_r=r,cost_r=float(data['C'][i,d]),
                            pnl_pct=r*RISK,reason=meta.at[i,'reason_long' if d==0 else 'reason_short']))
    tape=pd.DataFrame(records)
    r=np.array([v['net_r'] for v in records]); eq=np.r_[0,daily.cumsum().values]*RISK
    downside=-r[r<0].sum()
    stat=dict(trades=len(r),mean_r=float(r.mean()) if len(r) else 0.,total_return_pct=float(r.sum()*RISK),
              sharpe=float(daily.mean()/daily.std()*np.sqrt(252)) if daily.std()>0 else 0.,
              profit_factor=float(r[r>0].sum()/downside) if downside else None,
              realized_daily_dd_pct=float((eq-np.maximum.accumulate(eq)).min()),
              win_pct=float((r>0).mean()*100) if len(r) else 0.)
    return stat,daily,tape


def bootstrap(daily):
    vals=daily.to_numpy(); n=len(vals); rng=np.random.default_rng(SEED)
    indices=(rng.integers(0,n,size=(2000,int(np.ceil(n/20)),1))+np.arange(20))%n
    means=vals[indices.reshape(2000,-1)[:,:n]].mean(axis=1)*RISK
    return np.quantile(means,[.025,.975]).tolist()


def tuning_score(meta,data,indices,pred,threshold):
    # Meta keeps global indices so portfolios cannot mismatch predictions/outcomes.
    expanded=np.full((len(meta),2),-np.inf); expanded[indices]=pred
    chosen=select_trades(meta.loc[indices],expanded,threshold)
    stats=[account_stats(meta,data,chosen,f'{year}-01-01',f'{year+1}-01-01')[0] for year in (2023,2024)]
    score=min(s['sharpe'] for s in stats) if all(s['trades']>=30 for s in stats) else -1000.
    return score,stats


def folds(meta,year):
    boundary=pd.Timestamp(f'{year}-01-01')
    train=np.flatnonzero(meta.time < boundary-pd.Timedelta(days=7))
    end=pd.Timestamp(f'{year+1}-01-01') if year<2026 else pd.Timestamp('2026-10-31')
    evaluate=np.flatnonzero((meta.time>=boundary)&(meta.time<end))
    assert meta.time.iloc[train].max() < meta.time.iloc[evaluate].min()-pd.Timedelta(days=6)
    return train,evaluate


def challenge_scenarios(tape, start='2025-01-01',end='2026-10-31'):
    """Indicative fixed-risk balance scenarios; not full contract/live execution."""
    records=tape.sort_values(['exit_time','pair']).to_dict('records') if len(tape) else []
    scenarios=[]
    def phase(begin,target):
        deadline=begin+pd.Timedelta(days=30)
        balance=0.; qualifying=0
        eligible=[t for t in records if begin <= t['entry_time'] < deadline]
        grouped={}
        for t in eligible: grouped.setdefault(t['exit_time'].normalize(),[]).append(t)
        for day,ts in grouped.items():
            sod=balance;daypnl=0.
            for t in ts:
                # Approximate per-trade reference is balance before realization;
                # exact entry-balance/lot replay is a separate production requirement.
                per_trade_limit=.03*(100+balance)
                balance+=t['pnl_pct'];daypnl+=t['pnl_pct']
                if t['pnl_pct'] <= -per_trade_limit or balance <= -10 or daypnl <= -.05*(100+sod):
                    return 'breach',t['exit_time'],balance
            if daypnl>=1 and balance>=0:qualifying+=1
            if balance>=target and qualifying>=3:
                return 'pass',day+pd.Timedelta(days=1),balance
        return 'timeout',deadline,balance
    # Only starts with enough future coverage for two complete 30-day phases.
    for begin in pd.bdate_range(start,pd.Timestamp(end)-pd.Timedelta(days=60)):
        status,finish,pnl=phase(begin,8)
        if status=='pass':
            status2,finish2,pnl2=phase(finish,6)
        else:status2='not_started';finish2=None;pnl2=None
        scenarios.append(dict(start=begin,phase1=status,phase2=status2,both_pass=status=='pass' and status2=='pass'))
    return pd.DataFrame(scenarios)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--build-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'models').mkdir(exist_ok=True)
    if (OUT/'dataset.npz').exists():
        data=dict(np.load(OUT/'dataset.npz'));meta=pd.read_csv(OUT/'samples.csv',parse_dates=['time'])
    else:data,meta=build_dataset()
    log(f'Dataset: {len(meta)} opportunities, {data["X"].shape[1]} features, 24x5 sequences')
    if args.build_only:return
    valid_idx=np.concatenate([folds(meta,y)[1] for y in (2023,2024)])
    locked={}; val_predictions={}; tuning=[]
    for family in FAMILIES:
        best=None
        for variant in (0,1):
            preds=[]
            for year in (2023,2024):
                cache=OUT/f'val_{family}_{variant}_{year}.npy'
                train,ev=folds(meta,year)
                if cache.exists():p=np.load(cache)
                else:
                    log(f'TRAIN validation {family} config={variant} year={year} rows={len(train)}')
                    p=fit_predict(family,variant,data,train,ev);np.save(cache,p)
                preds.append(p)
            p=np.concatenate(preds)
            for threshold in THRESHOLDS:
                score,stats=tuning_score(meta,data,valid_idx,p,threshold)
                row=dict(family=family,variant=variant,threshold=threshold,score=score,
                         sharpe_2023=stats[0]['sharpe'],sharpe_2024=stats[1]['sharpe'],
                         trades_2023=stats[0]['trades'],trades_2024=stats[1]['trades'])
                tuning.append(row)
                if best is None or score>best['score']:best=row;best_p=p
        locked[family]=best;val_predictions[family]=best_p
        log(f'LOCK {family}: {best}')
        pd.DataFrame(tuning).to_csv(OUT/'tuning.csv',index=False)
    hybrid=np.mean([val_predictions[f] for f in ('lightgbm','xgboost','random_forest','lstm')],axis=0)
    opts=[]
    for threshold in THRESHOLDS:
        score,stats=tuning_score(meta,data,valid_idx,hybrid,threshold)
        opts.append(dict(family='hybrid',variant=None,threshold=threshold,score=score))
    locked['hybrid']=max(opts,key=lambda r:r['score'])
    champion=max(locked,key=lambda k:locked[k]['score'])
    save_json(OUT/'locked_selection.json',dict(champion=champion,models=locked,thresholds=THRESHOLDS,
               validation_years=[2023,2024],test_years=[2025,2026],seed=SEED,
               code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    log(f'VALIDATION CHAMPION LOCKED: {champion}; starting later-year evaluation')
    later_idx=np.concatenate([folds(meta,y)[1] for y in (2025,2026)])
    later={}
    for family in FAMILIES:
        preds=[]
        for year in (2025,2026):
            variant=locked[family]['variant'];cache=OUT/f'test_{family}_{variant}_{year}.npy'
            train,ev=folds(meta,year)
            if cache.exists():p=np.load(cache)
            else:
                log(f'TRAIN annual evaluation {family} config={variant} year={year} rows={len(train)}')
                p=fit_predict(family,variant,data,train,ev,OUT/'models'/f'{family}_{year}');np.save(cache,p)
            preds.append(p)
        later[family]=np.concatenate(preds)
    later['hybrid']=np.mean([later[f] for f in ('lightgbm','xgboost','random_forest','lstm')],axis=0)
    # Fixed, untuned direction baselines using 24-hour historical return.
    names=json.loads((OUT/'dataset_manifest.json').read_text())['features']
    momentum=data['X'][later_idx,names.index('ret24')]
    later['momentum']=np.column_stack([momentum,-momentum])
    later['reversal']=-later['momentum']
    later['no_trade']=np.full((len(later_idx),2),-np.inf)
    results=[]
    for family,p in later.items():
        threshold=locked[family]['threshold'] if family in locked else 0.
        expanded=np.full((len(meta),2),-np.inf);expanded[later_idx]=p
        chosen=select_trades(meta.loc[later_idx],expanded,threshold)
        np.save(OUT/f'predictions_{family}.npy',p)
        fullstat,full_daily,tape=account_stats(meta,data,chosen,'2025-01-01','2026-10-31')
        tape.to_csv(OUT/f'trades_{family}.csv',index=False)
        full_daily.rename('net_r').to_csv(OUT/f'daily_{family}.csv',index_label='date')
        for period,a,b in [('2025','2025-01-01','2026-01-01'),('2026','2026-01-01','2026-10-31'),
                           ('combined','2025-01-01','2026-10-31')]:
            for mult in (1.,1.5,2.):
                stat,daily,_=account_stats(meta,data,chosen,a,b,mult)
                ci=bootstrap(daily)
                results.append(dict(model=family,period=period,cost_multiplier=mult,
                                    selected_before_test=family==champion,**stat,ci_low_daily_pct=ci[0],ci_high_daily_pct=ci[1]))
        if family==champion:
            scenarios=challenge_scenarios(tape);scenarios.to_csv(OUT/'challenge_scenarios.csv',index=False)
            save_json(OUT/'challenge_summary.json',dict(windows=len(scenarios),
                      phase1_counts=scenarios.phase1.value_counts().to_dict(),
                      both_pass=int(scenarios.both_pass.sum()),risk_pct=RISK,
                      warning='overlapping approximate historical scenarios, not independent pass probabilities'))
    table=pd.DataFrame(results);table.to_csv(OUT/'results.csv',index=False)
    save_json(OUT/'results.json',results)
    base=table[(table.period=='combined')&(table.cost_multiplier==1)]
    lines=['# Experiment 002: ML and neural FX screen','',f'Validation-selected model: **{champion}**.',
           'All dates are previously available historical data. No model has prospective validation.',
           'Returns assume fixed 0.5% initial-capital risk per trade, before lot rounding/margin constraints.','',
           '| Model | Trades | Net return % | Sharpe | Daily realized DD % | Profit factor |',
           '|---|---:|---:|---:|---:|---:|']
    for r in base.to_dict('records'):
        lines.append(f"| {r['model']} | {r['trades']} | {r['total_return_pct']:.2f} | {r['sharpe']:.3f} | {r['realized_daily_dd_pct']:.2f} | {r['profit_factor']} |")
    c=table[(table.model==champion)&(table.cost_multiplier==1)]
    survives=all(c[c.period.isin(['2025','2026'])].total_return_pct>0) and float(c[c.period=='combined'].ci_low_daily_pct.iloc[0])>0
    stress=table[(table.model==champion)&(table.period=='combined')&(table.cost_multiplier==2)].total_return_pct.iloc[0]>0
    lines+=['',f'Both annual returns positive and combined bootstrap lower bound positive: {survives}.',
            f'Positive combined return under double costs: {stress}.',
            f'Positive worst-year validation Sharpe: {locked[champion]["score"]>0}.',
            '', 'Do not substitute the best-looking later-year model for the preselected model.',
            'Daily drawdown excludes intraday floating losses; model costs are proxies, not bid/ask execution.',
            'See ml_experiment_v2.md, data_issues.csv, locked_selection.json and challenge_summary.json.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    log('\n'.join(lines))


if __name__=='__main__':main()
