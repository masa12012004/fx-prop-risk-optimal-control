import unittest
import numpy as np
import pandas as pd
from ml_edge_research import feature_frame,outcome,select_trades,folds,challenge_scenarios


class MLResearchTests(unittest.TestCase):
    def test_future_bars_cannot_change_features(self):
        idx=pd.date_range('2024-01-01',periods=250,freq='h')
        c=1.1+np.sin(np.arange(250)/5)*.001+np.arange(250)*.00001
        df=pd.DataFrame(dict(open=c,close=c+.0001,high=c+.0003,low=c-.0003,
                             tick_volume=np.arange(250)+100),index=idx)
        a,sa=feature_frame(df)
        changed=df.copy();changed.loc[idx[200]:,['open','close','high','low']]*=2
        b,sb=feature_frame(changed)
        pd.testing.assert_frame_equal(a.iloc[:200],b.iloc[:200])
        pd.testing.assert_frame_equal(sa.iloc[:200],sb.iloc[:200])

    def test_stop_is_processed_in_entry_bar(self):
        at=pd.Timestamp('2025-01-02 08:00')
        idx=pd.date_range(at-pd.Timedelta(hours=1),periods=6,freq='h')
        df=pd.DataFrame(dict(open=1.1,close=1.1,high=1.12,low=1.08,spread=10),index=idx)
        df.attrs['spread_floor']=1.
        result=outcome(df,at,1,.01,.0001,10.,lambda t:1.)
        self.assertEqual(result[3],'ambiguous_stop')
        self.assertAlmostEqual(result[0],-1.)
        self.assertGreater(result[1],0)

    def test_entry_gap_and_missing_exit_are_not_wins(self):
        at=pd.Timestamp('2025-01-02 08:00')
        idx=pd.date_range(at-pd.Timedelta(hours=1),periods=6,freq='h')
        df=pd.DataFrame(dict(open=1.1,close=1.1,high=1.101,low=1.099,spread=10),index=idx)
        df.attrs['spread_floor']=1.
        self.assertIsNone(outcome(df.iloc[:-1],at,1,.01,.0001,10.,lambda t:1.))
        df.loc[at+pd.Timedelta(hours=1),['open','low']]=1.08
        result=outcome(df,at,1,.01,.0001,10.,lambda t:1.)
        self.assertEqual(result[3],'gap_stop');self.assertAlmostEqual(result[0],-2.)

    def test_portfolio_uses_predictions_and_limits_simultaneous_entries(self):
        meta=pd.DataFrame(dict(time=[pd.Timestamp('2025-01-02 08:00')]*3,pair=['EURUSD','GBPUSD','AUDUSD']))
        chosen=select_trades(meta,np.array([[.1,.2],[.4,.1],[.3,.1]]),.15)
        self.assertEqual(chosen,[(1,0),(2,0)])

    def test_cross_pair_date_purge(self):
        meta=pd.DataFrame(dict(time=pd.to_datetime(['2022-12-20','2022-12-27','2023-01-03','2023-01-03'])))
        tr,ev=folds(meta,2023)
        self.assertEqual(tr.tolist(),[0]);self.assertEqual(ev.tolist(),[2,3])

    def test_pass_stops_before_later_losses(self):
        records=[]
        # Three profitable days and 8.4%, followed by losses in the old phase;
        # they must not retroactively fail phase one.
        for d,pnl in [(2,2.8),(3,2.8),(6,2.8),(7,-4.)]:
            t=pd.Timestamp(f'2025-01-{d:02d} 08:00')
            records.append(dict(entry_time=t,exit_time=t+pd.Timedelta(hours=4),pair='EURUSD',pnl_pct=pnl))
        scenarios=challenge_scenarios(pd.DataFrame(records),end='2025-04-01')
        self.assertEqual(scenarios.iloc[0].phase1,'pass')
        self.assertEqual(scenarios.iloc[0].phase2,'breach')


if __name__=='__main__':unittest.main()
