import unittest
import numpy as np
from paper_strategy_v3 import tube_endpoint,engine


class PaperStrategyTests(unittest.TestCase):
    def test_telescope_matches_explicit_signed_crossings(self):
        rng=np.random.default_rng(42);p=1.1+np.cumsum(rng.normal(0,.00015,16))
        seconds=np.arange(16)*60;anchor=p[0];span=.005;ns=30;window=600
        grid=anchor-2*span+np.arange(1,ns+1)*4*span/ns
        slopes=span/14400*np.r_[np.tan(np.pi*np.arange(1,10)/20),-np.tan(np.pi*np.arange(1,10)/20)]
        signs=np.sign(grid[None,None,:]+slopes[None,:,None]*seconds[:,None,None]-p[:,None,None])
        crossings=np.diff(signs,axis=0).sum(axis=(1,2))/2
        expected=-50*crossings[-10:].sum()/(len(slopes)*window)
        actual=tube_endpoint(p,seconds,anchor,span,ns=ns)[-1]
        self.assertAlmostEqual(actual,expected,12)

    def test_future_price_cannot_change_tube_history(self):
        sec=np.arange(31)*60;p=1.1+np.arange(31)*.00005
        first=tube_endpoint(p,sec,p[0],.005)
        p[20:]+=1
        second=tube_endpoint(p,sec,p[0],.005)
        np.testing.assert_allclose(first[:20],second[:20],equal_nan=True)

    def test_flat_path_has_zero_tube_on_symmetric_slopes(self):
        result=tube_endpoint(np.full(21,1.1),np.arange(21)*60,1.1,.005)
        self.assertTrue(np.all(np.abs(result[10:])<1e-10))

    def fixture(self):
        prices=np.full((6,4,5),1.1);prices[:,:,1]=1.101;prices[:,:,2]=1.099;prices[:,:,4]=.0001
        # entry idx, exit idx, pair, direction, entry bid, entry spread, risk/lot, gross/lot, cost/lot
        C=np.array([[0,3,0,1,1.1,.0001,1000,200,10],
                    [1,4,0,1,1.1,.0001,1000,200,10],
                    [1,4,1,1,1.1,.0001,1000,200,10],
                    [1,4,2,1,1.1,.0001,1000,200,10]],float)
        return C,prices

    def test_overlap_limits_lot_rounding_and_cash_accounting(self):
        C,p=self.fixture();out=engine(C,np.ones(4,np.bool_),p,np.zeros(6,np.int64),0,6,1,1.)
        self.assertEqual(out[2].tolist(),[0,2])
        np.testing.assert_allclose(out[3],[.01,.01])
        self.assertAlmostEqual(out[0][0],5003.8)
        self.assertAlmostEqual(out[0][-1]-5000,(out[5]-out[6]).sum())

    def test_daily_equity_guard_forces_close_and_blocks_new_entry(self):
        C,p=self.fixture();p[0,0,2]=.9
        out=engine(C,np.ones(4,np.bool_),p,np.zeros(6,np.int64),0,6,1,1.)
        self.assertEqual(out[2].tolist(),[0]);self.assertEqual(out[7].tolist(),[1])
        self.assertEqual(out[4].tolist(),[1])

    def test_future_outcome_does_not_change_entry_size(self):
        C,p=self.fixture();a=engine(C,np.ones(4,np.bool_),p,np.zeros(6,np.int64),0,6,1,1.)
        C[:,7]*=10;b=engine(C,np.ones(4,np.bool_),p,np.zeros(6,np.int64),0,6,1,1.)
        np.testing.assert_array_equal(a[3],b[3])


if __name__=='__main__':unittest.main()
