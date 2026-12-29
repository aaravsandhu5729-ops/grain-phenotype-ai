import tempfile
import unittest
from pathlib import Path
import numpy as np
import benchmark as b

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.y=b.load_dataset()

    def test_dataset(self):
        self.assertEqual(self.x.shape,(210,7))
        self.assertEqual(np.bincount(self.y).tolist(),[0,70,70,70])
        self.assertEqual(len(np.unique(self.x,axis=0)),210)

    def test_checksum_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"altered.txt";p.write_text("bad")
            with self.assertRaisesRegex(ValueError,"checksum"):
                b.load_dataset(p)

    def test_split_complete_disjoint_stratified(self):
        parts=b.split_indices(self.y)
        self.assertEqual([len(p) for p in parts],[126,42,42])
        ids=np.concatenate(parts)
        self.assertEqual(sorted(ids.tolist()),list(range(210)))
        for p in parts:
            self.assertEqual(len(set(np.bincount(self.y[p])[1:])),1)
        for p,q in zip(parts,b.split_indices(self.y)):
            np.testing.assert_array_equal(p,q)

    def test_validation_rejects_missing_and_inconsistent(self):
        x=self.x[:2].copy();x[0,1]=np.nan
        with self.assertRaises(ValueError):b.validate_features(x)
        x=self.x[:2].copy();x[0,2]=0.1
        with self.assertRaises(ValueError):b.validate_features(x)
        with self.assertRaises(ValueError):b.validate_features(self.x[:,:-1])

    def test_scaling_preserves_compactness(self):
        x=b.scale_perturbation(self.x,1.25)
        np.testing.assert_allclose(x[:,2],self.x[:,2])
        np.testing.assert_allclose(x[:,0]/self.x[:,0],1.25**2)
        np.testing.assert_allclose(x[:,1]/self.x[:,1],1.25)
        b.validate_features(x)
        with self.assertRaises(ValueError):b.scale_perturbation(self.x,-1)

    def test_gate_fail_closed(self):
        class Bad:
            classes_=np.array([1,2,3])
            def predict_proba(self,x):return np.tile([.99,.005,.005],(len(x),1))
        tr,cal,_=b.split_indices(self.y)
        ref=b.distribution_reference(self.x[tr],self.y[tr])
        gate=b.calibrate_gate(Bad(),ref,self.x[cal],np.full(len(cal),2))
        self.assertFalse(gate["validation_target_met"])
        _,_,_,accepted=b.evaluate_gate(Bad(),ref,gate,self.x[cal])
        self.assertFalse(accepted.any())

    def test_wilson(self):
        self.assertIsNone(b.wilson(0,0))
        lo,hi=b.wilson(36,42)
        self.assertTrue(0<lo<36/42<hi<=1)

    def test_end_to_end_and_reproducibility(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            with contextlib.redirect_stdout(io.StringIO()):
                r=b.run(outdir=d);s=b.run(outdir=e)
            self.assertEqual(r,s)
            self.assertEqual((Path(d)/"test_predictions.csv").read_bytes(),
                             (Path(e)/"test_predictions.csv").read_bytes())
            self.assertIn("<svg",(Path(d)/"benchmark.svg").read_text())
            for metrics in r["test_models"].values():
                self.assertEqual(sum(map(sum,metrics["confusion_matrix"])),42)
                self.assertEqual(metrics["n"],42)
            for metrics in r["stress"].values():
                self.assertEqual(metrics["accepted"]+metrics["review"],42)
                self.assertEqual(metrics["correct_accepted"]+metrics["wrong_accepted"],
                                 metrics["accepted"])

if __name__=="__main__":unittest.main()
