"""Regression checks for the mock protocol. Run with unittest discovery."""
import json
import unittest

import numpy as np

from report import decide, register
from run import HERE, errors, paired_bounds, ranking, unpack, validate_plan


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((HERE/"plan.json").read_text())

    def test_guard_holdout(self):
        validate_plan(self.plan)
        self.plan["training_widths"].append(self.plan["cases"]["wide"])
        with self.assertRaises(ValueError):
            validate_plan(self.plan)

    def test_output_checks(self):
        p = self.plan
        n = p["grid"]
        r = np.hypot(*(np.indices((n,n)) + 0.5 - n/2))
        fluid = r < n/2 - 1
        ref = np.zeros(p["steps"]*2 + (p["steps"]//p["output_every"])*n*n*3)
        mass, torque, field = unpack(p,ref)
        mass[:] = fluid.sum()
        torque[:] = 1
        field[...,0] = fluid
        self.assertTrue(all(x==0 for x in errors(p,ref,ref).values()))
        broken = ref.copy()
        mass, torque, field = unpack(p,broken)
        mass[5] *= 1.1
        torque[p["spinup"]:] *= 1.2
        field[...,1] = p["tip_speed"]
        for key, value in errors(p,ref,broken).items():
            self.assertGreater(value,p["limits"][key])
        torque[0] = np.nan
        with self.assertRaises(ValueError):
            errors(p,ref,broken)

    def test_bootstrap_uses_paired_times(self):
        self.assertEqual(paired_bounds([1,10,5],[0.5,5,2.5]),[0.5,0.5])

    def test_ranking_blocks_wrong_order(self):
        from run import METHODS
        results = [dict(method=m,case=case,steady_torque=t,mode="reuse",accuracy="pass",
                        seconds="0.01" if m=="L08" else "1",speedup="1",ratio_high="1")
                   for m in METHODS for case,t in [("narrow",1),("nominal",1.1),
                                                   ("wide",0.8 if m=="L08" else 1.2)]]
        ranks = ranking(self.plan,results)
        self.assertEqual(ranks[-1]["order"],"reversed")
        self.assertTrue(all(row["method"]!="L08" for row in decide(results,ranks)))

    def test_scope(self):
        self.assertEqual(len({r["ID"] for r in register(HERE.parent)}),51)


if __name__=="__main__":
    unittest.main()
