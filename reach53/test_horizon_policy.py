import unittest
from unittest.mock import patch
import torch
from .aperture_source import generate
from .aperture_reader import Chord
from .horizon_policy import (Choose,POLICY,LENGTH,N,ORDERS,objective,
                             counterfactuals,decide,source_rule)


class Decision(unittest.TestCase):
    def test_paid(self):
        torch.manual_seed(736)
        raw=generate(1,0,1,n=3,repeats=4,device="cpu")
        table=counterfactuals(raw,Chord("Chord").eval(),64)
        self.assertEqual(tuple(table.shape),(72,49))
        self.assertEqual(table[:,LENGTH].long().tolist(),[0,1]*36)
        prior=source_rule(table)
        models={name:Choose(name)for name in POLICY}
        for key,model in models.items():
            loss=objective(model,table)
            loss.backward()
            assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in model.parameters()),key
        pilot=table[:,:LENGTH].clone()
        orders,risks=decide(models,pilot,prior)
        a=pilot.clone()
        a[:,:27].neg_()
        other,z=decide(models,a,prior)
        torch.testing.assert_close(other,orders)
        torch.testing.assert_close(z,risks)
        self.assertEqual(tuple(orders.shape),(72,len(ORDERS)))
        self.assertEqual(tuple(risks.shape),(72,len(POLICY),N))
        with self.assertRaises(AssertionError):decide(models,raw,prior)
        pilot[:,:27].zero_()
        decide(models,pilot,prior)
        table[:,30:].zero_()
        for net in models.values():self.assertTrue(torch.isfinite(objective(net,table)))

    def test_signs(self):
        model=Choose("Both")
        score=torch.tensor([[[5.,2.,0.,-1.,-1.,-1.],[5.,-1.,0.,-1.,-1.,-1.]]])
        row=torch.zeros(1,LENGTH)
        with patch.object(model,"outputs",return_value=(score,torch.ones_like(score),torch.ones(1,2,N+1))):
            self.assertEqual(int(model(row)),0)
            score[:,:,3]=.5
            self.assertEqual(int(model(row)),3)
