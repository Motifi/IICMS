import unittest
import torch
from scripts.train_paper_conditional_ppo import conditional_loss


class ConditionalUpdateTests(unittest.TestCase):
    def test_gradient_matches_exact_expected_team_rate(self):
        logits=torch.tensor([[0.,1.,-1.],[2.,-2.,1.]],dtype=torch.float64,requires_grad=True)
        q=torch.tensor([[3.,5.,7.],[-4.,1.,0.]],dtype=torch.float64)
        old=logits.detach().log_softmax(-1)
        loss=conditional_loss(logits,old,q,.2,0.)
        gradient,=torch.autograd.grad(loss,logits)
        p=old.exp()
        centered=q-(p*q).sum(-1,keepdim=True)
        scale=(p*centered.square()).sum(-1).mean().sqrt()
        torch.testing.assert_close(gradient,-p*centered/(len(q)*scale))
        shifted=conditional_loss(logits,old,q+torch.tensor([[100.],[-50.]]),.2,0.)
        other,=torch.autograd.grad(shifted,logits)
        torch.testing.assert_close(gradient,other)
