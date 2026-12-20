import unittest
import torch
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
from symbolic_env import SymbolicConfig,SymbolicEnv,SymbolicPolicy


class SymbolicTests(unittest.TestCase):
    def test_no_private_context_leak(self):
        for geometry in ('none','bearing','exact'):
            e=SymbolicEnv(SymbolicConfig(batch_size=8,device='cpu',geometry=geometry))
            e.target[:]=0
            left=e.observe()
            e.target[:]=1
            right=e.observe()
            for name in ('vision','self_state','messages','msg_mask'):
                self.assertTrue(torch.equal(getattr(left,name)[:,1],getattr(right,name)[:,1]))
            self.assertFalse(torch.equal(left.vision[:,0],right.vision[:,0]))

    def test_radius_and_mask(self):
        for radius,heard in ((7.,False),(8.,True),(10.,True)):
            e=SymbolicEnv(SymbolicConfig(batch_size=2,device='cpu',sound_radius=radius))
            e.step(torch.zeros(2,2,dtype=torch.long),torch.ones(2,2,dtype=torch.long))
            obs=e.observe()
            self.assertEqual(obs.msg_mask[:,1].any().item(),heard)
            if not heard:
                self.assertEqual(obs.messages.abs().sum(),0)

    def test_choice_oracle(self):
        e=SymbolicEnv(SymbolicConfig(batch_size=128,device='cpu'))
        target=e.target.clone()
        msg=torch.zeros(128,2,dtype=torch.long)
        msg[:,0]=1+target
        stay=torch.zeros_like(msg)
        e.step(stay,msg)
        view=e.observe()
        code=view.messages[:,1,0,:3].argmax(-1)
        move=stay.clone()
        move[:,1]=2+code
        _,reward,reset,info=e.step(move,stay)
        self.assertTrue(info['success'].all())
        self.assertTrue(reset.all())
        self.assertTrue((reward[:,0]==2).all())

    def test_maze_oracle(self):
        e=SymbolicEnv(SymbolicConfig(batch_size=32,device='cpu',task='maze'))
        target=e.target.clone()
        msg=torch.zeros(32,2,dtype=torch.long)
        msg[:,0]=1+target
        move=torch.zeros_like(msg)
        e.step(move,msg)
        for _ in range(4):
            move[:,1]=1
            e.step(move,msg)
        for _ in range(3):
            move[:,1]=3+target
            _,_,_,info=e.step(move,msg)
        self.assertTrue(info['success'].all())
        self.assertTrue((info['length']==8).all())

    def test_policy_constraints(self):
        e=SymbolicEnv(SymbolicConfig(batch_size=4,device='cpu'))
        m=SymbolicPolicy(e.config)
        move,msg,value,memory=m(e.observe(),m.initial_hidden(4,2))
        self.assertTrue((move.argmax(-1)==0).all())
        self.assertTrue(torch.isfinite(value).all())
        e.step(torch.zeros(4,2,dtype=torch.long),torch.ones(4,2,dtype=torch.long))
        move,msg,_,_=m(e.observe(),memory)
        self.assertTrue((move[:,1].argmax(-1)>=3).all())
        self.assertTrue((msg.argmax(-1)==0).all())

    def test_required_report_uses_active_symbols(self):
        e=SymbolicEnv(SymbolicConfig(batch_size=4,device='cpu',require_message=True))
        m=SymbolicPolicy(e.config)
        _,msg,_,_=m(e.observe(),m.initial_hidden(4,2))
        self.assertTrue((msg[:,0,0]<-1e8).all())
        self.assertTrue((msg[:,0].argmax(-1)>0).all())

    def test_exact_continuation(self):
        from symbolic_train import train
        torch.set_num_threads(1)
        c=SymbolicConfig(batch_size=2,device='cpu',require_message=True)
        p=dict(rollout_steps=4,sequence_length=2,minibatches=2,ppo_epochs=1)
        stub=dict(normal=dict(success=1.),acceptance=dict(passed=True))
        with TemporaryDirectory(dir='.tmp',prefix='symbolic_resume_') as temporary, patch('symbolic_train.evaluate',side_effect=lambda *a,**kw:deepcopy(stub)):
            root=Path(temporary)
            train(c,root/'full',total_steps=16,ppo_overrides=p)
            train(c,root/'part',total_steps=16,ppo_overrides=p,max_updates=1)
            train(c,root/'resume',total_steps=16,source=root/'part/checkpoints/latest.pt',
                  ppo_overrides=p,resume=True)
            a=torch.load(root/'full/checkpoints/latest.pt',weights_only=True)
            b=torch.load(root/'resume/checkpoints/latest.pt',weights_only=True)
            for key,value in a['model'].items():
                self.assertTrue(torch.equal(value,b['model'][key]),key)


if __name__=='__main__':
    unittest.main()
