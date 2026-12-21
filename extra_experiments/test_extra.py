import unittest
import numpy as np
import torch

from ecosystem_eval import Control
from hare_lesson import HarePolicy, Lesson
from wolf_lesson import WolfCaller
from .metrics import information, stable
from .strategies import World, decide


class Experiments(unittest.TestCase):
    def test_relative_anonymous_packet(self):
        lesson = Lesson(1, 42, 'cpu', symbols=9)
        lesson.start()
        features = []
        for shift, sender in [(0,0),(0,2),(2,0)]:
            lesson.positions[:] = torch.tensor([[0,0],[6+shift,7],[0,0]])
            lesson.positions[0,sender] = torch.tensor([10+shift,7])
            msg = torch.zeros_like(lesson._prev_msg)
            msg[0,sender] = 8
            obs = lesson._observe(lesson.positions, msg).prey
            packet = obs.messages[:,1].sum(1)
            self.assertEqual(packet.shape[-1],12)
            self.assertEqual(packet[0,8],1)
            source = lesson.positions[:,1]+(8*packet[:,-3:-1]).round().long()
            features.append(lesson.features(obs,packet[:,:9],source))
        for x in features:
            self.assertEqual(x.shape,(1,5,11))
            self.assertTrue(torch.equal(x,features[0]))

    def test_no_access_to_dictionary_or_other_history(self):
        for name in ['Random','Silent','UCB1','Thompson','Neural']:
            a, b = [World(name, hare_seed=s, batch=8) for s in (42,37)]
            a.history[1:] += 9
            self.assertFalse(b.history.any())
            # Hold all rows constant for rejection sampling, then vary dictionary.
            a.history.zero_()
            self.assertTrue(torch.equal(a.wolf_action(),b.wolf_action()))
            self.assertNotEqual(a.food_code.item(),b.food_code.item())

    def test_paired_before_intervention(self):
        a,b = [World(name,batch=16) for name in ('Silent','Oracle')]
        b.oracle = 1
        for w in (a,b):
            w.phase.fill_(6)
        for _ in range(4):
            for key,x in vars(a.env).items():
                if isinstance(x,torch.Tensor):
                    self.assertTrue(torch.equal(x,getattr(b.env,key)),key)
            self.assertTrue(torch.equal(a.rng.get_state(),b.rng.get_state()))
            self.assertTrue(torch.equal(a.env.generator.get_state(),b.env.generator.get_state()))
            a.step()
            b.step()
            if not torch.equal(a.messages,b.messages):
                break

    def test_original_map(self):
        for name,mode in [('Random','random_wolf'),('Silent','no_wolf'),('Neural','normal')]:
            a,b = World(name,batch=8),Control(mode,batch=8)
            for _ in range(20):
                a.step()
                b.step()
                self.assertTrue(torch.equal(a.messages,b.messages))
                self.assertTrue(torch.equal(a.env.positions,b.env.positions))

    def test_death(self):
        for name in ['UCB1','Thompson','Neural']:
            w = World(name,batch=2)
            w.env.positions[:, :-1] = 0
            w.env.positions[:, -1] = 12
            w.env.wolf_age[0] = w.cfg.wolf_limit-1
            w.phase.fill_(3)
            w.choice.fill_(1)
            w.history.fill_(2)
            self.assertTrue(w.step()[2].starved[0,-1])
            for t in [w.history,w.phase,w.choice,w.env.wolf_age]:
                self.assertFalse(t[0].any())
                self.assertTrue(t[1].any())

    def test_rename(self):
        for name in ['UCB1','Thompson']:
            rng = torch.Generator().manual_seed(41)
            h = torch.zeros(20000,5,2,dtype=torch.long)
            for i in range(5 if name=='UCB1' else 1):
                a = decide(name,h,rng)
                self.assertLess((a.bincount()/len(a)-.2).abs().max(),.015)
                WolfCaller.remember(h,a,a==1)
            if name=='UCB1':
                self.assertTrue((h.sum(-1)==1).all())
            h[:] = torch.tensor([[2,2],[1,3],[2,2],[1,3],[3,1]])
            order = torch.tensor([0,4,3,1,2])
            x = decide(name,h,rng)
            y = order[decide(name,h[:,order],rng)]
            self.assertLess(((x.bincount(minlength=5)-y.bincount(minlength=5))/len(h)).abs().max(),.02)

    def test_entropy_normalization(self):
        for v in (2, 4, 8):
            uniform = information(np.ones((2, v+1)))
            self.assertAlmostEqual(uniform['all_norm'], 1)
            self.assertAlmostEqual(uniform['active_norm'], 1)
            active = information([[0]+[1]*v]*2)
            self.assertAlmostEqual(active['all_norm'], np.log2(v)/np.log2(v+1))
            self.assertAlmostEqual(active['active_norm'], 1)

    def test_information(self):
        x = information([[0,5,5,0,0],[0,0,0,5,5]])
        for prefix in ['active','all']:
            self.assertEqual([x[prefix+'_'+k] for k in ['H','within','I']], [2,1,1])
        y = information([[9,1,0],[0,0,10]])
        self.assertAlmostEqual(y['active_I'], y['active_HC'])
        self.assertEqual(stable(np.array([.92,.89,.9,.95])),3)

    def test_dimensions(self):
        self.assertEqual(sum(p.numel() for p in WolfCaller().parameters()),65)
        for k in (3,5,9):
            h = HarePolicy(k)
            self.assertEqual(h.weights.numel(),k+2)
            self.assertEqual(h.sender(torch.eye(2)).size(-1),k)
            World('Thompson',hare=h,batch=4).step()

