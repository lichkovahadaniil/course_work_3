import unittest
import torch
from config import research
from env import BatchedPredatorPreyEnv


class ResearchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.setup_world()

    def setup_world(self, **kwargs):
        self.env = e = BatchedPredatorPreyEnv(research(batch_size=1, n_prey=2,device="cpu",**kwargs))
        e.positions[:] = torch.tensor([[[1,1],[6,1],[14,14]]])
        e.food_cells[:] = torch.tensor([[[17,18,32,33],[160,161,175,176]]])
        e.age.zero_()
        self.zero = torch.zeros(1,3,dtype=torch.long)

    def step(self, dx=0, call=0):
        move,msg = self.zero.clone(), self.zero.clone()
        move[0,1],msg[0,0] = dx,call
        return self.env.step(move,msg)

    def test_hunger(self):
        self.setup_world(wolf_limit=100)
        for t in range(1,48):
            _,reward,_,info = self.step()
            if t in (10,11,46,47):
                self.assertEqual(self.env.health[0,0],{10:1000,11:990,46:10,47:1000}[t])
            self.assertEqual(info.starved[0,0],t==47)
        self.assertEqual(reward[0,0],-5)

    def test_last_chance(self):
        e=self.env
        e.age[0,1]=46
        e.positions[0,1,0]=4
        e.wolf_age.fill_(19)
        e.positions[0,2]=e.positions[0,0]
        _,r,_,i=self.step(3)
        self.assertFalse(i.starved.any())
        self.assertEqual(r[0,0],-5)
        self.assertAlmostEqual(r[0,1].item(),1.01,5)
        self.assertEqual(e.wolf_age.item(),0)
        self.assertEqual(e.health[0,1],1000)

    def test_wolf(self):
        for t in range(1,21):
            _,r,_,i=self.step()
            self.assertEqual(i.starved[0,2],t==20)
        self.assertAlmostEqual(r[0,2].item(),-5.01,5)

    def test_help(self):
        for kwargs,expected in [({},1),({'muted':True},0),({'invite_window':3},0)]:
            self.setup_world(**kwargs)
            self.env.positions[0,1,0]=7
            self.env.age[0,1]=11
            self.step(call=1)
            for _ in range(4):
                _,r,_,i=self.step(3)
            self.assertEqual(i.helped[0,0],expected)
            self.assertAlmostEqual(r[0,0].item(),2*expected+.01,5)

    def test_cancel(self):
        for reason in ('death','elsewhere','replacement'):
            self.setup_world()
            e=self.env
            e.positions[0,1,0]=7
            e.age[0,1]=11
            self.step(call=2)
            self.assertEqual(e.ttl[0,1,0],15)
            if reason=='death':
                e.positions[0,2]=e.positions[0,0]
            elif reason=='elsewhere':
                e.positions[0,1]=torch.tensor([10,10])
            else:
                e.food_alive[0,0]=False
            self.assertEqual(self.step()[3].helped.sum(),0)
            self.assertEqual(e.ttl.sum(),0)

    def test_repeat_does_not_extend_invitation(self):
        self.env.positions[0,1,0]=7
        self.env.age[0,1]=11
        self.step(call=1)
        for remaining in (14,13,12):
            self.step(call=2)
            self.assertEqual(self.env.ttl[0,1,0],remaining)

    def test_last_valid_invitation_step(self):
        self.setup_world(invite_window=4)
        self.env.positions[0,1,0]=7
        self.env.age[0,1]=11
        self.step(call=1)
        for _ in range(4):
            _,reward,_,info=self.step(3)
        self.assertEqual(info.helped[0,0],1)
        self.assertAlmostEqual(reward[0,0].item(),2.01,5)
        self.assertEqual(self.env.ttl.sum(),0)
        self.step(call=1)
        self.assertEqual(self.env.ttl.sum(),0)

    def test_dead_listener_cannot_use_old_invitation(self):
        self.env.positions[0,1,0]=7
        self.env.age[0,1]=11
        self.step(call=1)
        self.env.positions[0,2]=self.env.positions[0,1]
        _,_,_,info=self.step()
        self.assertTrue(info.caught[0,1])
        self.assertEqual(self.env.ttl.sum(),0)

    def test_individual_reward_and_satiety(self):
        e=self.env
        e.positions[0,0]=torch.tensor([2,1])
        for _ in range(10):
            _,_,_,info=self.step()
            self.assertEqual(info.food_eaten.sum(),0)
        _,r,_,info=self.step()
        self.assertEqual(info.food_eaten[0,0],1)
        self.assertAlmostEqual(r[0,0].item(),1.01,5)
        self.assertAlmostEqual(r[0,1].item(),.01,5)
        self.assertEqual(e.age[0,0],0)

    def test_multiple_wolves_share_one_capture(self):
        e=BatchedPredatorPreyEnv(research(batch_size=1,n_prey=2,n_pred=2,device='cpu'))
        e.positions[:]=torch.tensor([[[1,1],[8,8],[1,1],[1,1]]])
        e.wolf_age[:]=torch.tensor([[19,19]])
        actions=torch.zeros(1,4,dtype=torch.long)
        _,reward,_,info=e.step(actions,actions)
        self.assertEqual(info.predator_catches.tolist(),[[1,0]])
        self.assertEqual(info.starved[0,2:].tolist(),[False,True])
        self.assertAlmostEqual(reward[0,2].item(),2.99,5)
        self.assertAlmostEqual(reward[0,3].item(),-5.01,5)

    def test_last_carrot_and_episode_reset(self):
        self.setup_world(max_steps=6)
        e=self.env
        e.positions[0,1,0]=7
        e.age[0,1]=11
        e.food_alive[0,0,1:]=False
        self.step(call=1)
        for _ in range(5):
            obs,_,done,info=self.step(3)
        self.assertEqual(info.helped[0,0],1)
        self.assertTrue(done.item())
        self.assertTrue(info.rnn_reset.all())
        self.assertFalse(obs.prey.msg_mask.any())
        self.assertEqual(e.ttl.sum(),0)


if __name__=='__main__':
    unittest.main()
