"""Feasibility check in the real environment, not a trained protocol."""
import unittest
from dataclasses import replace
from functools import lru_cache

import torch

from config import research
from env import BatchedPredatorPreyEnv
from prey_gap_eval import swap_active
from prey_gap_packet_eval import evaluate as packet_evaluate
from eval import Policies
from models import PreyNet


def scenario(right):
    cfg = research(batch_size=1, device='cpu', seed=42, n_pred=0, channel_mode='closed')
    env = BatchedPredatorPreyEnv(cfg)
    env.reset(seed=42)
    # Identical agents, state, source coordinates and irrelevant far patch.
    env.positions[0] = torch.tensor([[7, 7], [7, 3], [0, 0], [14, 0], [0, 14], [14, 14]])
    x = 9 if right else 4
    env.food_cells[0, 0] = torch.tensor([7*15+x, 7*15+x+1, 8*15+x, 8*15+x+1])
    env.food_cells[0, 1] = torch.tensor([12*15, 12*15+1, 13*15, 13*15+1])
    env.food_alive.fill_(True)
    env.age.fill_(0)
    env.age[0, 1] = 20
    env.health.fill_(1000)
    env.just_born.zero_()
    return env


class InformationGapTest(unittest.TestCase):
    def test_balanced_scenario_has_no_initial_listener_leak(self):
        cfg = research(batch_size=8, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap', max_steps=80)
        env = BatchedPredatorPreyEnv(cfg)
        sides = torch.tensor([0,1]*4)
        rotations = torch.tensor([0,0,1,1,2,2,3,3])
        env._setup_information_gap(sides, rotations)
        # Other state must also be identical inside each left/right pair.
        env.age[1::2] = env.age[::2]
        env.health[1::2] = env.health[::2]
        sent = torch.zeros((8,6),dtype=torch.long)
        sent[:,0] = 1
        obs = env._observe(env.positions.clone(), sent).prey
        for field in ('vision','self_state','messages','msg_mask'):
            values = getattr(obs,field)[:,1]
            self.assertTrue(torch.equal(values[::2], values[1::2]), field)
        self.assertTrue((obs.vision[::2,0] != obs.vision[1::2,0]).flatten(1).any(1).all())
        self.assertFalse(obs.vision[:,1,1].bool().any())
        self.assertEqual(env.positions.shape,(8,6,2))
        self.assertTrue(((env.positions >= 0) & (env.positions < 15)).all())

    def test_listener_cannot_see_hidden_side_but_sender_can(self):
        a, b = scenario(False), scenario(True)
        sent = torch.zeros((1, 6), dtype=torch.long)
        sent[0, 0] = 1  # identical packet solely to check for unintended leakage
        left = a._observe(a.positions.clone(), sent).prey
        right = b._observe(b.positions.clone(), sent).prey
        for field in ('vision', 'self_state', 'messages', 'msg_mask'):
            self.assertTrue(torch.equal(getattr(left, field)[:, 1], getattr(right, field)[:, 1]), field)
        self.assertFalse(torch.equal(left.vision[:, 0], right.vision[:, 0]))
        self.assertFalse(left.vision[0, 1, 1].bool().any())

    def test_informed_direction_reaches_food_and_wrong_direction_does_not(self):
        for food_right in (False, True):
            for choose_right in (False, True):
                env = scenario(food_right)
                eaten = 0
                for tick in range(6):
                    moves = torch.zeros((1, 6), dtype=torch.long)
                    moves[0, 1] = (4 if choose_right else 3) if tick < 2 else 2
                    _, _, _, info = env.step(moves, torch.zeros_like(moves))
                    eaten += int(info.food_eaten[0, 1])
                self.assertEqual(eaten, int(food_right == choose_right))

    def test_listener_still_cannot_see_either_patch_at_source(self):
        cfg = research(batch_size=2, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap', max_steps=80)
        env = BatchedPredatorPreyEnv(cfg)
        env._setup_information_gap(torch.tensor([0,1]),torch.zeros(2,dtype=torch.long))
        env.positions[:,1] = torch.tensor([7,7])
        sent = torch.zeros((2,6),dtype=torch.long)
        obs = env._observe(env.positions.clone(),sent).prey
        self.assertFalse(obs.vision[:,1,1].bool().any())
        self.assertTrue(obs.vision[:,0,1].bool().flatten(1).any(1).all())

    def test_swap_preserves_packet_geometry_and_presence(self):
        env = scenario(False)
        sent = torch.tensor([[1,0,2,0,0,0]])
        before = env._observe(env.positions.clone(),sent).prey
        after = swap_active(before)
        torch.testing.assert_close(after.messages[...,1],before.messages[...,2])
        torch.testing.assert_close(after.messages[...,2],before.messages[...,1])
        torch.testing.assert_close(after.messages[...,-3:],before.messages[...,-3:])
        self.assertTrue(torch.equal(after.msg_mask,before.msg_mask))

    def test_matched_trajectory_does_not_leak_side_before_food_is_visible(self):
        cfg = research(batch_size=2, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap', max_steps=80)
        env = BatchedPredatorPreyEnv(cfg)
        env._setup_information_gap(torch.tensor([0,1]),torch.zeros(2,dtype=torch.long))
        env.age[1] = env.age[0].clone()
        env.health[1] = env.health[0].clone()
        moves = torch.zeros((2,6),dtype=torch.long)
        messages = torch.zeros_like(moves)
        moves[:,1] = 2
        messages[:,0] = 1
        for _ in range(3):
            obs,_,_,_ = env.step(moves,messages)
            for field in ('vision','self_state','messages','msg_mask'):
                values = getattr(obs.prey,field)[:,1]
                self.assertTrue(torch.equal(values[0],values[1]),field)
            self.assertFalse(obs.prey.vision[:,1,1].bool().any())

    def test_isolated_listener_cannot_see_different_animal_positions(self):
        cfg = research(batch_size=2, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap_blind', max_steps=80)
        env = BatchedPredatorPreyEnv(cfg)
        env._setup_information_gap(torch.tensor([0,1]),torch.zeros(2,dtype=torch.long))
        env.age[1] = env.age[0].clone()
        env.health[1] = env.health[0].clone()
        env.positions[:,1] = torch.tensor([7,5])
        env.positions[0,0] = torch.tensor([6,7])
        env.positions[1,0] = torch.tensor([8,7])
        sent = torch.zeros((2,6),dtype=torch.long)
        obs = env._observe(env.positions.clone(),sent).prey
        self.assertFalse(obs.vision[:,1,2].bool().any())
        for field in ('vision','self_state','messages','msg_mask'):
            values = getattr(obs,field)[:,1]
            self.assertTrue(torch.equal(values[0],values[1]),field)

    def test_isolated_listener_has_no_initial_orientation_cue(self):
        cfg = research(batch_size=4, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap_blind', max_steps=80,
                       message_geometry='none')
        env = BatchedPredatorPreyEnv(cfg)
        env._setup_information_gap(torch.zeros(4,dtype=torch.long),torch.arange(4))
        env.age[:] = env.age[0].clone()
        env.health[:] = env.health[0].clone()
        sent = torch.zeros((4,6),dtype=torch.long)
        obs = env._observe(env.positions.clone(),sent).prey
        for field in ('vision','self_state','messages','msg_mask'):
            values=getattr(obs,field)[:,1]
            for row in range(1,4):
                self.assertTrue(torch.equal(values[0],values[row]),field)

    def test_fixed_orientation_keeps_both_hidden_food_sides(self):
        cfg = research(batch_size=128, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap_blind_fixed', max_steps=80,
                       message_geometry='none')
        env = BatchedPredatorPreyEnv(cfg)
        obs = env.reset(seed=42).prey
        self.assertTrue(torch.equal(env.positions[:,0],torch.tensor([7,7]).expand(128,2)))
        self.assertTrue(torch.equal(env.positions[:,1],torch.tensor([7,3]).expand(128,2)))
        self.assertEqual(set((env.food_cells[:,0,0] % 15).tolist()),{4,9})
        self.assertFalse(obs.vision[:,1,1:3].bool().any())

    def test_radius_two_sender_sees_both_possible_hidden_sides(self):
        cfg=research(batch_size=2,device='cpu',seed=42,n_pred=0,prey_vision=2,
                     scenario='information_gap_blind_fixed_urgent',max_steps=16)
        env=BatchedPredatorPreyEnv(cfg)
        env._setup_information_gap(torch.tensor([0,1]),torch.zeros(2,dtype=torch.long))
        env.age[1]=env.age[0].clone()
        env.health[1]=env.health[0].clone()
        sent=torch.zeros((2,6),dtype=torch.long)
        obs=env._observe(env.positions.clone(),sent).prey
        self.assertEqual(tuple(obs.vision.shape[-2:]),(5,5))
        self.assertTrue(obs.vision[:,0,1].bool().flatten(1).any(1).all())
        self.assertFalse(torch.equal(obs.vision[0,0],obs.vision[1,0]))
        self.assertTrue(torch.equal(obs.vision[0,1],obs.vision[1,1]))

    def test_rotated_holdout_excludes_training_orientation(self):
        cfg = research(batch_size=128, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap_blind', exclude_zero_rotation=True,
                       max_steps=80, message_geometry='none')
        env = BatchedPredatorPreyEnv(cfg)
        env.reset(seed=42)
        positions={tuple(x) for x in env.positions[:,1].tolist()}
        self.assertEqual(positions,{(11,7),(7,11),(3,7)})

    def test_shifted_layouts_exclude_original_and_preserve_information_gap(self):
        cfg=research(batch_size=128,device='cpu',seed=42,n_pred=0,prey_vision=2,
                     scenario='information_gap_blind_fixed_shifted_urgent',max_steps=16)
        worlds=[BatchedPredatorPreyEnv(cfg) for _ in range(2)]
        for side,env in enumerate(worlds):
            env.reset(seed=42)
            env._setup_information_gap(torch.full((128,),side),torch.zeros(128,dtype=torch.long))
        a,b=worlds
        self.assertTrue(torch.equal(a.positions,b.positions))
        self.assertTrue(((a.positions[:,0]-torch.tensor([7,7]))!=0).any(-1).all())
        self.assertTrue(((a.positions>=0)&(a.positions<15)).all())
        sent=torch.zeros((128,6),dtype=torch.long)
        left=a._observe(a.positions.clone(),sent).prey
        right=b._observe(b.positions.clone(),sent).prey
        for field in ('vision','self_state','messages','msg_mask'):
            self.assertTrue(torch.equal(getattr(left,field)[:,1],getattr(right,field)[:,1]),field)
        self.assertTrue((left.vision[:,0]!=right.vision[:,0]).flatten(1).any(1).all())

    def test_visible_holdout_changes_only_listener_animal_vision_initially(self):
        cfg=research(batch_size=16,device='cpu',seed=42,n_pred=0,prey_vision=2,
                     scenario='information_gap_blind_fixed_urgent',max_steps=16)
        worlds=[BatchedPredatorPreyEnv(c) for c in (cfg,replace(cfg,scenario='information_gap_fixed_urgent'))]
        obs=[env.reset(seed=42).prey for env in worlds]
        for env in worlds:
            env.positions[:,0]=torch.tensor([7,6])
            env.positions[:,1]=torch.tensor([7,5])
        obs=[env._observe(env.positions.clone(),torch.zeros((16,6),dtype=torch.long)).prey for env in worlds]
        self.assertFalse(obs[0].vision[:,1,2].bool().any())
        self.assertTrue(obs[1].vision[:,1,2].bool().any())
        torch.testing.assert_close(obs[0].vision[:,1,[0,1,3]],obs[1].vision[:,1,[0,1,3]])
        torch.testing.assert_close(obs[0].self_state,obs[1].self_state)
        torch.testing.assert_close(obs[0].messages,obs[1].messages)

    def test_food_vision_holdout_expands_food_only(self):
        cfg=research(batch_size=1,device='cpu',seed=42,n_pred=0,prey_vision=2,
                     scenario='information_gap_blind_fixed_urgent',max_steps=16)
        worlds=[BatchedPredatorPreyEnv(c) for c in (cfg,replace(cfg,gap_listener_food_vision=2))]
        for env in worlds:
            env.reset(seed=42)
            env._setup_information_gap(torch.tensor([1]),torch.tensor([0]))
            env.positions[:,1]=torch.tensor([7,7])
        obs=[env._observe(env.positions.clone(),torch.zeros((1,6),dtype=torch.long)).prey for env in worlds]
        self.assertFalse(obs[0].vision[:,1,1].bool().any())
        self.assertTrue(obs[1].vision[:,1,1].bool().any())
        torch.testing.assert_close(obs[0].vision[:,1,[0,2,3]],obs[1].vision[:,1,[0,2,3]])
        torch.testing.assert_close(obs[0].messages,obs[1].messages)

    def test_urgent_listener_can_reach_correct_side_but_starves_on_wrong_side(self):
        for side in (0,1):
            for choice in (0,1):
                cfg = research(batch_size=1,device='cpu',seed=42,n_pred=0,
                               scenario='information_gap_blind_fixed_urgent',
                               message_geometry='none',max_steps=80)
                env=BatchedPredatorPreyEnv(cfg)
                env._setup_information_gap(torch.tensor([side]),torch.tensor([0]))
                ate=starved=0
                for tick in range(7):
                    moves=torch.zeros((1,6),dtype=torch.long)
                    moves[0,1]=(3 if choice==0 else 4) if tick in (1,2) else 2
                    _,_,_,info=env.step(moves,torch.zeros_like(moves))
                    ate += int(info.food_eaten[0,1])
                    starved += int(info.starved[0,1])
                self.assertEqual(ate,int(side==choice))
                self.assertEqual(starved,int(side!=choice))

    def test_sender_feedback_follows_outcome_once_and_ignores_symbols(self):
        for success in (False,True):
            for symbol in (0,1,2):
                configs=[research(batch_size=1,device='cpu',seed=42,n_pred=0,
                                  scenario='information_gap_blind_fixed_urgent',
                                  message_geometry='none',max_steps=16,initial_help_feedback=bonus)
                         for bonus in (0.,2.)]
                worlds=[BatchedPredatorPreyEnv(c) for c in configs]
                for env in worlds:
                    env._setup_information_gap(torch.tensor([0]),torch.tensor([0]))
                total=0.
                for tick in range(9):
                    moves=torch.zeros((1,6),dtype=torch.long)
                    if tick<7:
                        moves[0,1]=(3 if success else 4) if tick in (1,2) else 2
                    messages=torch.zeros_like(moves)
                    messages[0,0]=symbol
                    rewards=[world.step(moves,messages)[1] for world in worlds]
                    total += (rewards[1][0,0]-rewards[0][0,0]).item()
                self.assertAlmostEqual(total,2. if success else -2.,places=5)

    def test_urgent_search_requires_information_for_both_sides(self):
        # No other agents move; the receiver sees food only in radius 1.
        # Enumerate adaptive deterministic policies, including ones that use
        # newly visible food before the seven-step deadline.
        patches=({(4,7),(5,7),(4,8),(5,8)}, {(9,7),(10,7),(9,8),(10,8)})
        moves=((0,0),(0,-1),(0,1),(-1,0),(1,0))
        @lru_cache(None)
        def best(position,belief,steps):
            if not steps:
                return 0
            x,y=position
            answer=0
            for dx,dy in moves:
                point=(min(14,max(0,x+dx)),min(14,max(0,y+dy)))
                eaten=[side for side in belief if point in patches[side]]
                groups={}
                for side in belief:
                    if side in eaten:
                        continue
                    visible=tuple(sorted(cell for cell in patches[side]
                                         if max(abs(cell[0]-point[0]),abs(cell[1]-point[1]))<=1))
                    groups.setdefault(visible,[]).append(side)
                value=len(eaten)+sum(best(point,tuple(sides),steps-1) for sides in groups.values())
                answer=max(answer,value)
            return answer
        self.assertEqual(best((7,3),(0,1),7),1)
        self.assertEqual(best((7,3),(0,),7)+best((7,3),(1,),7),2)

    def test_first_packet_intervention_has_no_effect_on_input_invariant_policy(self):
        cfg = research(batch_size=16, device='cpu', seed=42, n_pred=0,
                       scenario='information_gap_blind', max_steps=80,
                       message_geometry='none')
        policy = Policies.__new__(Policies)
        policy.config=cfg
        policy.prey=PreyNet(cfg.prey_vision,True,cfg).eval()
        policy.predator=None
        for parameter in policy.prey.parameters():
            parameter.data.zero_()
        report,samples=packet_evaluate(policy,16,1729,5)
        self.assertGreater(report['eligible'],0)
        self.assertTrue(samples['eligible'].any())
        for variant in ('deleted','swapped'):
            for metric in ('correct_side_action_probability','target_food'):
                self.assertAlmostEqual(report['comparisons'][variant][metric]['mean'],0.0)


if __name__ == '__main__':
    unittest.main()
