"""Time the original two tasks before launching full experiments."""
from time import perf_counter
import torch
from ecosystem import Ecosystem
from wolf_lesson import Ambush


def time_batch(job, n):
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(n):
        job()
    torch.cuda.synchronize()
    return (perf_counter()-start)/n


if __name__ == '__main__':
    print(torch.cuda.get_device_name())
    world = Ecosystem(batch=2048, device='cuda')
    env = Ambush(1024,93,'cuda')
    action = env.draw(3)
    env.hunt(world.hare,action)
    print('hunt',time_batch(lambda:env.hunt(world.hare,action),4))
    print('step',time_batch(world.step,15))

