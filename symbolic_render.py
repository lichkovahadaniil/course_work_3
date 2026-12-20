"""Export a saved symbolic policy and its hidden context as an observer video."""
import argparse
from dataclasses import replace
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import torch
from symbolic_env import SymbolicConfig,SymbolicEnv,SymbolicPolicy
from render import write_video


@torch.no_grad()
def frames(checkpoint,steps,mode):
    torch.set_num_threads(1)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    c=replace(SymbolicConfig(**saved['config']),device='cpu',batch_size=1)
    model=SymbolicPolicy(c).eval()
    model.load_state_dict(saved['model'])
    env=SymbolicEnv(c)
    memory=model.initial_hidden(1,2)
    wins=trials=last=0
    font=ImageFont.load_default(size=17)
    for tick in range(steps):
        image=Image.new('RGB',(800,560),'#11241f')
        draw=ImageDraw.Draw(image)
        scale=32
        for y in range(15):
            for x in range(15):
                corridor=(x==7 and 7<=y<=max(c.start_y,11)) or (y==7 and 4<=x<=10)
                color='#756543' if corridor and c.task=='maze' else ('#24433b' if (x+y)%2 else '#294940')
                draw.rectangle((x*scale,y*scale,x*scale+30,y*scale+30),fill=color)
        for side,x in enumerate((4,10)):
            draw.rectangle((x*scale+9,7*scale+7,x*scale+23,7*scale+25),fill='#ffae47')
            draw.rectangle((x*scale,7*scale,x*scale+31,7*scale+31),outline='#6be780' if side==env.target.item() else '#ff544c',width=2)
        for index,(x,y) in enumerate(env.positions[0].tolist()):
            px,py=x*scale+16,y*scale+16
            draw.ellipse((px-10,py-8,px+10,py+10),fill='#fff5d8')
            draw.rectangle((px-8,py-18,px-3,py-5),fill='#fff5d8')
            draw.rectangle((px+3,py-18,px+8,py-5),fill='#fff5d8')
        labels=['SYMBOLIC PROTOCOL',f'Task: {c.task}',f'Channel: {mode}',
                f'Hidden safe site: {"LEFT" if env.target.item()==0 else "RIGHT"}',
                f'Last code: {last}',f'Correct: {wins}/{trials}',
                'Sender sees private cue.', 'Listener sees equal sites.',
                'Only observer sees safety.']
        for i,label in enumerate(labels):
            draw.text((500,25+34*i),label,font=font,fill='#f3edce')
        draw.text((15,505),f'Step {tick+1}   |   seed {c.seed}   |   no receiver access to hidden fact',font=font,fill='#ffcb66')
        yield image
        view=env.observe(mode)
        move,msg,_,after=model(view,memory)
        move,msg=move.argmax(-1),msg.argmax(-1)
        if env.tick.item()==0:
            last=msg[0,0].item()
        _,_,reset,info=env.step(move,msg)
        memory=after.masked_fill(reset[...,None],0)
        if info['ended'].item():
            trials+=1
            wins+=int(info['success'].item())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--fps',type=int,default=6)
    parser.add_argument('--mode',default='normal')
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new video filename')
    write_video(args.output,frames(args.checkpoint,args.steps,args.mode),args.fps)
