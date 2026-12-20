"""Pygame view of the private-information communication task, CPU inference."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import pygame as pg
import torch
from symbolic_env import SymbolicConfig,SymbolicEnv,SymbolicPolicy
from viewer import pixel_sprite,grass_board


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--mode',default='normal')
    args=parser.parse_args()
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    c=replace(SymbolicConfig(**saved['config']),device='cpu',batch_size=1)
    model=SymbolicPolicy(c).eval()
    model.load_state_dict(saved['model'])
    env=SymbolicEnv(c)
    memory=model.initial_hidden(1,2)
    pg.init()
    window=pg.display.set_mode((980,650))
    pg.display.set_caption('Условный протокол — выбор безопасной грядки')
    font=pg.font.SysFont('consolas',18)
    small=pg.font.SysFont('consolas',15)
    board=pg.transform.scale(grass_board(15),(600,600))
    hare=pg.transform.scale(pixel_sprite('hare'),(32,32))
    food=pg.transform.scale(pixel_sprite('food'),(24,24))
    modes=['normal','muted','swapped','permuted','constant','shuffled']
    mode=args.mode if args.mode in modes else 'normal'
    running=True
    paused=True
    show_truth=True
    rate=4
    clock=pg.time.Clock()
    elapsed=0.
    trials=wins=0
    last='SPACE — начать'
    last_code=0
    hold=0.
    def text(s,x,y,color='#f3edce',size=font):
        window.blit(size.render(s,False,color),(x,y))
    while running:
        dt=clock.tick(60)/1000
        step=False
        for event in pg.event.get():
            if event.type==pg.QUIT:
                running=False
            if event.type==pg.KEYDOWN:
                if event.key==pg.K_ESCAPE:
                    running=False
                elif event.key==pg.K_SPACE:
                    paused=not paused
                elif event.key==pg.K_RIGHT:
                    step=True
                elif event.key==pg.K_m:
                    mode=modes[(modes.index(mode)+1)%len(modes)]
                elif event.key==pg.K_t:
                    show_truth=not show_truth
                elif event.key==pg.K_r:
                    env.reset()
                    memory=model.initial_hidden(1,2)
                elif event.key in (pg.K_UP,pg.K_DOWN):
                    rate=max(1,min(30,rate+(1 if event.key==pg.K_UP else -1)))
        elapsed+=dt
        hold=max(0.,hold-dt)
        if (step or (not paused and elapsed>=1/rate)) and hold==0:
            elapsed=0
            view=env.observe(mode)
            with torch.no_grad():
                move,msg,_,after=model(view,memory)
            move,msg=move.argmax(-1),msg.argmax(-1)
            if env.tick.item()==0:
                last_code=msg[0,0].item()
            _,_,reset,info=env.step(move,msg)
            memory=after.masked_fill(reset[...,None],0)
            if info['ended'].item():
                trials+=1
                wins+=int(info['success'].item())
                last=('Успех' if info['success'].item() else 'Неверный участок')+f' · символ {last_code}'
                hold=.7
        window.fill('#11241f')
        window.blit(board,(0,0))
        if c.task=='maze':
            for y in range(7,max(c.start_y,11)+1):
                pg.draw.rect(window,'#756543',(7*40,y*40,40,40))
            for x in range(4,11):
                pg.draw.rect(window,'#756543',(x*40,7*40,40,40))
        for side,x in enumerate((4,10)):
            window.blit(food,(x*40+8,7*40+8))
            if show_truth:
                pg.draw.rect(window,'#6be780' if side==env.target.item() else '#ff544c',(x*40,7*40,40,40),2)
        for x,y in env.positions[0].tolist():
            window.blit(hare,(x*40+4,y*40+4))
        text('Наблюдатель',620,22,color='#ffcb66')
        text('Скрытый факт',620,62)
        text(('Безопасно слева' if env.target.item()==0 else 'Безопасно справа') if show_truth else 'Скрыт',620,88)
        text('Отправитель знает ответ.',620,130,size=small)
        text('Слушатель видит два',620,154,size=small)
        text('одинаковых участка.',620,176,size=small)
        text(f'Канал {mode}',620,220)
        text(f'Символ {last_code}',620,250)
        text(f'Фаза {env.tick.item()}',620,280)
        text(f'Успех {wins}/{trials}',620,320)
        text(f'{100*wins/max(trials,1):.1f}%',620,350)
        text('SPACE пауза / запуск',620,408,size=small)
        text('RIGHT один шаг',620,433,size=small)
        text('M изменить канал',620,458,size=small)
        text('T скрыть истину',620,483,size=small)
        text('R новый опыт',620,508,size=small)
        text('UP/DOWN скорость',620,533,size=small)
        text(last,20,615)
        pg.display.flip()
    pg.quit()


if __name__=='__main__':
    main()
