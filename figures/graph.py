from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
r=list(map(json.loads,open(Path(__file__).resolve().parents[1]/'runs/map_single_91/world0.jsonl')))
im=Image.new('RGB',(1650,740),'white')
d=ImageDraw.Draw(im)
def label(x,y,s,size=40,b=False,c='black'):
 d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/times'+('bd' if b else '')+'.ttf',size),fill=c,anchor='mm')
for j,t in enumerate([436,437,439]):
 x0=90+545*j
 label(x0+200,40,['Передача сигнала','Первый шаг на зов','Поимка'][j],43,True)
 label(x0+200,96,'Ход '+str(t)+(' · итог' if j else ' · начало'),38)
 for k in range(6):
  d.line((x0+k*80,185,x0+k*80,585),fill='#647472',width=2)
  d.line((x0,185+k*80,x0+400,185+k*80),fill='#647472',width=2)
  if k<5:
   label(x0+k*80+40,151,str(4+k),33)
   label(x0-38,225+80*k,str(10+k),33)
 def xy(pos):return (x0+40+80*(pos[0]-4),225+80*(pos[1]-10))
 for i in [6,1]:
  x,y=xy(r[t]['positions'][i] if j==0 else r[t+1]['positions'][i] if j==1 else [5,12])
  if j==2:
   if i==6:
    assert all([sum(pair) for pair in zip(r[t]['positions'][a],[[0,0],[0,-1],[0,1],[-1,0],[1,0]][r[t]['moves'][a]])]==[5,12] for a in [1,6])
    d.rectangle((x-37,y-37,x+37,y+37),fill='#252f33');label(x,y,'ХЖ',35,True,'white')
  elif i==6:d.rectangle((x-32,y-32,x+32,y+32),fill='#252f33');label(x,y,'Х',42,True,'white')
  else:d.ellipse((x-33,y-33,x+33,y+33),outline='#252f33',width=5);label(x,y,'Ж',42,True)
 label(x0+200,634,['Зов без еды','Жертва идёт к хищнику','Оба в клетке (5, 12)'][j],38)
label(825,710,'Ж — жертва, Х — хищник, ХЖ — общая клетка. Числа по краям обозначают координаты.',34)
im.save(Path(__file__).with_name('ambush.png'))
