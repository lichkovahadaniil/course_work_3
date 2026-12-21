from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import csv,json,math
root=Path(__file__).resolve().parents[1]/'runs'
blue='#17436a';red='#a53718';black='#151b1c'
def font(n,b=False):return ImageFont.truetype('C:/Windows/Fonts/times'+('bd' if b else '')+'.ttf',n)
def label(x,y,txt,n=38,col=black,anch='mm',b=False):
 d.text((x,y),str(txt),font=font(n,b),fill=col,anchor=anch)
def line(a,b,fill=black,w=3):d.line([a,b],fill=fill,width=w)
def canvas(h=745):
 global im,d
 im=Image.new('RGB',(1680,h),'white');d=ImageDraw.Draw(im)
def plot(name,arr,ticks,title,leg):
 canvas()
 for i,caption in enumerate(leg):
  x=240+i*710; col=[blue,red][i]
  line((x,50),(x+78,50),col,8);label(x+95,48,caption,43,col,'lm',True)
 X=lambda i:146+1475*(i-1)/(len(arr)-1)
 Y=lambda p:606-485*p
 for y in [0,20,40,60,80,100]:
  v=Y(y/100);line((144,v),(1621,v),'#bbc3cb',2)
  label(119,v,str(y)+' %',37,black,'rm')
 for x in ticks:
  line((X(x),608),(X(x),618));label(X(x),647,x,38)
 label(880,709,title,42)
 for i,col in enumerate([blue,red]):
  pts=[(X(j+1),Y(row[i])) for j,row in enumerate(arr)]
  if i==0:d.line(pts,col,7)
  else:
   start=0
   for (x,y),(u,v) in zip(pts,pts[1:]):
    n=max(1,int(math.hypot(u-x,v-y)))
    for a in range(n):
     if (start+a)%38<24:line((x+(u-x)*a/n,y+(v-y)*a/n),(x+(u-x)*(a+1)/n,y+(v-y)*(a+1)/n),col,7)
    start+=n
  for j in ticks:
   x,y=pts[j-1];r=9
   if i:d.rectangle((x-r,y-r,x+r,y+r),fill='white',outline=col,width=5)
   else:d.ellipse((x-r,y-r,x+r,y+r),fill=col)
 im.save(Path(__file__).with_name(name+'.png'))
def csvdata(path):
 return [list(map(float,x)) for x in list(csv.reader(open(root/path)))[1:]]
h=csvdata('hare_calls_v3_42/learning.csv')
w=csvdata('wolf_lure_v2_93/learning.csv')
plot('prey',[x[1:] for x in h],[1,10,20,30,40,50,60,70,80,90,100],'Цикл обучения модели 42',['Нашли пищу','Избежали поимки'])
plot('pred',[(x[2],x[-1]) for x in w],[1,4,8,12,16,20,24,28,32,36,40,44,48],'Цикл обучения хищника',['Первая охота в серии','Восьмая охота в серии'])
canvas(750)
for i,(txt,c) in enumerate([('Погибли от голода',blue),('Пойманы хищником',red)]):
 x=365+i*650;d.rectangle((x,22,x+48,61),fill=c);label(x+65,43,txt,42,c,'lm',True)
a=json.loads((root/'map_eval_42/results.json').read_text())['means']
for i,(k,desc) in enumerate([('normal','Обычная связь'),('no_food','Без зова к пище'),('no_alarm','Без тревоги'),('no_hares','Жертвы молчат'),('no_wolf','Хищник молчит'),('mute','Все молчат')]):
 y=136+92*i;label(345,y,desc,39,black,'rm')
 x=379
 for j,(m,c) in enumerate([('hunger',blue),('caught',red)]):
  width=a[k][m]*30;d.rectangle((x,y-33,x+width,y+33),fill=c);label(x+width/2,y,('%.2f'%a[k][m]).replace('.',','),38,'white');x+=width
 label(x+18,y,('%.2f'%a[k]['deaths']).replace('.',','),40,black,'lm',True)
label(840,694,'Среднее число смертей жертв на одной карте за 300 ходов',43)
im.save(Path(__file__).with_name('mortality.png'))
