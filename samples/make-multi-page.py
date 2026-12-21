from PIL import Image
S='samples/'
pg=Image.new('RGB',(1240,1754),(250,247,240))
for f,(x,y,w) in [('demo-person.jpg',(90,120,560)),('p-12-1.jpg',(660,300,500)),('p-51-2.jpg',(330,900,620))]:
    im=Image.open(S+f).convert('RGB').resize((w,w),Image.LANCZOS); pg.paste(im,(x,y))
pg.save('samples/multi-page.jpg',quality=90)
