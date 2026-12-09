import pandas as pd, numpy as np, sys
from PIL import Image
from facenet_pytorch import MTCNN
m=MTCNN(keep_all=True, device='cpu')
d=pd.read_csv('work/wiki_survival.csv'); d=d[d.split=='train']
def run(sub,tag):
    r=[]; border=[0,0,0]
    for p in sub.path:
        im=Image.open('data_wiki/wiki_crop/'+p).convert('RGB'); a=np.asarray(im).astype(int); W,H=im.size
        # padding style: count crops with constant-black or constant-colour full edge strips
        edges=[a[:3].reshape(-1,3),a[-3:].reshape(-1,3),a[:,:3].reshape(-1,3),a[:,-3:].reshape(-1,3)]
        blk=any((e.max()<=8) for e in edges); const=any((e.std(0).max()<2) for e in edges)
        border[0]+=blk; border[1]+=const and not blk; border[2]+=1
        b,_=m.detect(im)
        if b is None: continue
        i=np.argmax((b[:,2]-b[:,0])*(b[:,3]-b[:,1])); x0,y0,x1,y1=b[i]
        r.append(((x1-x0)/W,(y1-y0)/H,((x0+x1)/2)/W,((y0+y1)/2)/H))
    r=np.array(r); q=lambda k: (round(float(np.median(r[:,k])),3), np.percentile(r[:,k],[25,75]).round(3).tolist())
    print(tag,"n",len(sub),"detected",len(r),"| w/W",q(0),"h/H",q(1),"cx/W",q(2),"cy/H",q(3),"| black-edge",border[0],"const-colour-edge",border[1])
run(d[d.photo_year>=2005].sample(200,random_state=1),"modern>=2005")
run(d.sample(200,random_state=2),"all-years")
