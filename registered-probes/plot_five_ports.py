"""Draw the nominal M3 seam and two local sections from the verified masks."""
from registered_probe import fixtures, DIGESTS, sha256
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle, Circle
from pathlib import Path

home=Path(__file__).resolve().parent
name, pair = next(fixtures())
assert name == 'base'
assert tuple(sha256(m).hexdigest() for m in pair)==DIGESTS['base']
assert int(np.sum(pair[0] != pair[1])) == 24
W,H = 1200,1320
ink='#0B2C41'; sea='#006C69'; note='#3D5868'; paper='#F8FAF9'
low='#102F46'; high='#FFCA63'; grid='#29485C'; edge='#CDDADE'
f=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor=paper)
ax=f.add_axes([0,0,1,1]); ax.set(xlim=(0,W),ylim=(H,0)); ax.axis('off')
fonts=[FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+t+'.ttc') for t in ['Regular','Bold']]
def label(x,y,s,px=24,col=ink,b=0,ha='left'):
    ax.text(x,y,s,ha=ha,va='center',color=col,fontsize=px*.72,fontproperties=fonts[b],zorder=9)
def line(x,y,a,b,c=edge,w=1):
    ax.plot([x,a],[y,b],lw=w,c=c,zorder=4)
def box(x,y,w,h,fill,ec='none',lw=0):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=ec,lw=lw,zorder=5))
def dot(x,y,r,fill,ec='none',lw=0):
    ax.add_patch(Circle((x,y),r,facecolor=fill,edgecolor=ec,lw=lw,zorder=6))
label(48,44,'三维复合材料    /    五孔模型',24,sea,1)
label(1152,44,'256 × 256 × 256 体素',23,note,0,'right')
line(48,79,1152,79)
label(45,137,'同样五个孔，导电率为何能相差 54 倍以上？',47,ink,1)
label(48,205,'两相各占一半，都沿三个方向贯通。约 1678 万个体素中，只有 24 个位置不同。',26,note)
label(48,264,'接缝横截面',26,sea,1)
label(209,264,'x = 128，显示整个周期',23,note)
dot(853,264,7,high,'#996220',.8); label(872,264,'高导相',22,note)
box(1013,257,14,14,low); label(1039,264,'低导相',22,note)
for k,(m,x,p) in enumerate(zip(pair,[48,640],[64,8])):
    y=300; sz=512
    s=m[128]
    pos=np.argwhere(np.fft.fftshift(s))-128
    assert len(pos)==5 and s[p,p] and s[0,0]
    ax.add_patch(Rectangle((x,y),sz,sz,facecolor=low,lw=0,zorder=2))
    for t in range(1,8):
        line(x+64*t,y,x+64*t,y+sz,grid,1)
        line(x,y+64*t,x+sz,y+64*t,grid,1)
    for a,b in pos:
        dot(x+256+2*a,y+256-2*b,6.4,high)
    dot(x+256+2*p,y+256-2*p,12.9,'none','white',1.4)
    label(x+23,y+32,'AB'[k],30,'white',1)
    label(x+sz/2,854,('四个外侧孔 + 一个中心孔','四个内侧孔 + 一个中心孔')[k],27,ink,1,'center')
    t=m[112:145,p-7:p+8,p].T[::-1].copy()
    expected=(np.abs(np.arange(-7,8))[:,None] <= (np.abs(np.arange(-16,17))[None,:] if not k else 0))
    assert np.array_equal(t, np.broadcast_to(expected,t.shape))
    d=15; left=x+8.5; top=972
    for i,j in np.ndindex(t.shape):
        bit=t[i,j]
        box(left+d*j,top+d*i,d,d,high if bit else low,'#E3AC44' if bit else grid,.45)
    box(left+16*d+1,top+7*d+1,d-2,d-2,'none','white',1.45)
    label(x+256,1233,('A   通过孔口后，通道迅速变宽','B   此段通道始终只有一格宽')[k],25,ink,1,'center')
label(48,927,'白圈处的纵截面',26,sea,1)
label(267,927,'沿 x 轴向两侧各取 16 格，白框标出孔心。',23,note)
line(48,1266,1152,1266)
label(48,1293,'相导电率比为 100 万时，连续模型给出  kA / kB > 54.83。上图孔点已放大，下图逐格绘制。',21,note)
f.savefig(home/'five-ports.png',dpi=150)
