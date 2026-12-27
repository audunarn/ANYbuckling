'''
Shear lag rule of anybuckling.members against the exact capacity of a section whose flanges have the reduced width.

Exact usage factors come from linear programming over fibres (class 1 and 2) or from the elastic moduli (class 3). The
rule, applied to the exact usage factor of the full section, is divided by the exact usage factor of the section with
reduced flanges. Below 1.0 the rule would be unsafe. The code is checked to apply the same rule to the interaction
formulas of EN 1993-1-1. How far those deviate from the exact capacity is a separate matter, not measured here.
Run from the repository root: python docs/review/checks/verify_members_shear_lag.py
'''
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[3] / 'src'))
sys.path.insert(0, str(Path(__file__).parents[3] / 'tests'))
from scipy.optimize import linprog
from concurrent.futures import ProcessPoolExecutor
from anybuckling.members import MemberSection as S, check_ec3
from test_members_ec3 import lag
from anybuckling.members.ec3 import _cross_section_factor as _cs
def fibres(s,by,bz):
    '''(y,z,area); by, bz: factor on horizontal and vertical plates. I: strip next to the web. Box: strips next to the corners.'''
    out=[]; n=40
    def plate(y0,y1,z0,z1,ny,nz):
        for i in range(ny):
            for k in range(nz):
                out.append((y0+(y1-y0)*(i+.5)/ny,z0+(z1-z0)*(k+.5)/nz,(y1-y0)*(z1-z0)/ny/nz))
    hw=s.h-2*s.tf
    for sg in(1,-1):
        a,b=sorted((sg*s.h/2,sg*(s.h/2-s.tf)))
        if s.is_i: plate(-by*s.b/2,by*s.b/2,a,b,n,2)
        else:
            plate(-s.b/2,-s.b/2+by*s.b/2,a,b,n//2,2); plate(s.b/2-by*s.b/2,s.b/2,a,b,n//2,2)
            c,d=sorted((sg*s.b/2,sg*(s.b/2-s.tw)))
            # the vertical plate keeps strips next to the corners, bz of its clear height
            r=bz*hw/2; plate(c,d,hw/2-r,hw/2,2,n//2); plate(c,d,-hw/2,-hw/2+r,2,n//2)
    if s.is_i: plate(-s.tw/2,s.tw/2,-hw/2,hw/2,2,n)
    return np.array(out)
def exact(F,f,N,My,Mz):
    y,z,A=F.T; load=np.array([N/1e6,My/1e6,Mz/1e6]); m=len(A)
    Aeq=np.c_[np.array([A*f,A*f*z,A*f*y])/1e6,-load]
    r=linprog(np.r_[np.zeros(m),-1],A_eq=Aeq,b_eq=np.zeros(3),bounds=[(-1,1)]*m+[(0,None)],method='highs')
    return 1/r.x[-1]
def job(seed):
    R=random.Random(seed); res=[]
    while len(res)<25:
        box=R.random()<.4; h=R.uniform(.1,.6); b=h*R.uniform(.4,1.6); tf=R.uniform(.02,.12)*h; tw=R.uniform(.02,.12)*min(h,b)
        try: s=(S.welded_box if box else S.welded_i)(h,b,max(tw,.003),max(tf,.003))
        except ValueError: continue
        f=355e6; L=R.uniform(3,40)*b; u=[R.random()**2 for _ in range(3)]; g=R.uniform(.3,.9)/sum(u)
        N=-g*u[0]*s.A*f*R.choice((1,1,0)); My=g*u[1]*s.Wel_y*f; Mz=g*u[2]*s.Wel_z*f*R.choice((1,1,0))
        k=dict(fy=f,buckling_length_y=L,buckling_length_z=L,buckling_length_t=L,length=L,N=N,My=(My,My),Mz=(Mz,Mz),torsionally_restrained=True)
        try: r=check_ec3(s,**k)
        except ValueError: continue
        if r.uf is None: continue
        by=lag(s.b/2,L); bz=lag(s.h/2,L) if box and Mz else 1.
        if min(by,bz)==1: continue
        F=fibres(s,by,bz); G=fibres(s,1,1); cl=r.steps['section class']
        beta=min(by,bz); more=Mz/beta if s.is_i else Mz                # the rule: larger Mz, then everything / beta
        code=r.checks['cross-section']; assert abs(code*beta/_cs(s,cl<=2,f,abs(N),My,more)-1)<1e-9
        if cl<=2: e,rule=exact(F,f,-N,My,Mz),exact(G,f,-N,My,more)/beta
        else:
            def el(F,Mz):
                y,z,A=F.T; return -N/A.sum()/f+My*s.h/2/(A*z*z).sum()/f+Mz*(by*s.b/2 if s.is_i and F is not G else s.b/2)/(A*y*y).sum()/f
            e,rule=el(F,Mz),el(G,more)/beta
        res.append((rule/e,beta,box,cl))
    return res
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p: A=[x for r in p.map(job,range(40)) for x in r]
    for box in(0,1):
        for lo,cl in((1,2),(3,3)):
            v=sorted(x[0] for x in A if x[2]==box and lo<=x[3]<=cl)
            if v: print('box' if box else 'I  ','class',lo,'-',cl,len(v),'rule/exact min %.3f median %.3f max %.3f'%(v[0],v[len(v)//2],v[-1]))
    low = min(x[0] for x in A)
    print('PASS' if low > .9999 else 'FAIL', 'lowest %.4f' % low)
    sys.exit(0 if low > .9999 else 1)
