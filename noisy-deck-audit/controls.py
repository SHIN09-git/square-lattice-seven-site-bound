"""Independent audit controls, Python 3.10+ stdlib, no input files or network.
Exact integers/Fractions for every assertion. No bitmap for asymptotic examples.
Run: python3 -B controls.py (not -O).
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial

if not __debug__:
    raise RuntimeError("Enable assertions.")


def decimal(x, n=12, upper=False):
    assert x >= 0
    s = 10**n
    v = -((-x*s)//1) if upper else (x*s)//1
    return f"{v//s}.{v % s:0{n}d}"


def math_constants():
    # 16 atan(1/5)-4 atan(1/239) (Machin); alternating-series bounds.
    def atan(a):
        t = [F((-1)**i, (2*i+1)*a**(2*i+1)) for i in range(11)]
        return sum(t[:-1]), sum(t)
    v, V = atan(5)
    w, W = atan(239)
    lo, hi = 16*v-4*W, 16*V-4*w
    assert F(314159, 100000) < lo < hi < F(314160, 100000)
    def exp_lower(t):
        return sum(t**i/factorial(i) for i in range(18))
    assert exp_lower(lo) > 23
    assert exp_lower(F(7, 10)) > 2 and exp_lower(F(7, 3)) > 10
    assert 2*((1+F(1, 11))**2-1) < F(2, 5) and 1/(46*lo) < F(1,100)
    assert 8/lo < F(255,100)
    for L, cap in [(2,28),(100,20)]:
        H_const = F(52,5) + (8/lo)*(F(201,100) + hi*hi/6 + 2*hi/L)
        assert H_const < cap
        print("H constant L>=",L,"<",decimal(H_const,8,True))
    # L=1000: ln 1000 < 7 via exp(7/3)>10.
    b = F(1,3)
    z, c, W = b*b, b**3, F(27,364)
    H = 20+F(51,20)*7
    vals = [W*(z+(1-z*z)*H*H*fac/(10000*(1-c*c))) for fac in (1,4)]
    assert vals[0]<F(19,1000) and vals[1]<F(51,1000)
    print("L=1000 TV and all-high gap bounds:",*[decimal(x,12,True) for x in vals])
    for grid, n in [(1,98),(2,140),(32,564)]:
        assert n*n < 10000*grid <= (n+2)**2
    C = (3+1/lo)**2 - F(7,2)
    assert C < F(752,100)
    for q in (F(1,10000), F(1,2500)):
        hi_k = F(1,2)+C*q
        lo_k = F(1,4)/hi_k
        assert F(1,2) - lo_k < hi_k - F(1,2) < F(752,100)*q
        print("checker q =", q, "outward",decimal(lo_k),decimal(hi_k,12,True))
    # T_p: exact difference from its tangent, tested at and near endpoints.
    def T(p,x):return (x+p)/(1+p*x)
    for b in (F(1,1000), F(1,10), F(1,3), F(1,2), F(2,3), F(99,100), F(999,1000)):
        z, c = b*b, b**3
        et = ((1-b)/(1+b))**2
        U = (1+3*et)/(3+et)
        V = et/U
        assert U-V == (1-et)**3/((3+et)*(1+3*et))
        for sign in (1,-1):
            p=T(-c,sign*z)
            d=(1-z*z)/(1-c*c)
            assert p*sign>0 and T(p,c)==sign*z
            assert (1-p*p)/(1+p*c)**2==d
            for a in [F(i,20) for i in range(-20,21)] + [c]:
                f=T(sign*z,a)
                k=(1-b)/(1+b)*(1+c*f)/(1-c*f)
                assert (2*k-U-V)/(U-V)==T(-c,f)==T(p,a)
                err=T(p,a)-sign*z-d*(a-c)
                assert err==-p*(1-p*p)*(a-c)**2/((1+p*c)**2*(1+p*a))
                assert sign*err<=0
    print("Schwarz-Pick tangent identities: 588 exact checks PASS")


def existence():
    # Factor the exact integer directly, avoiding constructing the original S.
    N=4096
    L=2**32814*10**98304
    assert 10**9877<=2**32814<10**9878
    assert L.bit_length()==359373
    # ln(2)<.7 and ln(10)<7/3, both proved above.
    log_upper=F(7,10)*32814 + F(7,3)*98304
    assert 2*N**4 > 36*(7*F(7,10)+10*log_upper)
    D=F(1639,N**2)+F(120,N**8)
    assert D < F(98,10**6)
    # U^-1=(3e6+1)/(1e6+3), flux penalty 1/20000.
    den=F(3000001,1000003)+F(1,20000)
    k=1/den
    low=den/10**6
    assert k>F(333328,10**6) and low<F(3001,10**9)
    assert k-low>F(333325,10**6) and k/low>111108
    print("D6 existence: 108182 digits; D <=",decimal(D,16,True),
          "k+ >=",decimal(k,15),"k- <=",decimal(low,15,True),
          "gap >=",decimal(k-low,15),"ratio >=",decimal(k/low,10))
    # Independent explicit R6 parameters, NOT the 108182-digit example.
    n=145
    N=2**n
    p=F(1,2**44)
    tau=F(1,N**2)
    # lambda=0, r=N^3. 2N^4 <= L < 2^(1+4n+88N).
    assert 2*10**12<16*10**12<2**44
    ln_max=1+4*n+88*N
    # Both failure probabilities are <1, for the two sequential selections.
    assert F(2*N**4,36)>2*(6+1)+10*ln_max
    D=1639*tau+120*tau**4
    beta=30*tau**4
    support=(1-beta)*p**6-7*tau
    R=(D+2*beta+14*tau)/support
    assert support>0 and R<F(1,40000)
    k=1/(den+25*10**6*(p+2*tau))
    low=1/(10**6*k)
    assert k>F(333328,10**6) and low<F(3001,10**9)
    assert k-low>F(333325,10**6) and k/low>111107
    print("R6 separate existence: R <=",decimal(R,15,True),
          "support * 2^264 >=",decimal(support*2**264,12),
          "gap >=",decimal(k-low,15),"ratio >=",decimal(k/low,10))


def finite_counterexample():
    # S = 3x3 ring in Z_4^2; compare its complement. Independent of T1 and T2.
    G=list(product(range(4),repeat=2))
    S={(x,y) for x,y in G if x!=2 and y!=2 and (x or y)}
    assert len(S)==8 and S=={((-y)%4,x) for x,y in S}
    eta=F(1,9)
    col=[sum(1 if (x,y) in S else eta for y in range(4))/4 for x in range(4)]
    assert col==[F(5,9), F(7,9), F(1,9), F(7,9)]
    h=4/sum(1/v for v in col)
    E=[h/v for v in col]
    assert sum(E)==4 and sum(v*e*e for v,e in zip(col,E))==4*h
    assert h==F(35,117) and eta/h==F(13,35)
    W=F(32,189)
    assert eta/h-h==F(296,4095)>W/4
    assert (eta/h-h)/W==F(111,260)
    def hist(hs):
        return Counter(tuple(((x+a)%4,(y+b)%4) in S for a,b in hs)
                       for x,y in G)
    for j in G:
        u=hist([(0,0),j])
        assert all(u[w]==u[tuple(not t for t in w)] for w in u)
    h3=hist([(0,0),(1,0),(2,0)])
    assert h3[(True,)*3]==2 and h3[(False,)*3]==4
    assert all(abs(h3[w]-h3[tuple(not t for t in w)])==2
               for w in product((True,False),repeat=3))
    print("T2 if K=1,2: COUNTEREXAMPLE 4x4 D2=E2=0; gap >=296/4095 >8/189")


def select_even():
    # Four extreme positions in each size bracket, incl. the case L=2 mod 4.
    count=0
    for M in (1,2,17,10**4):
        for N in (1,2,3,4,11,23):
            S=2*M*(16*M)**(2*N-1)
            a=2*N**4*S+2
            b=2*(N+1)**4*S*(16*M)**2+2
            for L in (a,a+2,a+2*N*S-2,b-4,b-2):
                assert a<=L<b and L%2==0
                r=(L-2)//(2*N*S)
                Lt=2*N*r*S
                assert r>=N**3 and Lt%4==0 and Lt<=L-2
                pad=L**2-Lt**2
                assert 0<pad*r<=3*L**2
                assert pad//2%4 in (0,2) and 4*((pad//2)//4)<=pad-4
                if L%4==0:assert (pad//2)%4==0
                count+=1
    print("even-L bracket boundaries and pad constraints:",count,"PASS")

def wave(z,a):
    return 1 if z%(2*a)<a else -1


def independent_flux(M,a,b,n,d,shift,seed):
    """Integrate affine flux components directly, without building a nodal stream.
    All fluxes use common integer scale (d+3n)*a for eta=n/d.
    """
    A,T=2*M*a,2*M*b
    assert a%T==0 and 0<n<d and all(x%T==0 for x in shift)
    U=[wave(i+shift[0],a) for i in range(A)]
    V=[wave(i+shift[1],a) for i in range(A)]
    def sign(x,y):
        if U[x]==V[y]:return U[x]
        i,j=x//T,y//T
        phi=(seed*(i+1)+13*(j+3)+11*i*j+7*j*j)%(2*b)
        return wave((x if U[x]>0 else y)+phi,b)
    bits=[[sign(x,y) for x in range(A)] for y in range(A)]
    assert sum(map(sum,bits))==0
    Q=(d+3*n)*a
    rho=d-n
    def cutoff(x,T,w):return min(w,x,T-x)
    def run(u,v,rows):
        # Scaled energies have multiplier 3*n*Q^2; ideal exact target (3d+n)/(d+3n).
        ideal=energy=count_bad=mx=my=0
        prev_top=[0]*A
        cumV=0
        cumS=[0]*A
        for y in range(A):
            left=Q
            if y%T==0:assert not any(cumS)
            for x in range(A):
                mixed=(u[x]<0 and v[y]>0)
                s=rows[y][x]
                assert not mixed or s==rows[y][(x//T)*T]
                m=(2*(a//b) if mixed else 0)
                c0,c1=[cutoff(xx,A,a) for xx in (x,x+1)]
                g0,g1=[cutoff(xx,T,b) for xx in (x%T,x%T+1)]
                p0=Q+rho*(v[y]*c0+m*s*g0)
                p1=Q+rho*(v[y]*c1+m*s*g1)
                q0=-rho*((c1-c0)*cumV+m*(g1-g0)*cumS[x])
                if mixed:cumS[x]+=s
                q1=-rho*((c1-c0)*(cumV+v[y])+m*(g1-g0)*cumS[x])
                assert p0==left and q0==prev_top[x] and p1-p0+q1-q0==0
                left,prev_top[x]=p1,q1
                assert max(p0*p0,p1*p1)+max(q0*q0,q1*q1)<=25*Q*Q
                assert abs(cumS[x])<=b
                target=Q+rho*(a*v[y]+m*b*s)
                if c0!=c1 or (mixed and g0!=g1):count_bad+=1
                else:assert p0==p1==target and q0==q1==0
                mx+=p0+p1
                my+=q0+q1
                wt=n if s>0 else d
                ideal+=3*wt*target*target
                energy+=wt*(p0*p0+p0*p1+p1*p1+q0*q0+q0*q1+q1*q1)
            assert left==Q
            cumV+=v[y]
            assert abs(cumV)<=a
        assert cumV==0 and not any(cumS) and not any(prev_top)
        assert mx==2*Q*A*A and my==0
        norm=3*n*Q*Q*A*A
        assert ideal*(d+3*n)==norm*(3*d+n)
        assert count_bad*M<=2*A*A
        assert energy<=ideal+3*d*Q*Q*25*count_bad
        return energy,norm
    a1=run(U,V,bits)
    a2=run(V,U,list(zip(*bits)))
    return A,A*A*2,a1,a2


def flux_suite():
    cases=[(1,16,1,1,4,(0,30),7),(2,32,1,1,10**6,(60,4),3),
           (2,16,2,1,9,(8,24),5),(3,24,2,8,9,(12,36),4),
           (2,24,3,97,101,(12,0),9),(3,48,1,3,5,(12,90),19)]
    total=0
    for case in cases:
        A,c,x,y=independent_flux(*case)
        total+=c
        print("flux side",A,"eta",F(case[3],case[4]),
              "exact mean resistance-energy x,y:",F(*x),F(*y))
    print("direct face tests:",total,"pixel-directions PASS")


def local_laws():
    # Push forward coarse trajectories, then convolve the independent per-cell
    # word laws. Unlike direct phase enumeration, multiplicities are retained.
    a,b,M=64,2,1
    T=2*M*b
    @lru_cache(None)
    def coarse(axis):
        return Counter(tuple(wave(i+r,a) for i in axis) for r in range(0,2*a,T))
    @lru_cache(None)
    def stripes(axis):
        return Counter(sum((wave(x+r,b)>0)<<j for j,x in axis)
                       for r in range(2*b))
    def one(pts):
        q=len(pts)
        keys=defaultdict(list)
        for j,(x,y) in enumerate(pts):keys[(x//T,y//T)].append(j)
        h=Counter()
        for u,cu in coarse(tuple(x for x,y in pts)).items():
            for v,cv in coarse(tuple(y for x,y in pts)).items():
                cur={0:cu*cv}
                for ids in keys.values():
                    j=ids[0]
                    assert all((u[i],v[i])==(u[j],v[j]) for i in ids)
                    if u[j]==v[j]:
                        W={sum(1<<i for i in ids) if u[j]>0 else 0:2*b}
                    else:
                        W=stripes(tuple((i,pts[i][int(u[j]<0)]) for i in ids))
                    cur={mask|w:c*d for mask,c in cur.items() for w,d in W.items()}
                h.update(cur)
        norm=(2*a//T)**2*(2*b)**len(keys)
        assert sum(h.values())==norm
        tv=F(sum(abs(h[j]-h[(1<<q)-1-j]) for j in range(1<<q)),2*norm)
        distances=[max(abs(x-u),abs(y-v)) for (x,y),(u,v) in combinations(pts,2)]
        C=sum(min(a,2*(d+T)) for d in distances if d<2*M*a)
        B=sum(min(b,d) for d in distances if d<T)
        assert tv<=2*F(C,a) and tv<=2*F(B,b)
        return tv
    grid=list(product((0,1,4,64),repeat=2))
    laws=Counter(one(h) for h in combinations(grid,3))
    assert laws[0]>0 and max(laws)>0
    assert one(((0,0),(2,0),(64,0)))==F(1,2)
    assert one(((0,0),(2,0),(1,0)))==0
    assert one(((0,0),(64,0),(0,64)))==0
    for h in [((0,0),(0,0),(2,0),(64,0)),((1,0),(2,0),(4,0),(6,0)),
              ((0,0),(1,0),(4,4),(7,7),(64,3),(69,1))]:
        one(h)
    print("local coarse/fine laws: 560 triples + 6 directed controls; TV histogram",sorted(laws.items()))

def orbit_control(L, seam):
    # At integer centre 0 or seam (-1/2,-1/2), C4 orbits have sizes 1,2,4.
    G=list(product(range(L),repeat=2))
    orbid={}
    special=set()
    orbit=[]
    diff=Counter()
    for h in G:
        a,b=h
        orb={h}
        for _ in range(3):
            a,b=(-b-seam)%L,a
            orb.add((a,b))
            diff[(a-h[0])%L,(b-h[1])%L]+=1
        if h in orbid or h in special:continue
        if len(orb)<4:special.update(orb)
        else:
            for z in orb:orbid[z]=len(orbit)
            orbit.append(orb)
    assert max(diff.values())<=8
    assert len(special)==(0 if seam else 4)
    # A balanced scaffold used only to test the orbit channel, not conductivity.
    assert len(orbit)%2==0
    high=set().union(*orbit[::2])
    if not seam:high.update({(0,L//2),(L//2,0)})
    assert len(high)*2==L*L
    if L<=6:
        for m in range(1<<len(orbit)):
            y=high.copy()
            for i,O in enumerate(orbit):
                if m>>i & 1:y^=O
            surplus=len(y)-len(high)
            assert surplus%4==0
            repaired=y.copy()
            for O in orbit:
                if len(repaired)==len(high):break
                if (O<=repaired)==(surplus>0):repaired^=O
            assert len(repaired)==len(high) and len(repaired^y)==abs(surplus)
            assert (repaired^y).isdisjoint(special)
    # Independent exposure p=1/4. Denominator 4^q for both channels.
    @lru_cache(None)
    def flips(q,masks):
        hist={0:4**(q-len(masks))}
        for m in masks:
            hist={w^z:c*d for w,c in hist.items() for z,d in ((0,3),(m,1))}
        assert sum(hist.values())==4**q
        return hist
    def tv(a,b):return sum(abs(x-y) for x,y in zip(a,b))//2
    def probe(H):
        q=len(H)
        ideal=flips(q,tuple(1<<i for i in range(q)))
        h=[0]*(1<<q); ind=h.copy(); act=h.copy()
        nbad=0
        for x,y in G:
            pts=[((x+i)%L,(y+j)%L) for i,j in H]
            word=sum((pt in high)<<j for j,pt in enumerate(pts))
            h[word]+=4**q
            masks=defaultdict(int)
            for i,pt in enumerate(pts):
                if pt in orbid:masks[orbid[pt]]|=1<<i
            nbad+=len(masks)!=q
            for w,c in ideal.items():ind[word^w]+=c
            for w,c in flips(q,tuple(masks.values())).items():act[word^w]+=c
        assert nbad <= q*len(special)+8*comb(q,2)
        assert sum(act)==sum(h)==sum(ind)==L*L*4**q
        assert min(act)>=L*L-nbad
        assert tv(act,ind)<=nbad*4**q
        assert tv(ind,ind[::-1])<=tv(h,h[::-1])
        assert tv(act,act[::-1])<=tv(h,h[::-1])+2*nbad*4**q
        return nbad
    probes=[((0,0),)+pts for k in (1,2,3) for pts in combinations(G[1:],k-1)]
    probes.extend([tuple(G[:4]),tuple(G[:6])])
    collisions=[probe(h) for h in probes]
    assert any(x>0 for x in collisions) and any(x<L*L for x in collisions)
    print("orbit-channel L",L,"seam",seam,":",len(probes),
          "sets; exceptional translation counts",min(collisions),max(collisions))


def exhaustive_checker(L):
    # For every LxL map, all anchors test internal and outgoing edges;
    # averaging all anchors is averaging offsets on the common supercell.
    assert L in (3,4)
    full=(1<<(L*L))-1
    left=sum(1<<(i*L) for i in range(L))
    def X(v):return ((v&~left)>>1)|((v&left)<<(L-1))
    def Y(v):return (v>>L)|((v&((1<<L)-1))<<(L*(L-1)))
    ngood=0
    for v in range(full+1):
        sx=full^(v^X(v))
        sy=full^(v^Y(v))
        # Right/top edge pairs are marked only when BOTH are same-colour.
        bad=sx|Y(sx)|sy|X(sy)|(X(sx)&Y(X(sx)))|(Y(sy)&X(Y(sy)))
        g=full^bad
        assert bad.bit_count()<=2*(sx.bit_count()+sy.bit_count())
        assert not (g&X(X(g))&(v^X(X(v))))
        assert not (g&Y(Y(g))&(v^Y(Y(v))))
        ngood+=bool(g)
    print("checker exhaustive L",L,":",full+1,"maps;",ngood,"with a good anchor")


if __name__=="__main__":
    math_constants()
    existence()
    finite_counterexample()
    select_even()
    flux_suite()
    local_laws()
    for L,seam in ((4,1),(6,0),(8,1)):orbit_control(L,seam)
    for L in (3,4):exhaustive_checker(L)
    print("PASS: independent controls. Finite tests are not a universal proof.")

