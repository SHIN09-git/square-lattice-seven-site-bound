"""Independent finite checks for the low-TV dyadic lemma. Python 3.10+.
Each nonnegative inversion-symmetric multiset on XYZ with fixed prefix P is
parametrised by matrices on (X,S(Z)) for each fixed Y. For Y=0,3 the matrices
are symmetric; for Y=1,2 they are transposes. All residual prefix cancellations
(add equal masses to both signs) up to budget 6 are enumerated. Positive and
negative supports must be disjoint. Equal outer marginals and the four required
triples are then checked pointwise. No external code, files or network.
"""
from itertools import product,combinations_with_replacement
from collections import defaultdict,Counter
from functools import lru_cache
import itertools as it
if not __debug__:raise RuntimeError("enable assertions")
q=range(4)
P=list(product(q, repeat=2)); H=list(product(q,repeat=3))
S=(0,2,1,3)
def word(a,b,c):
 return (a & 1, b & 1, c & 1, a>>1,b>>1,c>>1)
def row4(a,b):
 return (a&1,b&1,a>>1,b>>1)
@lru_cache(None)
def matrices(R,C,symm):
 if sum(R)!=sum(C):return ()
 I=tuple(i for i,v in enumerate(R) for _ in range(v))
 J=tuple(i for i,v in enumerate(C) for _ in range(v))
 out=set()
 for p in set(it.permutations(J)):
  z=tuple(sorted(zip(I,p)))
  if symm and z!=tuple(sorted(zip(p,I))):continue
  out.add(z)
 return tuple(out)
@lru_cache(None)
def full(P):
 c0,c1,c2,c3=[tuple(P[4*i+j] for i in q) for j in q]
 if sum(c1)!=sum(c2):return ()
 out=[]
 for A,B,C in product(matrices(c0,c0,True),matrices(c1,c2,False),matrices(c3,c3,True)):
  h=tuple((i,0,S[j]) for i,j in A)+tuple((i,3,S[j]) for i,j in C)+tuple((i,1,S[j]) for i,j in B)+tuple((j,2,S[i]) for i,j in B)
  out.append(tuple(word(*x) for x in h))
 return out

def quad(a,b):
 # positions bottom0,bottom1,top0,top1; missing bottom0 gives d(0,h,k).
 D=(a,b,b,a)
 m=sum(t!=0 for t in D)//2-sum(t<0 for t in D)
 vals=[]
 for p in P:
  w=row4(*p)
  vals.append((-1)**sum(w)*(m-sum(t for t,z in zip(D,w) if not z)))
 return vals


def endpair(s):
 return tuple(sorted((z[0],z[3],z[2],z[5]) for z in s))
def triple(s):
 return tuple(sum(z[a]*z[a+2]*z[b] for z in s) for a in (0,3) for b in (1,4))
def verify(a,b):
 D=quad(a,b)
 n=sum(abs(x) for x in D)//2
 counts=Counter()
 for r in range(7-n):
  for incr in combinations_with_replacement(range(16),r):
   inc=Counter(incr)
   PP=tuple(max(x,0)+inc[i] for i,x in enumerate(D))
   NN=tuple(max(-x,0)+inc[i] for i,x in enumerate(D))
   ps=full(PP);ns=full(NN)
   for pos,neg in product(ps,ns):
    if set(pos)&set(neg):continue
    counts['prefix']+=1
    if endpair(pos)!=endpair(neg):continue
    counts['exact outer pair']+=1
    if triple(pos)!=triple(neg):continue
    counts['all']+=1
 assert bool(counts['all'])==(a==b)
 print("A,B",a,b,"prefix",counts["prefix"],"outer",counts["exact outer pair"],"pass",counts["all"])
for a,b in product((-1,0,1),repeat=2):
 if a or b:verify(a,b)

# Check all four-bit TV medians separately; the all-high count w has |w|<=6.
for a,b in product((-1,0,1),repeat=2):
 ds=(a,b,b,a)
 def volume(w):
  return sum(abs(w-sum(d*i for i,d in zip(mask,ds))) for mask in product((0,1),repeat=4))//2
 assert [w for w in range(-6,7) if volume(w)<=6]==[a+b]
 v=sum(bool(t) for t in ds)
 assert (volume(a+b),volume(a+b+1))=={0:(0,8),2:(4,8),4:(6,9)}[v]
# Check every possible one-bit extension on a saturated cell.
Q=range(4)
options=set()
for s in product((0,1),repeat=4):
 for t in product((0,1),repeat=4):
  for a in (0,1,2):
   for b in (0,1,2):
    if a+sum(s)-sum(t)-b:continue
    if any(a+s[i]-sum(t)+t[i] for i in Q):continue
    M=tuple(tuple(t[j]-s[i] if i!=j else 0 for j in Q) for i in Q)
    assert all(M[i][j]==M[j][i] for i,j in product(Q,repeat=2))
    if M[0][1]==-1:
     assert all(M[0][j]<=0 for j in (2,3))
     if M[0][2]==M[0][3]==0:assert M[2][3]==1
     options.add((M[0][2],M[0][3],M[2][3]))
print("Saturated extensions, opposite basal triangle:",sorted(options))
assert (0,0,1) in options
print("PASS: exact finite controls, not a search over large maps.")

