"""Geometry for the native T33 atlas. Lengths are in ångströms."""
import json
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import CubicSpline
from skimage.measure._marching_cubes_lewiner import marching_cubes
from structures import coordinates

AA = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),"ARNDCQEGHILKMFPSTWYV"))
GROUPS = {"A":0,"B":1,"X":2}


def unit(a):
    return a / np.maximum(1e-9,np.linalg.norm(a,axis=-1,keepdims=True))


def vertices(p,n,g,ao=1,detail=0):
    a=np.empty((len(p),9),dtype=np.float32)
    a[:,:3]=p
    a[:,3:6]=n
    a[:,6]=g
    a[:,7]=ao
    a[:,8]=detail
    return a


def protein_surface(atoms,g):
    p=atoms[:,:3]
    step=1.12
    origin=np.floor((p.min(0)-7)/step)*step
    bins=np.rint((p-origin)/step).astype(int)
    grid=np.zeros(tuple(bins.max(0)+8),np.float32)
    np.add.at(grid,tuple(bins.T),1.0)
    density=gaussian_filter(grid,1.52/step)
    v,f,n,_=marching_cubes(density,level=.052,spacing=(step,)*3,allow_degenerate=False)
    broad=gaussian_filter(density,3.7/step)
    crowd=map_coordinates(broad,((v+n*2.5)/step).T,order=1,mode="constant")
    ao=np.clip(.99-2.7*crowd,.68,1)
    data=vertices(v+origin,n,g,ao)
    return np.ascontiguousarray(data[f.reshape(-1)])


def ribbon_part(rs,g):
    ca=np.array([r["ca"] for r in rs])
    if len(ca)<3:
        return None
    idx=np.arange(len(ca))
    at=lambda delta:ca[np.clip(idx+delta,0,len(ca)-1)]
    j=np.clip(idx-1,0,max(len(ca)-5,0))
    d3=np.linalg.norm(ca[j]-ca[np.minimum(j+3,len(ca)-1)],axis=1)
    d4=np.linalg.norm(ca[j]-ca[np.minimum(j+4,len(ca)-1)],axis=1)
    helix=(d3<6.6)&(d4<7.6)&(d4>4.2)
    sheet=(~helix)&(np.linalg.norm(at(-1)-at(1),axis=1)>6)&(d3>8)
    knots=ca.copy()
    knots[sheet]=(.58*ca+.21*at(-1)+.21*at(1))[sheet]
    curve=CubicSpline(idx,knots,axis=0,bc_type="natural")
    tangent=unit(curve(idx,1))
    axes=np.array([r["atoms"].get("O",r["ca"])-r["atoms"].get("C",r["ca"]) for r in rs])
    axes[helix]=(at(2)-at(-2))[helix]
    axes-=np.sum(axes*tangent,axis=1)[:,None]*tangent
    for i in range(len(ca)):
        if np.linalg.norm(axes[i])<.01:
            axes[i]=np.cross(tangent[i],[0,1,0] if abs(tangent[i,1])<.9 else [1,0,0])
        if i and np.dot(axes[i],axes[i-1])<0:
            axes[i]*=-1
    axes=unit(axes)
    w=np.where(helix,1.45,np.where(sheet,1.25,.36))
    w[np.where(sheet[:-1]&~sheet[1:])[0]]=1.68
    t=np.linspace(0,len(ca)-1,(len(ca)-1)*4+1)
    u=unit(np.column_stack([np.interp(t,idx,axes[:,k]) for k in range(3)]))
    tan=unit(curve(t,1))
    u=unit(u-np.sum(u*tan,axis=1)[:,None]*tan)
    b=unit(np.cross(tan,u));width=np.interp(t,idx,w)
    thick=np.where(width>.65,.25,.33)
    ang=np.arange(8)*np.pi/4
    pos=curve(t)[:,None,:]+(u*width[:,None])[:,None,:]*np.cos(ang)[None,:,None]+(b*thick[:,None])[:,None,:]*np.sin(ang)[None,:,None]
    norm=unit((u/width[:,None])[:,None,:]*np.cos(ang)[None,:,None]+(b/thick[:,None])[:,None,:]*np.sin(ang)[None,:,None])
    base=np.arange((len(t)-1)*8).reshape(-1,8)
    nxt=np.roll(base,-1,axis=1)
    faces=np.stack([base,nxt,base+8,nxt,nxt+8,base+8],axis=-1).ravel()
    return vertices(pos.reshape(-1,3),norm.reshape(-1,3),g)[faces]


class Molecule:
    def __init__(self,raw):
        self.id=raw["id"];self.label=raw["label"];self.kind=raw["kind"]
        self.chains={};self.residues=[];self.by_id={};atoms=[];bonds=[];contact=[];self.ribbons=[]
        rng=np.random.default_rng(193)
        for chain in raw["chains"]:
            cid,group=chain["id"],chain["group"];g=GROUPS.get(group,2);rs=[]
            for index,name,entries in chain["residues"]:
                positions={a[0]:np.array(a[2:],float) for a in entries}
                if "CA" not in positions:continue
                res=dict(chain=cid,group=group,index=index,name=name,atoms=positions,ca=positions["CA"])
                rs.append(res);self.residues.append(res);self.by_id[(cid,str(index))]=res
                p=np.array([a[2:] for a in entries],np.float32)
                code=np.array([{"N":1,"O":2,"S":3}.get(a[1],0) for a in entries])
                atoms.append(vertices(p,rng.normal(size=p.shape),g,rng.random(len(p)),code))
                di=p[:,None,:]-p[None,:,:];sq=np.einsum('ijk,ijk->ij',di,di)
                ii,jj=np.where(np.triu((sq>.16)&(sq<np.where((code[:,None]==3)|(code[None,:]==3),4.3,3.5)),1))
                if len(ii):
                    ends=np.stack([p[ii],p[jj]],axis=1).reshape(-1,3)
                    bonds.append(vertices(ends,0,g))
                if len(rs)>1 and "N" in positions and "C" in rs[-2]["atoms"]:
                    c,n=rs[-2]["atoms"]["C"],positions["N"]
                    if np.linalg.norm(c-n)<1.8:bonds.append(vertices(np.array([c,n]),0,g))
            self.chains[cid]=(group,rs)
            breaks=np.where(np.linalg.norm(np.diff([r["ca"] for r in rs],axis=0),axis=1)>5.1)[0]+1
            for part in np.split(np.arange(len(rs)),breaks):
                verts=ribbon_part([rs[i] for i in part],g)
                if verts is not None:self.ribbons.append(verts)
        for a,i,b,j in raw.get("contacts",[]):
            ra,rb=self.by_id.get((a,str(i))),self.by_id.get((b,str(j)))
            if ra and rb:
                contact.extend([ra["atoms"].get("CB",ra["ca"]),rb["atoms"].get("CB",rb["ca"])])
        self.contact_count=len(contact)//2
        self.contact=vertices(np.array(contact),0,0) if contact else np.empty((0,9),np.float32)
        self.atoms=np.concatenate(atoms)
        self.ribbon=np.concatenate(self.ribbons) if self.ribbons else np.empty((0,9),np.float32)
        del self.ribbons
        self.bonds=np.concatenate(bonds) if bonds else np.empty((0,9),np.float32)
        self.ca=np.array([r["ca"] for r in self.residues]); self.cg=np.array([GROUPS.get(r["group"],2) for r in self.residues])
        self.center=(self.ca.max(0)+self.ca.min(0))*.5
        self.radius=np.linalg.norm(self.ca-self.center,axis=1).max()+2.5
        self.surface=np.concatenate([protein_surface(self.atoms[self.atoms[:,6]==g],g) for g in np.unique(self.atoms[:,6])])


@lru_cache(maxsize=3)
def load_model(project,spec_json,stamp):
    spec=json.loads(spec_json)
    return Molecule(json.loads(coordinates(project,spec)))
