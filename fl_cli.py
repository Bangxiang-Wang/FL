
import argparse, os, csv, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_args():
    p=argparse.ArgumentParser()
    p.add_argument("--defence",choices=["FedAvg","FLTrust","Krum"],default="FedAvg")
    p.add_argument("--attack",choices=["none","label_flip","model_poison"],default="none")
    p.add_argument("--mal",type=float,default=0.0)
    p.add_argument("--compare",action="store_true")
    p.add_argument("--defences",nargs="+",default=["FedAvg","FLTrust"],
                   help="which schemes to compare in --compare mode, e.g. FedAvg FLTrust Krum")
    p.add_argument("--fracs",type=float,nargs="+",default=[0.0,0.1,0.3,0.5])
    p.add_argument("--rounds",type=int,default=30)
    p.add_argument("--clients",type=int,default=30)
    p.add_argument("--per-round",type=int,default=10)
    p.add_argument("--local-epochs",type=int,default=2)
    p.add_argument("--lr",type=float,default=0.05)
    p.add_argument("--bs",type=int,default=64)
    p.add_argument("--root-size",type=int,default=200)
    p.add_argument("--poison-scale",type=float,default=10.0)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--synthetic",action="store_true")
    return p.parse_args()

args=get_args()
DEVICE=torch.device("cpu") if args.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

class SmallCNN(nn.Module):
    def __init__(self,num_classes=10):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,3,padding=1); self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.fc1=nn.Linear(32*7*7,64); self.fc2=nn.Linear(64,num_classes)
    def forward(self,x):
        x=F.max_pool2d(F.relu(self.conv1(x)),2); x=F.max_pool2d(F.relu(self.conv2(x)),2)
        x=x.flatten(1); x=F.relu(self.fc1(x)); return self.fc2(x)


def load_tensors():
    if args.synthetic:
        def make(n):
            X=torch.randn(n,1,28,28); y=torch.randint(0,10,(n,))
            for c in range(10): X[y==c]+=(c-4.5)*0.30
            return X,y
        return make(6000)+make(1200)
    import torchvision, torchvision.transforms as T
    tf=T.Compose([T.ToTensor(),T.Normalize((0.1307,),(0.3081,))])
    tr=torchvision.datasets.MNIST("./data",True,download=True,transform=tf)
    te=torchvision.datasets.MNIST("./data",False,download=True,transform=tf)
    def stack(ds):
        X=torch.stack([ds[i][0] for i in range(len(ds))])
        y=torch.tensor([ds[i][1] for i in range(len(ds))])
        return X,y
    Xtr,ytr=stack(tr); Xte,yte=stack(te)
    return Xtr,ytr,Xte,yte

def split_iid(n,k):
    idx=np.random.permutation(n); return [idx[i::k] for i in range(k)]

def get_flat(m): return torch.cat([p.data.view(-1) for p in m.parameters()])
def set_flat(m,f):
    i=0
    for p in m.parameters():
        nn_=p.numel(); p.data.copy_(f[i:i+nn_].view_as(p)); i+=nn_

_worker=None
def worker():
    global _worker
    if _worker is None: _worker=SmallCNN().to(DEVICE)
    return _worker

def local_train(gflat, Xc, yc, malicious=False, attack="none"):
    """Train on client's on-device tensors Xc,yc. Returns update (delta)."""
    m=worker(); set_flat(m,gflat)
    opt=torch.optim.SGD(m.parameters(),lr=args.lr)
    n=Xc.size(0); m.train()
    for _ in range(args.local_epochs):
        perm=torch.randperm(n,device=Xc.device)
        for i in range(0,n,args.bs):
            b=perm[i:i+args.bs]; xb=Xc[b]; yb=yc[b]
            if malicious and attack=="label_flip": yb=9-yb
            opt.zero_grad(); F.cross_entropy(m(xb),yb).backward(); opt.step()
    delta=get_flat(m)-gflat
    if malicious and attack=="model_poison": delta=-args.poison_scale*delta
    return delta

def server_update(gflat,Xr,yr): return local_train(gflat,Xr,yr,False,"none")

def agg_fedavg(ups,srv=None): return torch.stack(ups).mean(0)
def agg_fltrust(ups,srv):
    g0=srv; g0n=g0.norm()+1e-10; ws=torch.zeros_like(g0); tt=0.0
    for g in ups:
        cos=torch.dot(g,g0)/(g.norm()*g0n+1e-10); ts=F.relu(cos).item()
        if ts>0: ws+=ts*(g0n/(g.norm()+1e-10))*g; tt+=ts
    return ws/tt if tt>0 else torch.zeros_like(g0)
def agg_krum(ups, srv=None, n_byz=None):


    n = len(ups)
 
    f = n_byz if n_byz is not None else max(1, n // 5)
    k = n - f - 2
    if k < 1:                      
        k = 1
    U = torch.stack(ups)           # (n, d)
    # pairwise squared distances
    dists = torch.cdist(U, U) ** 2 # (n, n)
    scores = []
    for i in range(n):
        d = dists[i]
        nearest = torch.sort(d).values[1:k+1]  
        scores.append(nearest.sum().item())
    winner = int(np.argmin(scores))
    return ups[winner]

AGG={"FedAvg":agg_fedavg,"FLTrust":agg_fltrust,"Krum":agg_krum}

@torch.no_grad()
def evaluate(gflat,Xte,yte):
    m=worker(); set_flat(m,gflat); m.eval()
    n=Xte.size(0); c=0; ls=0.0
    for i in range(0,n,512):
        xb=Xte[i:i+512]; yb=yte[i:i+512]; out=m(xb)
        ls+=F.cross_entropy(out,yb,reduction="sum").item()
        c+=(out.argmax(1)==yb).sum().item()
    return c/n, ls/n

def run_fl(defence,attack,mal_frac,data,tag=""):
    Xtr,ytr,Xte,yte=data
    set_seed(args.seed)
    parts=split_iid(Xtr.size(0),args.clients)
    client_X=[Xtr[p] for p in parts]; client_y=[ytr[p] for p in parts]
    ridx=np.random.permutation(Xtr.size(0))[:args.root_size]
    Xr,yr=Xtr[ridx],ytr[ridx]
    n_mal=int(round(mal_frac*args.clients)); mal=set(random.sample(range(args.clients),n_mal))
    gflat=get_flat(SmallCNN().to(DEVICE)); fn=AGG[defence]; rows=[]
    print(f"\n[{defence} | attack={attack} | mal={mal_frac:.0%} | {n_mal}/{args.clients} bad]")
    print(f"  device={DEVICE}  rounds={args.rounds}  clients/round={args.per_round}")
    print("  "+"-"*46)
    t_start=time.time()
    for rnd in range(1,args.rounds+1):
        t0=time.time()
        sel=random.sample(range(args.clients),args.per_round)
        ups=[local_train(gflat,client_X[c],client_y[c],c in mal,attack) for c in sel]
        srv=server_update(gflat,Xr,yr) if defence=="FLTrust" else None
        if defence=="Krum":
            n_byz_round=sum(1 for c in sel if c in mal)   # actual # malicious this round
            gflat=gflat+fn(ups,srv,n_byz_round)
        else:
            gflat=gflat+fn(ups,srv)
        acc,loss=evaluate(gflat,Xte,yte); dt=time.time()-t0
        print(f"  round {rnd:2d}/{args.rounds}   acc={acc:.4f}   loss={loss:.4f}   ({dt:.2f}s)")
        rows.append((rnd,acc,loss,round(dt,3)))
    print(f"  DONE  final acc={rows[-1][1]:.4f}   total {time.time()-t_start:.1f}s")
    return [r[1] for r in rows]   # list of per-round accuracy

def main():
    print(f"=== FL experiment | device={DEVICE} | synthetic={args.synthetic} ===")
    print("Loading data onto device ...")
    data=load_tensors()
    Xtr,ytr,Xte,yte=data
    data=(Xtr.to(DEVICE),ytr.to(DEVICE),Xte.to(DEVICE),yte.to(DEVICE))
    print(f"  train={Xtr.size(0)}  test={Xte.size(0)}  (all on {DEVICE})")
    if args.compare:
        defs=args.defences
        print(f"COMPARE: {' vs '.join(defs)} | attack={args.attack} | fracs={args.fracs}")
        os.makedirs("results",exist_ok=True)
        curves={}                       # (defence, frac) -> per-round accuracy list
        for d in defs:
            for f in args.fracs:
                curves[(d,f)]=run_fl(d,args.attack,f,data)

       
        for d in defs:
            fname=f"results/{d}_{args.attack}.csv"
            with open(fname,"w",newline="") as fh:
                w=csv.writer(fh)
                header=["round"]+[f"mal{int(fr*100)}" for fr in args.fracs]
                w.writerow(header)
                for r in range(args.rounds):
                    row=[r+1]+[f"{curves[(d,fr)][r]:.4f}" for fr in args.fracs]
                    w.writerow(row)
            print(f"saved -> {fname}")

        
        print("\n=============== SUMMARY (final accuracy) ===============")
        header=f"{'frac':>6} | " + " | ".join(f"{d:>8}" for d in defs)
        print(header)
        for f in args.fracs:
            row=f"{f:>5.0%} | " + " | ".join(f"{curves[(d,f)][-1]:>8.4f}" for d in defs)
            print(row)
    else:
        run_fl(args.defence,args.attack,args.mal,data)

if __name__=="__main__":
    main()
