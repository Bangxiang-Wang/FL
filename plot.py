import argparse, csv, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFENCES=["FedAvg","FLTrust","Krum"]
COLORS={"FedAvg":"#d62728","FLTrust":"#1f77b4","Krum":"#2ca02c"}

def get_args():
    p=argparse.ArgumentParser()
    p.add_argument("--dir",default="results")
    p.add_argument("--last",type=int,default=10)
    p.add_argument("--conv-frac",type=int,default=70,
                   help="malicious %% to use for the convergence plot (Comparison 2)")
    return p.parse_args()

def read_wide(path):
    with open(path) as f:
        r=csv.reader(f); header=next(r)
        fracs=[int(h.replace("mal","")) for h in header[1:]]
        data={fr:[] for fr in fracs}
        for row in r:
            for fr,v in zip(fracs,row[1:]): data[fr].append(float(v))
    return fracs,{fr:np.array(v) for fr,v in data.items()}

def load_all(dirn):
    """Return {attack: {defence: (fracs, {frac:curve})}}"""
    out={}
    for path in glob.glob(os.path.join(dirn,"*.csv")):
        base=os.path.basename(path)[:-4]
        if base.startswith("SUMMARY"): continue
        d=next((x for x in DEFENCES if base.startswith(x)),None)
        if d is None: continue
        attack=base[len(d)+1:]
        out.setdefault(attack,{})[d]=read_wide(path)
    return out

def comparison1_robustness(all_data,N,dirn):
    for attack,defmap in all_data.items():
        plt.figure(figsize=(7.5,5))
        for d in DEFENCES:
            if d not in defmap: continue
            fracs,curves=defmap[d]
            xs=sorted(fracs)
            means=[curves[fr][-N:].mean() for fr in xs]
            stds =[curves[fr][-N:].std()  for fr in xs]
            means=np.array(means); stds=np.array(stds)
            plt.plot(xs,means,marker="o",label=d,color=COLORS[d])
            plt.fill_between(xs,means-stds,means+stds,alpha=0.15,color=COLORS[d])
        plt.title(f"Robustness vs malicious fraction — {attack}\n(mean±std of last {N} rounds)")
        plt.xlabel("Malicious clients (%)"); plt.ylabel("Test accuracy")
        plt.ylim(-0.03,1.03); plt.grid(alpha=.3); plt.legend()
        plt.tight_layout()
        fn=os.path.join(dirn,f"robustness_{attack}.png")
        plt.savefig(fn,dpi=130); plt.close(); print("saved",fn)

def comparison2_convergence(all_data,frac_pct,dirn):
    for attack,defmap in all_data.items():
        plt.figure(figsize=(8,5))
        plotted=False
        for d in DEFENCES:
            if d not in defmap: continue
            fracs,curves=defmap[d]
            if frac_pct not in fracs: continue
            c=curves[frac_pct]
            plt.plot(range(1,len(c)+1),c,label=d,color=COLORS[d],linewidth=1.6)
            plotted=True
        if not plotted: plt.close(); continue
        plt.title(f"Convergence at {frac_pct}% malicious — {attack}")
        plt.xlabel("Round"); plt.ylabel("Test accuracy")
        plt.ylim(-0.03,1.03); plt.grid(alpha=.3); plt.legend()
        plt.tight_layout()
        fn=os.path.join(dirn,f"convergence_{attack}_mal{frac_pct}.png")
        plt.savefig(fn,dpi=130); plt.close(); print("saved",fn)

def comparison3_stability(all_data,N,dirn):
    for attack,defmap in all_data.items():
        # gather fracs
        any_d=next(iter(defmap)); fracs=sorted(defmap[any_d][0])
        x=np.arange(len(fracs)); w=0.25
        plt.figure(figsize=(8.5,5))
        for i,d in enumerate([dd for dd in DEFENCES if dd in defmap]):
            _,curves=defmap[d]
            stds=[curves[fr][-N:].std() for fr in fracs]
            plt.bar(x+(i-1)*w,stds,width=w,label=d,color=COLORS[d])
        plt.xticks(x,[f"{fr}%" for fr in fracs])
        plt.title(f"Instability (std of last {N} rounds) — {attack}\nhigher = more oscillation / collapse")
        plt.xlabel("Malicious clients (%)"); plt.ylabel("Std of accuracy")
        plt.grid(alpha=.3,axis="y"); plt.legend()
        plt.tight_layout()
        fn=os.path.join(dirn,f"stability_{attack}.png")
        plt.savefig(fn,dpi=130); plt.close(); print("saved",fn)

def main():
    a=get_args()
    all_data=load_all(a.dir)
    if not all_data:
        print(f"No experiment CSVs found in ./{a.dir}"); return
    print("Attacks found:",list(all_data.keys()))
    comparison1_robustness(all_data,a.last,a.dir)
    comparison2_convergence(all_data,a.conv_frac,a.dir)
    comparison3_stability(all_data,a.last,a.dir)
    print("\nAll figures written to ./%s"%a.dir)

if __name__=="__main__":
    main()
