import argparse, csv, os, glob
import numpy as np

def get_args():
    p=argparse.ArgumentParser()
    p.add_argument("--dir",default="results")
    p.add_argument("--last",type=int,default=10,help="average over the last N rounds")
    return p.parse_args()

def read_wide_csv(path):
    """Return (frac_labels, dict frac_label -> np.array of per-round acc)."""
    with open(path) as f:
        r=csv.reader(f); header=next(r)
        fracs=header[1:]                   
        cols={fr:[] for fr in fracs}
        for row in r:
            for fr,val in zip(fracs, row[1:]):
                cols[fr].append(float(val))
    return fracs, {fr:np.array(v) for fr,v in cols.items()}

def frac_to_pct(label):   # 'mal30' -> '30%'
    return label.replace("mal","")+"%"

def main():
    args=get_args()
    files=sorted(glob.glob(os.path.join(args.dir,"*.csv")))
    if not files:
        print(f"No CSVs found in ./{args.dir}"); return

  
    by_attack={}
    for path in files:
        name=os.path.basename(path)[:-4]       
    
        if name.startswith("FedAvg"):   d="FedAvg"
        elif name.startswith("FLTrust"):d="FLTrust"
        elif name.startswith("Krum"):   d="Krum"
        else:                           d=name.split("_")[0]
        attack=name[len(d)+1:]
        by_attack.setdefault(attack,{})[d]=path

    N=args.last
    for attack, defmap in by_attack.items():
        print(f"\n{'='*78}")
        print(f" ATTACK: {attack}   (mean +/- std over LAST {N} rounds)")
        print(f"{'='*78}")
        
        any_file=next(iter(defmap.values()))
        fracs,_=read_wide_csv(any_file)
        defences=[d for d in ["FedAvg","FLTrust","Krum"] if d in defmap]

        # header
        colw=18
        print(f"{'frac':>6} | " + " | ".join(f"{d:^{colw}}" for d in defences))
        print("-"*(8+ (colw+3)*len(defences)))
        stats={}
        for d in defences:
            _,cols=read_wide_csv(defmap[d])
            stats[d]=cols
        for fr in fracs:
            cells=[]
            for d in defences:
                arr=stats[d][fr][-N:]
                m,s=arr.mean(),arr.std()
                cells.append(f"{m:.4f} +/- {s:.4f}")
            print(f"{frac_to_pct(fr):>6} | " + " | ".join(f"{c:^{colw}}" for c in cells))

   
    out=os.path.join(args.dir,f"SUMMARY_last{N}.csv")
    with open(out,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["attack","defence","malicious_frac","mean_acc","std_acc"])
        for attack,defmap in by_attack.items():
            for d,path in defmap.items():
                fracs,cols=read_wide_csv(path)
                for fr in fracs:
                    arr=cols[fr][-N:]
                    w.writerow([attack,d,frac_to_pct(fr),f"{arr.mean():.4f}",f"{arr.std():.4f}"])
    print(f"\nTidy summary written -> {out}")

if __name__=="__main__":
    main()
