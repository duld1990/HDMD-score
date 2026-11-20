#!/usr/bin/env python3
"""Independent Figure 7C script; reconstructed from recovered historical results."""
from fig7_common import *

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=DATA_DIR)
    ap.add_argument('--out-dir',type=Path,default=RES_DIR/'7C')
    args=ap.parse_args();data=args.data_dir;out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    c=compute_C(data)
    c.to_csv(out/'Figure7C_recomputed.csv',index=False)
    plot_C(c,out)
    print('Figure 7C saved:',out)
if __name__=='__main__':main()
