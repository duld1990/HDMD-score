#!/usr/bin/env python3
"""Independent Figure 7D script; reconstructed from recovered historical results."""
from fig7_common import *

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=DATA_DIR)
    ap.add_argument('--out-dir',type=Path,default=RES_DIR/'7D')
    args=ap.parse_args();data=args.data_dir;out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    c=compute_C(data)
    d=compute_D(c)
    old=pd.read_csv(data/'7D_020.csv')
    np.testing.assert_array_equal(d.Estimated_n_per_group_80pct_power,old.Estimated_n_per_group_80pct_power)
    d.to_csv(out/'Figure7D_recomputed.csv',index=False)
    plot_D(d,out)
    print('Figure 7D saved:',out)
if __name__=='__main__':main()
