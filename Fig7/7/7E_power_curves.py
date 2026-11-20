#!/usr/bin/env python3
"""Independent Figure 7E script; reconstructed from recovered historical results."""
from fig7_common import *

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=DATA_DIR)
    ap.add_argument('--out-dir',type=Path,default=RES_DIR/'7E')
    args=ap.parse_args();data=args.data_dir;out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    c=compute_C(data)
    e=compute_E(compute_D(c))
    old=pd.read_csv(data/'7E_021.csv')
    match=e[e.Age=='9 mo'].merge(old,on=['Rescue_fraction','Animals_per_group','Endpoint'],suffixes=('_new','_old'),validate='one_to_one')
    valid=match.Power_old.notna()
    np.testing.assert_allclose(match.loc[valid,'Power_new'],match.loc[valid,'Power_old'],atol=1e-12,rtol=0)
    e.to_csv(out/'Figure7E_recomputed.csv',index=False)
    plot_E(e,out)
    print('Figure 7E saved:',out)
if __name__=='__main__':main()
