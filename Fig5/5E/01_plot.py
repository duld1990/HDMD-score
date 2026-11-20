#!/usr/bin/env python3
"""Reconstruct Figure 5E for all three ages from deposited duration features.
Matches 5D's bin-level IQR filtering and two-sided Mann–Whitney test.
This is a reconstruction, not recovery of the original plotting script.
Bins are repeated observations within mice; p-values are not mouse-level tests.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'figures/Fig5/5E'
AGES = ['6mo', '9mo', '12mo']
SYLLABLES = [27, 41, 30]

def main():
    source = ROOT / 'code/FigS3/bin/res/feat_15min.csv'
    df = pd.read_csv(source)
    OUT.mkdir(parents=True, exist_ok=True)
    records, statistics = [], []
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    for ax, syllable in zip(axes, SYLLABLES):
        col = f'syllable_mean_duration_{syllable}'
        if col not in df:
            raise ValueError(f'Missing deposited feature: {col}')
        for index, age in enumerate(AGES):
            values = {}
            for offset, group, color in [(-.18, 'WT', '#5F86B5'), (.18, 'HD', '#8E63CE')]:
                sub = df.loc[(df.age == age) & (df.group == group), ['name', 'merged_bin_idx', col]].copy()
                sub = sub.rename(columns={col: 'mean_duration'})
                sub['mean_duration'] = pd.to_numeric(sub.mean_duration, errors='coerce')
                q1, q3 = sub.mean_duration.quantile([.25, .75])
                sub['excluded'] = sub.mean_duration.isna() | (sub.mean_duration < q1 - 1.5*(q3-q1)) | (sub.mean_duration > q3 + 1.5*(q3-q1))
                sub['age'], sub['group'], sub['syllable'] = age, group, syllable
                records.append(sub)
                clean = sub.loc[~sub.excluded]
                values[group] = clean
                if len(clean):
                    box = ax.boxplot(clean.mean_duration, positions=[index+offset], widths=.3, patch_artist=True, showfliers=False)
                    box['boxes'][0].set_facecolor(color)
            wt, hd = values['WT'], values['HD']
            statistics.append(dict(syllable=syllable, age=age, n_WT_bins=len(wt), n_HD_bins=len(hd), n_WT_mice=wt.name.nunique(), n_HD_mice=hd.name.nunique(), p_mannwhitney_bin_level=mannwhitneyu(wt.mean_duration, hd.mean_duration, alternative='two-sided').pvalue if len(wt) and len(hd) else np.nan))
        ax.set_xticks(range(3), AGES)
        ax.set_title(f'Syllable {syllable}')
        ax.set_ylabel('Mean duration (deposited units)')
    axes[0].legend(handles=[Patch(facecolor='#5F86B5', label='WT'), Patch(facecolor='#8E63CE', label='HD')], frameon=False)
    fig.savefig(OUT/'5E.pdf')
    fig.savefig(OUT/'5E.png', dpi=300)
    plt.close(fig)
    pd.concat(records, ignore_index=True).to_csv(OUT/'duration_bins_with_exclusion.csv', index=False)
    pd.DataFrame(statistics).to_csv(OUT/'duration_statistics.csv', index=False)
    print('Saved Figure 5E reconstruction; statistical unit is the 15-minute bin.')

if __name__ == '__main__':
    main()
