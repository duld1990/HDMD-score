#!/usr/bin/env python3
"""Reconstruction from recovered July 26, 2026 results, not the lost original script.
C: recompute g from observed summaries; reuse recovered bootstrap intervals.
D/E: recompute equal-size two-sample, two-sided t-test power from HD SD.
Optional --raw CSV columns: Age, Endpoint, Group, Mouse_ID, Value.
Raw mode recomputes summaries and percentile bootstrap CIs with a new seed.
"""
from pathlib import Path
import argparse
import json
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t, nct, norm, mannwhitneyu
from scipy.special import nctdtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "HDMD_uhdrs"
RES_DIR = ROOT / "figures" / "Fig7" / "7" / "res"
AGES = ['6 mo', '9 mo', '12 mo']
ENDPOINTS = ['HDMD score', 'Distance traveled', 'Center dwell time']
COLORS = dict(zip(ENDPOINTS, ['#e979ef', '#aa90ff', '#7564ff']))

def hedges_g(nw, nh, mw, mh, sw, sh):
    df = nw + nh - 2
    pooled = np.sqrt(((nw - 1)*sw**2 + (nh - 1)*sh**2)/df)
    if np.any(np.asarray(pooled) <= 0):
        raise ValueError('Pooled SD must be positive.')
    return (1 - 3/(4*df - 1)) * (mh - mw)/pooled

def test_power(n, d, alpha=.05):
    """Two independent groups, equal n and SD; noncentral t, df=2n-2."""
    n = np.asarray(n, dtype=float)
    if np.any(n < 2) or d < 0:
        raise ValueError('n >= 2 and d >= 0 required.')
    df = 2*n - 2
    crit = t.ppf(1-alpha/2, df)
    nc = d*np.sqrt(n/2)
    # SciPy's nct can return NaN at extreme noncentrality. Above 38,
    # rejection probability rounds to 1 at double precision in this setting.
    safe_nc = np.minimum(nc, 38.)
    upper = nct.sf(crit, df, safe_nc)
    lower = nct.cdf(-crit, df, safe_nc)
    upper = np.where(np.isfinite(upper), upper, 1 - nctdtr(df, safe_nc, crit))
    # For positive noncentrality, the lower-tail probability is bounded
    # by Phi(-nc). Set it to zero only when that bound is below 1e-14.
    lower = np.where(~np.isfinite(lower) & (norm.cdf(-safe_nc) < 1e-14), 0., lower)
    result = np.where(nc > 38, 1., upper + lower)
    if not np.all(np.isfinite(result)):
        raise ArithmeticError('Non-finite power.')
    return np.clip(result, 0, 1)

def required_n(d, alpha=.05, target=.8):
    if d <= 0:
        raise ValueError('Positive standardized treatment effect required.')
    lo, hi = 1, 2
    while test_power(hi, d, alpha) < target:
        hi *= 2
        if hi > 100_000_000:
            raise ValueError('Required sample size exceeds numerical search limit.')
    while hi - lo > 1:
        mid = (hi + lo)//2
        if test_power(mid, d, alpha) >= target:
            hi = mid
        else:
            lo = mid
    return hi

def raw_summaries(path, replicates, seed):
    df = pd.read_csv(path)
    cols = ['Age', 'Endpoint', 'Group', 'Mouse_ID', 'Value']
    if not set(cols).issubset(df):
        raise ValueError(f'Raw input must have {cols}')
    if df[cols].isna().any().any() or not np.isfinite(df.Value).all():
        raise ValueError('Raw values/metadata must be complete and finite.')
    if df.duplicated(['Age', 'Endpoint', 'Group', 'Mouse_ID']).any():
        raise ValueError('One observation per mouse/endpoint required; aggregate time bins first.')
    if not set(df.Group).issubset({'WT', 'HD'}):
        raise ValueError('Group must be WT or HD.')
    rng = np.random.default_rng(seed)
    rows = []
    for age in AGES:
        for ep in ENDPOINTS:
            sub = df[(df.Age == age) & (df.Endpoint == ep)]
            w = sub.loc[sub.Group == 'WT', 'Value'].to_numpy(float)
            h = sub.loc[sub.Group == 'HD', 'Value'].to_numpy(float)
            if min(len(w), len(h)) < 2:
                raise ValueError(f'Insufficient raw observations: {age}, {ep}')
            wb = rng.choice(w, (replicates, len(w)), replace=True)
            hb = rng.choice(h, (replicates, len(h)), replace=True)
            pooled = np.sqrt(((len(w)-1)*wb.var(1, ddof=1)+(len(h)-1)*hb.var(1, ddof=1))/(len(w)+len(h)-2))
            valid = pooled > 0
            boot = (1-3/(4*(len(w)+len(h)-2)-1))*(hb.mean(1)-wb.mean(1))[valid]/pooled[valid]
            if len(boot) < .99*replicates:
                raise ValueError('Too many degenerate bootstrap samples.')
            low, high = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(Age=age, Endpoint=ep, WT_n=len(w), HD_n=len(h),
                             WT_mean=w.mean(), HD_mean=h.mean(), WT_SD=w.std(ddof=1), HD_SD=h.std(ddof=1),
                             Mann_Whitney_P=mannwhitneyu(w, h, alternative='two-sided').pvalue,
                             Hedges_g=hedges_g(len(w), len(h), w.mean(), h.mean(), w.std(ddof=1), h.std(ddof=1)),
                             Bootstrap_95CI_low=low, Bootstrap_95CI_high=high))
    return pd.DataFrame(rows)

def save(fig, out, name):
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(out/f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

def compute_C(data_dir):
    c = pd.read_csv(data_dir/'7C_019.csv')
    g = hedges_g(c.WT_n,c.HD_n,c.WT_mean,c.HD_mean,c.WT_SD,c.HD_SD)
    np.testing.assert_allclose(g,c.Hedges_g,atol=1e-12,rtol=0)
    c['Hedges_g'] = g
    return c

def compute_D(c):
    rows = []
    for fraction in [.2,.3,.5]:
        for _,r in c.iterrows():
            gap=abs(r.HD_mean-r.WT_mean);delta=fraction*gap;effect=delta/r.HD_SD
            n=required_n(effect)
            assert test_power(n,effect)>=.8 and (n==2 or test_power(n-1,effect)<.8)
            rows.append(dict(Rescue_fraction=fraction,Age=r.Age,Endpoint=r.Endpoint,
                Observed_WT_HD_gap=gap,Simulated_treatment_effect=delta,Observed_HD_SD=r.HD_SD,
                Standardized_treatment_effect=effect,Estimated_n_per_group_80pct_power=n))
    return pd.DataFrame(rows)

def compute_E(d):
    rows=[]
    for _,r in d[d.Age.isin(AGES[1:])].iterrows():
        ns=np.arange(4,201);ps=test_power(ns,r.Standardized_treatment_effect)
        assert np.all(np.diff(ps)>-1e-10)
        rows.extend(dict(Rescue_fraction=r.Rescue_fraction,Age=r.Age,Endpoint=r.Endpoint,
                         Animals_per_group=int(n),Power=float(p)) for n,p in zip(ns,ps))
    return pd.DataFrame(rows)

def plot_C(c,out):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = []; ys = []
    for i, age in enumerate(AGES):
        for j, ep in enumerate(ENDPOINTS):
            row = c[(c.Age == age)&(c.Endpoint == ep)].iloc[0]
            y = i*4+j; ys.append(y)
            short = {'HDMD score':'HDMD score', 'Distance traveled':'Distance', 'Center dwell time':'Dwell time'}[ep]
            labels.append(f'{age}  {short}')
            color = COLORS[ep] if ep == 'HDMD score' else '#b39bff'
            ax.hlines(y, row.Bootstrap_95CI_low, row.Bootstrap_95CI_high, color=color, lw=2)
            ax.plot([row.Bootstrap_95CI_low, row.Bootstrap_95CI_high], [y,y], '|', color=color, ms=9)
            ax.plot(row.Hedges_g, y, 'o', color=color, mec='black', ms=7)
    ax.axvline(0, color='black', lw=1.5)
    ax.set_yticks(ys, labels); ax.set_ylim(-.7, 10.7)
    ax.set_xlabel("Hedges' g (HD − WT)")
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='',color=COLORS['HDMD score'],mec='black',label='HDMD score'),
                       Line2D([],[],marker='o',linestyle='',color='#b39bff',mec='black',label='Traditional endpoints')],frameon=False)
    save(fig,out,'7C')

def plot_D(d,out):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(6.3,5))
    for j, ep in enumerate(ENDPOINTS):
        vals = [int(d[(d.Age==age)&(d.Endpoint==ep)&np.isclose(d.Rescue_fraction,.3)].iloc[0].Estimated_n_per_group_80pct_power) for age in AGES[1:]]
        bars=ax.bar(np.arange(2)+(j-1)*.24,vals,.24,color=COLORS[ep],edgecolor='black',label=ep)
        ax.bar_label(bars,padding=3)
    ax.set_xticks([0,1],AGES[1:]);ax.set_ylabel('Estimated animals per group')
    ax.set_title('30% normalization\nTwo-sided α = 0.05; 80% power',loc='left')
    ax.set_ylim(0,1000);ax.legend(frameon=False)
    save(fig,out,'7D')

def plot_E(e,out):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for ax, age in zip(axes,AGES[1:]):
        for ep in ENDPOINTS:
            sub=e[(e.Age==age)&(e.Endpoint==ep)&np.isclose(e.Rescue_fraction,.3)]
            ax.plot(sub.Animals_per_group,sub.Power,color=COLORS[ep],lw=2.5,label=ep)
        ax.axhline(.8,color='black',ls='--');ax.set_ylim(0,1.02);ax.set_xlim(4,200)
        ax.set_xlabel('Animals per group');ax.set_title(f'{age}: 30% normalization')
    axes[0].set_ylabel('Statistical power');axes[1].legend(frameon=False,fontsize=9)
    save(fig,out,'7E')
