#!/usr/bin/env python3
"""
plot_rom.py - Visualisasi ROM pre/post dari 2 CSV landmark.
Usage : source venv/bin/activate && python scripts/plot_rom.py --pre pre.csv --post post.csv
"""
import argparse, os, sys
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(csv_path):
    return pd.read_csv(csv_path)[['frame','left_knee_deg','right_knee_deg','left_hip_deg','right_hip_deg']]

def plot(pre_csv, post_csv, out_png):
    pre=load(pre_csv); post=load(post_csv)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    labels=[('left_knee_deg','Lutut Kiri'),('right_knee_deg','Lutut Kanan'),
            ('left_hip_deg','Pinggul Kiri'),('right_hip_deg','Pinggul Kanan')]
    for ax,(col,lbl) in zip(axes.flat,labels):
        ax.plot(pre['frame'],pre[col],'b-',alpha=0.5,label='Pre')
        ax.plot(post['frame'],post[col],'r-',alpha=0.5,label='Post')
        ax.set_xlabel('Frame'); ax.set_ylabel('Sudut (derajat)'); ax.set_title(lbl); ax.legend()
    fig.suptitle('ROM Pre vs Post Intervensi',fontsize=14,fontweight='bold')
    fig.tight_layout(); fig.savefig(out_png,dpi=150)
    print(f"[OK] Grafik tersimpan: {out_png}")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pre',required=True); ap.add_argument('--post',required=True); ap.add_argument('--out')
    a=ap.parse_args()
    out=a.out or os.path.expanduser('~/physio-ai/reports/rom_pre_post.png')
    os.makedirs(os.path.dirname(out),exist_ok=True)
    plot(a.pre,a.post,out)

if __name__=='__main__': main()
