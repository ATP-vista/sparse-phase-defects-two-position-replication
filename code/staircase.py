"""Asymptotic limits, not finite-n data. Export CSV and TikZ."""
from math import sqrt
from pathlib import Path
import csv
p=Path(__file__).resolve().parent
with (p/'limits.csv').open('w',newline='') as f:
    table=csv.writer(f)
    table.writerow(['K','left','middle','positive_density'])
    for k in (1,2,3):
        table.writerow([k,1/sqrt(2*k),1/sqrt(2*k-2) if k>1 else 'inf','inf'])
out=[r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small,>=Stealth]',
     r'\fill[black!7] (7.56,0) rectangle (8.44,3.43);',
     r'\fill[black!7] (11.45,0) rectangle (12.55,3.43);',
     r'\draw[->,ink] (0,0)--(0,3.56) node[above right,inner sep=1pt]{Worst amplification $1/R_{s,K}$ (lower is better)};',
     r'\draw[->,ink] (0,0)--(13.00,0);',
     r'\node[below=2pt] at (0,0) {$1$};',
     r'\node[below=2pt] at (8,0) {$n^{2/3}$};',
     r'\node[below=2pt] at (12,0) {$n$};',
     r'\node[below=2pt] at (4,0) {Defects per sample $s$ (log scale)};']
styles=['rust,thick','teal,very thick','ink,thick,dash pattern=on 5pt off 2pt']
for k,row in enumerate(csv.DictReader((p/'limits.csv').open()),1):
    style=styles[k-1]
    y=(float(row['left'])-.32)*6
    x=7.72+(k-1)*.28
    lab=[r'1/\sqrt{2}',r'1/2',r'1/\sqrt{6}'][k-1]
    out+=[rf'\node[left] at (0,{y}) {{$ {lab} $}};',
          rf'\draw[{style}] (0,{y})--(7.56,{y});',
          rf'\node[fill=white,inner sep=1.6pt,text={style.split(",")[0]}] at (2.1,{y}) {{$K={k}$}};']
    if k==1:
        out+=[rf'\draw[{style},->] (7.56,{y})--({x},{y})--({x},3.35);',
              r'\node[right,rust] at (8.45,3.11) {$K=1:\ \to\infty$};']
    else:
        yy=(float(row['middle'])-.32)*6
        end=11.61+.32*(k-2)
        out+=[rf'\draw[{style},->] (7.56,{y})--({x},{y})--({x},{yy})--({end},{yy})--({end},3.34);',
              rf'\node[fill=white,inner sep=1.6pt,text={style.split(",")[0]}] at (9.87,{yy}) {{$K={k}$}};']
out+=[r'\node[above] at (11.77,3.27) {$\to\infty$};',r'\end{tikzpicture}']
(p.parent/'staircase.tex').write_text('\n'.join(out)+'\n')
