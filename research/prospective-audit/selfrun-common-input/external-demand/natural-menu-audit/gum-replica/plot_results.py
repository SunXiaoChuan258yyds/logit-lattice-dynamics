"""Plot all registered document endpoints and the original discovery decisions."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.plot-cache'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

def plot(root):
    a=json.loads((root/'gum-decisions.json').read_bytes())['units'][0]
    h=json.loads((root/'holdout-decisions.json').read_bytes()); rows=[u for u in h['units'] if u['level'] in ('document','panel')]
    blue='#005c91';r='#943500'; grey='#53585d'; gamma=0.0114
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.25),layout='constrained')
    names=('artemis','importance','static'); labels=[]; vals=[]
    for i,x in enumerate(names):
        for y in names[i+1:]:
            k=x+'/'+y; labels.append(x+' / '+y); vals.append((float(Fraction(a['projected_pair_choices'][k]['worst'])),a['mixed']['pairs'][k]['decimal']))
    labels.append('Full triple');vals.append((a['restricted']['F_decimal'],a['mixed']['full']['decimal']))
    for idx,(pure,mixed) in enumerate(vals):
        axes[0].plot([mixed,pure],[idx]*2,color='#999999',lw=1);axes[0].plot(pure,idx,'o',mfc='none',mec=blue,ms=8);axes[0].plot(mixed,idx,'x',color=r,ms=6)
    axes[0].set_yticks(range(len(labels)),labels);axes[0].invert_yaxis();axes[0].set_title('Fixed action menu');axes[0].set_xlabel('Worst excess (nat per position)');axes[0].legend([Line2D([],[],ls='',marker='o',mfc='none',mec=blue),Line2D([],[],ls='',marker='x',color=r)],['Deterministic choice','Optimal lottery'],loc='lower center',bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=8)
    for i,s in enumerate(('restricted','whole')):
        b=a[s]['B_decimal'];f=a[s]['F_decimal'];axes[1].plot([b,f],[i]*2,color=grey);axes[1].plot(b,i,'o',mfc='none',mec=blue,ms=8);axes[1].plot(f,i,'+',color=r,ms=7,mew=1.6)
    axes[1].set_yticks([0,1],['Fixed three','All six files']);axes[1].set_ylim(1.7,-.7);axes[1].set_title('Deterministic catalogue limits');axes[1].set_xlabel('Worst excess (nat per position)');axes[1].legend([Line2D([],[],ls='',marker='o',mfc='none',mec=blue),Line2D([],[],ls='',marker='+',color=r)],['Every pair','Every menu'],loc='lower center',bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=8)
    for ax in axes:ax.axvline(gamma,color=grey,ls='--',lw=1);ax.set_xlim(left=0);ax.grid(axis='x',alpha=.18)
    fig.suptitle('Qwen3.5-0.8B on GUM_speech_austria    |    dashed line = 0.0114 nat',fontsize=12);fig.savefig(root/'gum-decisions.pdf');fig.savefig(root/'gum-decisions.png',dpi=145);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,8),sharey=True,sharex=True,layout='constrained')
    labels=[str(i+1)+'. '+row['title'] if row['level']=='document' else 'Pooled, all 24 articles' for i,row in enumerate(rows)];pad=[]
    for key,ax,title in zip(('restricted','whole'),axes,('Fixed three-file menu','All menus of six released files')):
        for i,row in enumerate(rows):
            b=row[key]['B_decimal'];f=row[key]['F_decimal'];pad.extend([b,f]);ax.plot([b,f],[i,i],color=grey,lw=.8);ax.scatter(b,i,marker='o',s=24,facecolors='none',edgecolors=blue,linewidths=1);ax.scatter(f,i,marker='+',s=28,color=r,linewidths=1)
        ax.axvline(gamma,color=grey,ls='--',lw=1);ax.axhline(23.5,color='#b9b9b9',lw=.65);ax.grid(axis='x',alpha=.18);ax.set_title(title);ax.set_xlabel('Worst excess (nat per position)')
    axes[0].set_yticks(range(len(labels)),labels,fontsize=7.5);axes[0].set_ylim(len(labels)-.5,-.55);axes[0].set_xlim(left=-max(pad)*.013,right=max(pad)*1.035);fig.suptitle('Simple English Wikipedia  |  24 registered article means and pooled panel',fontsize=13)
    axes[1].legend([Line2D([],[],ls='',marker='o',mfc='none',mec=blue),Line2D([],[],ls='',marker='+',color=r),Line2D([],[],ls='--',color=grey)],['Worst pair','Full / worst menu','0.0114 nat'],loc='lower center',bbox_to_anchor=(.42,-.12),frameon=False,ncol=3,fontsize=8);fig.savefig(root/'holdout-documents.pdf');fig.savefig(root/'holdout-documents.png',dpi=145);plt.close(fig)
    files=['gum-decisions.json','holdout-decisions.json','plot_results.py','gum-decisions.pdf','holdout-documents.pdf','gum-decisions.png','holdout-documents.png'];(root/'figure-manifest.json').write_text(json.dumps({'matplotlib':matplotlib.__version__,'article_mean':4,'allocation':'original order; complete census; no sampling intervals','files':{n:hashlib.sha256(((HERE if n=='plot_results.py' else root)/n).read_bytes()).hexdigest() for n in files}},indent=2)+'\n',encoding='ascii')


if __name__=='__main__':plot(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)

