"""Draw paired whole-ATAC atlas figures and subtype-focused supporting SVGs."""

import argparse
import json
from pathlib import Path
import re
from textwrap import shorten

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as Shape
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from contextlib import contextmanager
from xml.etree import ElementTree as ET

INK, SUB, DIV = '#19303B', '#4E6370', '#C9D6D9'
BLUE = '#426D9F'

TYPES = {
    'PBMC': {
        'Naive B':'#387D69', 'Intermediate B':'#805C93', 'Memory B':'#8EAA96', 'Plasma':'#C0A780',
        'CD4 Naive':'#4F6F98', 'CD4 TCM':'#7596B1', 'CD4 TEM':'#98B9CA', 'Treg':'#7C82A5',
        'CD8 Naive':'#A4715D', 'CD8 TEM_1':'#D29472', 'CD8 TEM_2':'#BF9A94', 'MAIT':'#B8A353',
        'NK':'#847B56', 'gdT':'#A16D79', 'CD14 Mono':'#687C95', 'CD16 Mono':'#A6A9BE',
        'cDC':'#588393', 'pDC':'#A78FA3', 'HSPC':'#6D6771',
    },
    'Kidney': {
        'PT':'#4F71A0', 'PT_VCAM1':'#A86663', 'TAL':'#75A68E', 'DCT':'#AB9565',
        'CNT':'#BC9B8B', 'PC':'#917B9E', 'ICA':'#61A1A4', 'ICB':'#92B2C3',
        'ENDO':'#65798A', 'LEUK':'#8D655D', 'MES_FIB':'#A894AD', 'PEC':'#A7A977',
        'PODO':'#B1788B',
    },
}


GRAPH_PALETTE = {
    'peak':('#DCE7EF','#526B82'),
    'motif':('#DDECE6','#437467'),
    'TF':('#E8E0EF','#705780'),
    'target':('#F3E7D7','#92673F'),
}


SVG = 'http://www.w3.org/2000/svg'


INKSCAPE = 'http://www.inkscape.org/namespaces/inkscape'


@contextmanager
def layer(fig, letter, label, names):
    before={id(x) for x in fig.get_children()}
    yield
    names[letter]=label
    created=[x for x in fig.get_children() if id(x) not in before]
    for i,node in enumerate(created,1):
        node.set_gid(f'L_{letter}__{i}')


def save_layers(fig,path,names,document_title):
    fig.savefig(path,format='svg')
    ET.register_namespace('',SVG)
    ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
    ET.register_namespace('inkscape',INKSCAPE)
    ET.register_namespace('dc','http://purl.org/dc/elements/1.1/')
    ET.register_namespace('cc','http://creativecommons.org/ns#')
    ET.register_namespace('rdf','http://www.w3.org/1999/02/22-rdf-syntax-ns#')
    doc=ET.parse(path)
    root=doc.getroot()
    el=ET.Element(f'{{{SVG}}}title')
    el.text=document_title
    root.insert(0,el)
    figure=root.find(f'{{{SVG}}}g[@id="figure_1"]')
    elements={}
    for item in list(figure):
        if item.get('id','').startswith('L_'):
            p=item.get('id').split('__')[0][2:]
            elements.setdefault(p,[]).append(item)
            figure.remove(item)
    if set(elements)!=set(names):
        raise ValueError('Expected editable groups missing from SVG')
    pos=list(root).index(figure)+1
    for letter,label in names.items():
        group=ET.Element(f'{{{SVG}}}g', {
            'id':f'panel-{letter}',f'{{{INKSCAPE}}}groupmode':'layer',f'{{{INKSCAPE}}}label':label})
        group.extend(elements[letter])
        root.insert(pos,group)
        pos+=1
    doc.write(path,encoding='utf-8',xml_declaration=True)


GO_LABELS = {
    'GO:0038096':'Fcγ receptor signaling in phagocytosis',
    'GO:0002431':'Stimulatory Fc receptor signaling',
    'GO:0038094':'Fcγ receptor signaling',
    'GO:0030183':'B cell differentiation',
    'GO:0050853':'B cell receptor signaling',
    'GO:0046942':'Carboxylic acid transport',
    'GO:0071705':'Nitrogen compound transport',
    'GO:0071715':'Icosanoid transport',
    'GO:0150104':'Transport across blood–brain barrier',
}


def axis_style(ax,xgrid=False):
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color(DIV)
    ax.tick_params(axis='both',length=0,labelsize=7.7,colors=SUB)
    if xgrid:
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.55,color='#E7ECEF')


def detail_signatures(f,rect,sig,t,col,limit=12):
    top=sig.loc[sig.subtype.eq(t)].head(limit)
    ax=f.add_axes(rect)
    y=np.arange(len(top))
    x=top.log_normalized_mean_difference.to_numpy()
    ax.hlines(y,0,x,color='#C9D7DC',lw=1.9,zorder=1)
    ax.scatter(x,y,s=15+31*top.RNA_detection,c=col,zorder=3)
    ax.set(xlim=(0,1.15*x.max()),ylim=(len(y)-.45,-.58),yticks=y)
    ax.set_yticklabels(top.gene)
    axis_style(ax,xgrid=True)


M_COLORS=('#397F75','#806693','#3F7298','#A66653')
PALE='#E7ECEE'
FOCUS_COLORS={'PBMC':'#387D69','Kidney':'#4F71A0'}
DISPLAY={'PBMC':'PBMC','Kidney':'Human Kidney'}
MAIN_HEIGHT=17.9
ATLAS_SCALE=12.4/MAIN_HEIGHT
SIGNATURE_DISPLAY=15


def atlas_y(y):
    return 1-(1-y)*ATLAS_SCALE


def atlas_rect(x,y,w,h):
    return [x,atlas_y(y),w,h*ATLAS_SCALE]


def text(f,x,y,s,fontsize=9,c=INK,**opts):
    return f.text(x,y,s,fontsize=fontsize,va='top',color=c,**opts)


def title(f,label,x,y,s):
    text(f,x,y,label,12.8,'#267367',weight='bold')
    text(f,x+.021,y,s,11.4,weight='bold')


def rule(f,y):
    f.add_artist(Line2D([.045,.951],[y,y],transform=f.transFigure,lw=.65,color=DIV))


def frame(f,heading,sub):
    text(f,.045,.970,heading,23.2,weight='bold')
    text(f,.046,.925,sub,9.6,SUB)


def whole_atac(f,d,xy,y,focus,rect,tag,label):
    x=rect[0]
    title(f,tag,x,atlas_y(.883),label)
    ax=f.add_axes(rect,facecolor='none')
    for key,palette in TYPES[d].items():
        low=y==key
        if not low.any() or key==focus:
            continue
        node=ax.scatter(*xy[low].T,s=2.1 if d=='Kidney' else 2.7,fc=palette,lw=0,alpha=.68)
        node.set_gid(f'ATAC-{tag}-'+key.replace(' ','-'))
    highlight=y==focus
    foci=ax.scatter(*xy[highlight].T,s=3.25 if d=='Kidney' else 4.1,
                    fc=TYPES[d][focus],lw=0,alpha=.96)
    foci.set_gid(f'ATAC-{tag}-focus')
    lo=xy.min(0);hi=xy.max(0);pad=.039*(hi-lo)
    ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),aspect='equal')
    ax.set_axis_off()
    return ax


def link_cards(f,xy,axes,cases):
    f.canvas.draw()
    coords=xy[cases.ATAC_index.to_numpy()]
    inv=f.transFigure.inverted()
    left=inv.transform(axes[0].transData.transform(coords))
    right=inv.transform(axes[1].transData.transform(coords))
    np.testing.assert_allclose(left[:,1],right[:,1],rtol=0.,atol=1e-9)
    order=np.argsort(-left[:,1],kind='stable')
    slots=atlas_y(np.linspace(.815,.621,len(cases)))
    for rnk,k in enumerate(order):
        row=cases.iloc[k]
        ax,ay=left[k]; bx,by=right[k]
        col=M_COLORS[k]
        y=slots[rnk]
        x0,x1=.366,.634
        route=[(ax,ay),((ax+x0)/2,ay),((ax+x0)/2,y),(x0,y),
               (x1,y),((x1+bx)/2,y),((x1+bx)/2,by),(bx,by)]
        curve=Shape(route,[Shape.MOVETO,*[Shape.CURVE4]*3,Shape.LINETO,*[Shape.CURVE4]*3])
        for ll,cc,zz in [(3.3,'white',2.2),(1.11,col,2.4)]:
            f.add_artist(PathPatch(curve,transform=f.transFigure,lw=ll,ec=cc,fc='none',zorder=zz))
        for x,p in ((ax,ay),(bx,by)):
            f.add_artist(Line2D([x],[p],transform=f.transFigure,marker='o',lw=0,ms=8.4,mec=col,mfc='white',mew=1.55,zorder=5))
        box=FancyBboxPatch((.370,y-.026*ATLAS_SCALE),.26,.053*ATLAS_SCALE,
                           boxstyle='round,pad=.0026,rounding_size=.006',
                           transform=f.transFigure,fc='white',ec=DIV,lw=.65,zorder=3.5)
        f.add_artist(box)
        name=f'{row.case} · '+(f'{row.baseline_call} → {row.subtype}' if row.recovered else f'{row.subtype} in both methods')
        text(f,.379,y+.021*ATLAS_SCALE,name,8.0,col,weight='bold',zorder=5)
        text(f,.379,y+.005*ATLAS_SCALE,f'{row.fingerprint_gene} · {row.fingerprint_UMI} UMI  |  {row.fingerprint_peak}',
             7.2,INK,zorder=5)
        op='⊣' if row.posthoc_direction<0 else '→'
        txt=text(f,.379,y-.010*ATLAS_SCALE,f'Post-hoc {row.posthoc_TF} {op} {row.posthoc_target} · motif rank {row.posthoc_motif_percentile:.0%}',
                 7.15,SUB,zorder=5)
        if pd.notna(row.context_PMID):
            txt.set_url(f'https://pubmed.ncbi.nlm.nih.gov/{int(row.context_PMID)}/')


def atlas_legend(f,d,y):
    colors=TYPES[d]
    items=[Line2D([],[],marker='o',ms=4.2,linestyle='none',mfc=c,mec='none',label=t) for t,c in colors.items()]
    leg=f.legend(handles=items,loc='upper left',bbox_to_anchor=(.044,y),ncol=10 if d=='PBMC' else 7,
                 fontsize=7.6,frameon=False,handletextpad=.16,columnspacing=1.06,borderaxespad=0)
    for t in leg.get_texts():
        t.set_color(SUB)


def node(ax,xy,size,key,name):
    fill,edge=GRAPH_PALETTE[key]
    ax.scatter(*xy,s=size,fc=fill,ec=edge,lw=.85,zorder=3)
    font=min(8.75,39/len(name)) if key=='target' else min(7.,42/len(name))
    ax.text(*xy,name,ha='center',va='center',color=INK,fontsize=font,
            weight='bold' if key in ('TF','target') else 'normal',zorder=4)


def edge(ax,a,b,sty,col,start=12,stop=17,muted=False):
    arrow=FancyArrowPatch(a,b,color=col,arrowstyle='-[' if sty=='inhibit' else '-|>',
                          shrinkA=start,shrinkB=stop,mutation_scale=8 if sty!='inhibit' else 6.5,
                          lw=.85 if muted else 1.09,linestyle=(0,(2.4,2.0)) if muted else '-',
                          zorder=2)
    ax.add_patch(arrow)


def hub(ax,table,target,small):
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    t=table.loc[table.target.eq(target)]
    peak=t.loc[t.kind.eq('peak')]
    factors=t.loc[t.kind.eq('TF')]
    central=(.464,.475)
    scale=.70 if small else 1.
    pcoords=np.array([[.156,.783],[.079,.630],[.071,.458],[.102,.294],[.181,.141]])[:len(peak)]
    fcoords=[(.733,y) for y in (np.linspace(.77,.24,len(factors)) if len(factors)>1 else [.51])]
    for i,(coord,r) in enumerate(zip(pcoords,peak.itertuples(),strict=True),1):
        node(ax,coord,360*scale,'peak',f'p{i}'+('*' if r.motif_hit else ''))
        edge(ax,coord,central,'activate',GRAPH_PALETTE['peak'][1],9 if small else 11,14 if small else 17)
    for c,r in zip(fcoords,factors.itertuples(),strict=True):
        node(ax,c,522*scale,'TF',r.feature)
        m=(.925,c[1])
        node(ax,m,268*scale,'motif','motif')
        edge(ax,m,c,'activate',GRAPH_PALETTE['motif'][1],8 if small else 10,11 if small else 13,True)
        lit=r.source=='14B literature'
        edge(ax,c,central,'inhibit' if r.sign==-1 else 'activate',
             GRAPH_PALETTE['TF'][1] if lit else '#708391',11 if small else 13,14 if small else 17,not lit)
        if lit and not small:
            note=ax.text(c[0],c[1]+.091,'PMID '+str(int(r.pmid)),ha='center',va='bottom',fontsize=7.2,
                         color=BLUE,weight='bold')
            note.set_url(f'https://pubmed.ncbi.nlm.nih.gov/{int(r.pmid)}/')
    node(ax,central,889*scale,'target',target)


def network_legend(f,x,y,width):
    entries=(('Peak','peak'),('Motif','motif'),('TF','TF'),('Target','target'))
    for i,(name,key) in enumerate(entries):
        xx=x+i*width*.18
        text(f,xx,y,'●',8,GRAPH_PALETTE[key][1])
        text(f,xx+.012,y,name,7.7,SUB)
    text(f,x+.76*width,y,'⊣  Repression',7.7,SUB)


def main_network(f,meta,branches):
    title(f,'c',.045,atlas_y(.478),'Peak–gene and TF regulatory network')
    targets={target:(.389,y) for target,y in zip(meta['targets'],(.822,.497,.172),strict=True)}
    tfs=branches.loc[branches.kind.eq('TF')]
    peaks=branches.loc[branches.kind.eq('peak')]
    order=(tfs.assign(y=tfs.target.map({k:y for k,(_,y) in targets.items()}))
           .groupby('feature').y.mean().sort_values(ascending=False,kind='stable').index)
    tf_pts={tf:(.685,y) for tf,y in zip(order,np.linspace(.926,.078,len(order)),strict=True)}
    text(f,.046,atlas_y(.451),f'{len(peaks)} peak links · {len(tfs)} TF links · shared TFs are shown once',8.1,SUB)
    ax=f.add_axes(atlas_rect(.137,.115,.728,.300))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    for x,name,key in ((.145,'ATAC peaks','peak'),(.389,'Target genes','target'),(.685,'TFs','TF'),(.894,'Motifs','motif')):
        ax.text(x,1.035,name,ha='center',va='center',fontsize=8.2,color=GRAPH_PALETTE[key][1],weight='bold')
    for target,(x,y) in targets.items():
        group=peaks.loc[peaks.target.eq(target)]
        angles=np.linspace(-1.15,1.15,len(group)) if len(group)>1 else np.array([0.])
        coords=np.column_stack((.258-.164*np.cos(angles),y+.148*np.sin(angles)))
        tips=np.column_stack((x-.017*np.cos(angles),y+.051*np.sin(angles)))
        for j,(coord,tip,r) in enumerate(zip(coords,tips,group.itertuples(),strict=True),1):
            node(ax,coord,137,'peak',f'p{j}'+('*' if r.motif_hit else ''))
            edge(ax,coord,tip,'activate',GRAPH_PALETTE['peak'][1],start=6.5,stop=2.7)
        node(ax,(x,y),691,'target',target)
    for tf,a in tf_pts.items():
        m=(.894,a[1])
        node(ax,a,345,'TF',tf)
        node(ax,m,178,'motif','M')
        edge(ax,m,a,'activate',GRAPH_PALETTE['motif'][1],start=7.2,stop=9.8,muted=True)
    tf_tips={}
    for target,(x,y) in targets.items():
        regulators=sorted(tfs.loc[tfs.target.eq(target),'feature'],key=lambda tf:tf_pts[tf][1])
        angles=np.linspace(-.89,.89,len(regulators)) if len(regulators)>1 else np.array([0.])
        for tf,a in zip(regulators,angles,strict=True):
            tf_tips[(target,tf)]=(x+.017*np.cos(a),y+.051*np.sin(a))
    for r in sorted(tfs.itertuples(),key=lambda item:item.source=='14B literature'):
        lit=r.source=='14B literature'
        edge(ax,tf_pts[r.feature],tf_tips[(r.target,r.feature)],'inhibit' if r.sign<0 else 'activate',
             GRAPH_PALETTE['TF'][1] if lit else '#8899A4',start=10.4,stop=2.7,muted=not lit)
    text(f,.049,atlas_y(.096),'Blue · peak–gene link     Purple · literature TF edge     Gray dashed · database TF edge',7.5,SUB)
    text(f,.049,atlas_y(.075),'Green dashed · motif mapping     * · motif sequence hit     ⊣ · repression',7.5,SUB)
    for j,r in enumerate(tfs.loc[tfs.pmid.notna()].itertuples()):
        tag=text(f,.049+j*.212,atlas_y(.050),f'{r.feature}–{r.target} · PMID {int(r.pmid)}',7.3,BLUE)
        tag.set_url(f'https://pubmed.ncbi.nlm.nih.gov/{int(r.pmid)}/')


def go_dots(f,rect,g,limit,cmap,paint_scale=False,label_width=38,scale_margin=None):
    shown=g.loc[g.q.lt(.05)].head(limit)
    if shown.empty:
        raise ValueError('Selected focal subtype has no significant GO terms')
    labels=[]
    for term in shown.term:
        go_id=re.findall(r'GO:\d+',term)[-1]
        full=re.sub(r'\s*\(GO:\d+\)$','',term).capitalize()
        labels.append(GO_LABELS.get(go_id,shorten(full,width=label_width,placeholder='…')))
    strength=-np.log10(shown.q)
    val=shown.fold_enrichment.to_numpy()
    ax=f.add_axes(rect)
    dots=ax.scatter(val,np.arange(len(shown)),s=18+5.6*shown.hits,c=strength,cmap=cmap,
                    vmin=-np.log10(.05),vmax=max(1.8,strength.max()*1.04),lw=.55,ec='#405968',zorder=3)
    ax.axvline(1,color='#ACBBC2',ls=':',lw=.75,zorder=1)
    ax.set(xlim=(0,val.max()*1.14),ylim=(len(shown)-.48,-.52),yticks=np.arange(len(shown)))
    ax.set_yticklabels(labels)
    axis_style(ax,xgrid=True)
    ax.set_xlabel('Fold enrichment',fontsize=8,color=SUB,labelpad=4)
    if paint_scale:
        margin=min(.12,.17*rect[3]) if scale_margin is None else scale_margin
        bar=f.colorbar(dots,cax=f.add_axes([rect[0]+rect[2]+.019,rect[1]+margin,.007,rect[3]-2*margin]))
        bar.solids.set_rasterized(False)
        bar.ax.tick_params(length=0,labelsize=7)
        bar.outline.set_visible(False)
        bar.set_label('−log₁₀(BH q)',fontsize=7.5,color=SUB)


def main_go(f,d,meta,g,sig):
    focus=meta['focus']
    other=sig.loc[sig.subtype.eq(focus),'sibling'].iloc[0]
    title(f,'d',.045,.310,f'{focus} RNA signature and GO enrichment')
    shown=min(SIGNATURE_DISPLAY,int(sig.subtype.eq(focus).sum()))
    text(f,.047,.281,f'{shown} signature genes with higher expression vs {other}',9.1,FOCUS_COLORS[d],weight='bold')
    detail_signatures(f,[.132,.071,.347,.192],sig,focus,FOCUS_COLORS[d],limit=SIGNATURE_DISPLAY)
    text(f,.133,.049,'Difference in mean log-normalized expression',8.0,SUB)
    text(f,.536,.281,f'All {meta["n_go"]} significant GO terms · {meta["n_signature"]} signature genes tested',
         9.1,FOCUS_COLORS[d],weight='bold')
    go_dots(f,[.717,.071,.207,.192],g,meta['n_go'],'GnBu' if d=='PBMC' else 'PuBu',
            paint_scale=True,label_width=59)
    text(f,.536,.028,'Area · overlapping genes     Significance threshold · BH q < 0.05',7.6,SUB)


def render_main(d,meta,branches,case,go,sig,preview,inputs,out):
    name=DISPLAY[d]
    f=plt.figure(figsize=(16,MAIN_HEIGHT),facecolor='white')
    names={}
    header=f'{name} | {meta["headline"]} in the aligned ATAC atlas'
    with layer(f,'Header','Title',names):
        text(f,.045,atlas_y(.970),header,23.2,weight='bold')
        text(f,.046,atlas_y(.925),f'{meta["n_ATAC"]:,} ATAC cells in each view · frozen KG + UOT + gene fingerprints',
             9.6,SUB)
        rule(f,atlas_y(.503))
        rule(f,.330)
    with np.load(inputs/f'{d}_ATAC_atlas.npz') as atlas:
        xy, a, b, idx = (atlas[k] for k in ('xy', 'truth', 'prediction', 'RNA_index'))
    np.testing.assert_array_equal(a[case.ATAC_index],b[case.ATAC_index])
    np.testing.assert_array_equal(idx[case.ATAC_index],case.RNA_index)
    with layer(f,'A','A · original ATAC annotations',names):
        l=whole_atac(f,d,xy,a,meta['focus'],atlas_rect(.046,.576,.319,.277),'a','Original ATAC labels')
    with layer(f,'B','B · transferred annotations in identical coordinates',names):
        r=whole_atac(f,d,xy,b,meta['focus'],atlas_rect(.635,.576,.319,.277),'b','Transferred RNA labels')
    with layer(f,'Links','Measured markers and case links',names):
        link_cards(f,xy,(l,r),case)
        rr=meta['recall']
        text(f,.375,atlas_y(.583),f'{meta["focus"]} recall · {rr[0]:.1%} → {rr[1]:.1%}',8.8,FOCUS_COLORS[d],weight='bold')
        atlas_legend(f,d,atlas_y(.547))
        text(f,.695,atlas_y(.535),'Same ATAC cells in both views',7.4,SUB)
    with layer(f,'C','C · Local many-to-one molecular networks',names):
        main_network(f,meta,branches)
    with layer(f,'D','D · Focal subtype genes and GO',names):
        main_go(f,d,meta,go,sig)
    return finish(f,names,header,name.replace(' ','_')+'_whole_ATAC_alignment',preview,out)


def render_network(d,meta,table,peaks,preview,out):
    name=DISPLAY[d]
    f=plt.figure(figsize=(15.8,8.5),facecolor='white')
    names={}
    header=f'{name} | Branches of the {meta["focus"]} regulatory KG'
    with layer(f,'Header','Title',names):
        n_tf=int(table.kind.eq('TF').sum());n_pk=int(table.kind.eq('peak').sum())
        frame(f,header,f'{n_pk} measured genomic intervals · {n_tf} signed TF–target relations across three genes')
        rule(f,.325)
        text(f,.046,.041,'Peak ranking uses the annotated focal ATAC cohort. TF signs and cited experimental conditions remain attached to their sources.',
             7.65,SUB)
    for i,t in enumerate(meta['targets']):
        x=.045+i*.304
        with layer(f,f'Hub{i+1}',f'{t} target-centered neighborhood',names):
            title(f,chr(97+i),x,.866,t+' neighborhood')
            ax=f.add_axes([x,.400,.283,.416])
            hub(ax,table,t,small=False)
            subset=peaks.loc[peaks.target.eq(t)]
            text(f,x,.295,'hg38 intervals',8.3,GRAPH_PALETTE['peak'][1],weight='bold')
            for j,row in enumerate(subset.itertuples()):
                star='*' if row.motif_hit else ''
                text(f,x,.259-j*.030,f'{row.peak_label}{star}  {row.peak}',7.65,SUB)
                text(f,x+.226,.259-j*.030,f'{row.focal_ATAC_detection:.0%}',7.55,FOCUS_COLORS[d],ha='right')
    with layer(f,'Legend','Edge legend',names):
        network_legend(f,.046,.372,.39)
        text(f,.464,.372,'Purple: source-verified 14B · Gray: signed database prior · * motif hit',7.65,SUB)
    return finish(f,names,header,name.replace(' ','_')+'_expanded_KG',preview,out)


def render_go(d,meta,g,sig,preview,out):
    name=DISPLAY[d]
    f=plt.figure(figsize=(13.4,8.4),facecolor='white')
    names={}
    focal=meta['focus']
    header=f'{name} | {focal} RNA signature and pathway enrichment'
    with layer(f,'Header','Title',names):
        frame(f,header,f'Sibling contrast · {meta["n_signature"]} signature genes · {meta["n_background"]:,} detectable background genes')
        text(f,.047,.077,'Exploratory post-hoc signature using the original RNA subtype annotations. GO enrichment is computed on the signature.',
             7.75,SUB)
    with layer(f,'A','A · Stable RNA signature genes',names):
        title(f,'a',.048,.858,'RNA genes higher than in the sibling subtype')
        detail_signatures(f,[.149,.191,.299,.584],sig,focal,FOCUS_COLORS[d])
        text(f,.050,.138,'x · difference in mean log-normalized RNA expression',7.9,SUB)
    with layer(f,'B','B · Subtype pathway enrichment',names):
        title(f,'b',.547,.858,'GO biological processes')
        go_dots(f,[.762,.191,.153,.584],g,8,'GnBu' if d=='PBMC' else 'PuBu',paint_scale=True,scale_margin=.12)
        text(f,.549,.138,f'{meta["n_go"]} BH-significant terms · area reflects overlap count',7.9,SUB)
    return finish(f,names,header,name.replace(' ','_')+'_subtype_GO',preview,out)


def render_peaks(d,meta,peaks,examples,preview,out):
    name=DISPLAY[d]
    f=plt.figure(figsize=(14.2,8.7),facecolor='white')
    names={}
    focal=meta['focus']
    header=f'{name} | Peak evidence behind the {focal} panels'
    other='Intermediate B' if d=='PBMC' else 'PT_VCAM1'
    labels=[f'{p.target} · {p.peak_label}'+('*' if p.motif_hit else '') for p in peaks.itertuples()]
    n=len(peaks)
    with layer(f,'Header','Title',names):
        frame(f,header,f'{n} exact hg38 intervals · readouts in the focal cohorts and the two selected frozen matches')
    with layer(f,'A','A · Peak detection fractions',names):
        title(f,'a',.046,.858,'Exact ATAC peak detection by subtype')
        ax=f.add_axes([.152,.204,.305,.579])
        at=peaks[['focal_ATAC_detection','sibling_ATAC_detection']].to_numpy()
        y=np.arange(n)
        ax.hlines(y,at.min(1),at.max(1),lw=1.5,color='#CAD5DB')
        for i,cc in enumerate((FOCUS_COLORS[d],'#9A7BA2' if d=='PBMC' else '#AF746D')):
            ax.scatter(at[:,i],y,fc=cc,ec='white',lw=.65,s=31,zorder=3)
        ax.set(xlim=(0,1),ylim=(n-.5,-.5),yticks=y,xticks=[0,.25,.5,.75,1])
        ax.set_yticklabels(labels)
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        axis_style(ax,xgrid=True)
        text(f,.051,.145,'● '+focal,8.2,FOCUS_COLORS[d])
        text(f,.162,.145,'● '+other,8.2,'#9A7BA2' if d=='PBMC' else '#AF746D')
    with layer(f,'B','B · Exact peaks and matched RNA counts',names):
        title(f,'b',.528,.858,'Selected-query readouts')
        ax=f.add_axes([.617,.204,.320,.579])
        labels_x=[]
        cases=examples.case.to_list()
        for i,c in enumerate(cases):
            labels_x.extend((f'{c} peak',f'{c} RNA UMI'))
            for j,row in enumerate(peaks.itertuples(index=False)):
                hit=getattr(row,f'{c}_ATAC')
                umi=getattr(row,f'{c}_RNA')
                for z,value in ((0,'+' if hit else '·'),(1,str(umi))):
                    active=hit if z==0 else umi>0
                    ax.add_patch(Rectangle((2*i+z-.40,j-.40),.8,.8,
                                           fc=('#DCEBE7' if z==0 else '#E4EAF2') if active else '#F4F7F7',lw=0))
                    ax.text(2*i+z,j,value,ha='center',va='center',fontsize=8.1,
                            color=M_COLORS[i] if active else '#70818B',weight='bold' if active else 'normal')
        ax.set(xlim=(-.5,3.5),ylim=(n-.5,-.5),yticks=y,xticks=np.arange(4))
        ax.set_xticklabels(labels_x,fontsize=7.6)
        ax.set_yticklabels(labels,fontsize=7.65)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        text(f,.531,.145,'+ · exact peak detected     · · exact peak undetected',7.75,SUB)
        text(f,.531,.124,'RNA counts repeat for multiple peaks linked to the same gene.',7.75,SUB)
    with layer(f,'Notes','Coordinate and scope notes',names):
        rule(f,.105)
        text(f,.046,.074,'* A motif sequence hit is a predicted binding site. Peak detection and RNA counts are observed in separate assays.',
             7.8,SUB)
    return finish(f,names,header,name.replace(' ','_')+'_KG_peak_evidence',preview,out)


def finish(f,names,header,stem,preview,out):
    out=out/f'{stem}.svg'
    save_layers(f,out,names,header)
    if preview:
        f.savefig(preview/f'{stem}.png',dpi=105)
    plt.close(f)
    print(out,flush=True)
    return out


def render(inputs, out, preview=None):
    data = json.loads((inputs/'atlas_data.json').read_text())
    for dataset, meta in data.items():
        focus = meta['focus']
        go = pd.read_csv(inputs/f'{dataset}_subtype_GO.csv').query('subtype == @focus')
        signatures = pd.read_csv(inputs/f'{dataset}_subtype_signatures.csv')
        main_cases = pd.read_csv(inputs/f'{dataset}_main_cases.csv')
        main_network = pd.read_csv(inputs/f'{dataset}_main_network.csv')
        cases = pd.read_csv(inputs/f'{dataset}_matched_examples.csv')
        branches = pd.read_csv(inputs/f'{dataset}_target_network.csv')
        peaks = pd.read_csv(inputs/f'{dataset}_peak_readout.csv')
        render_main(dataset, meta, main_network, main_cases, go, signatures, preview, inputs, out)
        render_network(dataset, meta, branches, peaks, preview, out)
        render_go(dataset, meta, go, signatures, preview, out)
        render_peaks(dataset, meta, peaks, cases, preview, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('results/figure_data'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'svg.hashsalt': 'sckgalign-72'})
    render(args.inputs, args.out, args.preview)
