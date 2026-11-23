"""Prepare current Fig. 2 as editable objects for import into Keynote.

This script writes a temporary PPTX interchange file, not a native .key file.
Open that file in Keynote and copy its editable objects into the existing Figure 2
page of the paper's native figure document. Preserve the page's source notes, save
the same .key file, and export a PDF for visual QA. The native document belongs in
GPB_submission/Figures, outside the LaTeX ZIP.
Labels and vector paths remain editable; original illustrations are separate images.

Use the drawing environment for capture and --pptx-python for a Python with
python-pptx if needed. Example:
  python prepare_measurement_keynote.py --work-dir /tmp/figure-keynote
"""
from pathlib import Path
import argparse
import json
import re
import subprocess
import sys


def capture(work):
    import hashlib
    import matplotlib
    import matplotlib.colors as colors
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Ellipse
    from matplotlib.text import Text
    import draw_measurement_overview as drawing

    fig=drawing.draw_figure();fig.canvas.draw();renderer=fig.canvas.get_renderer()
    pxw,pxh=fig.bbox.width,fig.bbox.height
    scale=1430/pxw;point_scale=1430/(fig.get_figwidth()*72)
    work.mkdir(parents=True,exist_ok=True)
    def rgb(c):return colors.to_hex(c).lstrip('#').upper()
    def point(x,y):return [float(x*scale),float((pxh-y)*scale)]
    def path(p):
        segments=[]
        for vv,code in p.iter_segments(curves=True,simplify=False):
            segments.append([int(code),[point(*vv[i:i+2]) for i in range(0,len(vv),2)]])
        return segments
    originals={hashlib.sha256(drawing.artwork(k).tobytes()).hexdigest():k for k in drawing.ART}
    cache=Path(matplotlib.get_cachedir())/'perturbation_review_irasutoya'
    objects=[]
    ax=fig.axes[0]
    children=sorted([*ax.get_children(),*fig.texts],key=lambda x:x.get_zorder())
    for item in children:
        if not item.get_visible():continue
        if isinstance(item,AxesImage):
            key=originals[hashlib.sha256(item.get_array().tobytes()).hexdigest()]
            x0,x1,y0,y1=item.get_extent();p0=ax.transData.transform((x0,y0));p1=ax.transData.transform((x1,y1))
            top=point(p0[0],p1[1])
            objects.append({'kind':'image','name':f'Irasutoya {key}','source':str(cache/f'{key}.png'),
                            'box':[*top,float((p1[0]-p0[0])*scale),float((p1[1]-p0[1])*scale)]})
        elif isinstance(item,Text) and item.get_text():
            box=item.get_window_extent(renderer)
            objects.append({'kind':'text','text':item.get_text(),'box':[*point(box.x0,box.y1),box.width*scale,box.height*scale],
                            'font':'Helvetica Neue','size':item.get_fontsize()*point_scale,
                            'bold':item.get_fontweight()=='bold','align':item.get_ha(),'color':rgb(item.get_color())})
        elif isinstance(item,FancyArrowPatch):
            paths,fill=item._get_path_in_displaycoord()
            if not isinstance(fill,list):paths,fill=[paths],[fill]
            objects.append({'kind':'path','name':'Prediction or acquisition arrow',
                            'paths':[{'segments':path(p),'filled':bool(f)} for p,f in zip(paths,fill)],
                            'color':rgb(item.get_edgecolor()),'width':item.get_linewidth()*point_scale})
        elif isinstance(item,Ellipse):
            objects.append({'kind':'path','name':'Held-out boundary' if item.get_linestyle()!='solid' else 'Selected condition',
                            'paths':[{'segments':path(item.get_transform().transform_path(item.get_path())),'filled':False}],
                            'color':rgb(item.get_edgecolor()),'width':item.get_linewidth()*point_scale,
                            'dash':item.get_linestyle()!='solid'})
        elif isinstance(item,Line2D):
            objects.append({'kind':'path','name':'RNA symbol or relation line',
                            'paths':[{'segments':path(item.get_transform().transform_path(item.get_path())),'filled':False}],
                            'color':rgb(item.get_color()),'width':item.get_linewidth()*point_scale})
    scene={'width':1430,'height':pxh*scale,'objects':objects,'artwork':drawing.ART,
           'source':'draw_measurement_overview.py','description':'Figure 2: Measurements, experimental choices and biological readouts.'}
    (work/'scene.json').write_text(json.dumps(scene,indent=2)+'\n')
    return scene


def write_pptx(scene_path,dest):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR,PP_ALIGN
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Pt

    scene=json.loads(Path(scene_path).read_text())
    prs=Presentation();prs.slide_width=Pt(scene['width']);prs.slide_height=Pt(scene['height'])
    slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor(255,255,255)
    def el(tag,**attrs):
        e=OxmlElement(tag)
        for k,v in attrs.items():e.set(k,str(v))
        return e
    def xy(parent,p):parent.append(el('a:pt',x=round(p[0]),y=round(p[1])))
    def run(p,txt,item,math=False,sub=False):
        r=p.add_run();r.text=txt;r.font.name='STIXGeneral' if math else item['font'];r.font.size=Pt(item['size']*(.7 if sub else 1))
        r.font.bold=item['bold'];r.font.italic=math and txt not in (' + ','*');r.font.color.rgb=RGBColor.from_string(item['color'])
        if sub:r._r.get_or_add_rPr().set('baseline','-25000')
    def math_runs(p,s,item):
        if s=='P_*':run(p,'P',item,True);run(p,'*',item,True,True);return
        for part in re.split(r'(\+)',s):
            if part:run(p,' + ' if part=='+' else part,item,True)
    for i,item in enumerate(scene['objects']):
        if item['kind']=='image':
            x,y,w,h=item['box'];shape=slide.shapes.add_picture(item['source'],Pt(x),Pt(y),Pt(w),Pt(h));shape.name=item['name']
        elif item['kind']=='text':
            x,y,w,h=item['box'];pad=6
            dx=0 if item['align']=='left' else 2*pad if item['align']=='right' else pad
            shape=slide.shapes.add_textbox(Pt(x-dx),Pt(y-pad),Pt(w+2*pad),Pt(h+2*pad));shape.name='Label: '+item['text'].replace('$','').replace('\n',' / ')
            frame=shape.text_frame;frame.clear();frame.word_wrap=False;frame.auto_size=None
            frame.margin_left=frame.margin_right=frame.margin_top=frame.margin_bottom=0;frame.vertical_anchor=MSO_ANCHOR.MIDDLE
            for j,line in enumerate(item['text'].split('\n')):
                p=frame.paragraphs[0] if j==0 else frame.add_paragraph()
                p.alignment={'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT}.get(item['align'],PP_ALIGN.CENTER)
                p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=Pt(item['size']*1.2)
                for k,part in enumerate(re.split(r'\$(.*?)\$',line)):
                    if not part:continue
                    if k%2:math_runs(p,part,item)
                    else:run(p,part,item)
        else:
            coords=[p for sub in item['paths'] for code,points in sub['segments'] if code!=79 for p in points]
            x0=min(p[0] for p in coords);y0=min(p[1] for p in coords);x1=max(p[0] for p in coords);y1=max(p[1] for p in coords)
            w=max(x1-x0,.01);h=max(y1-y0,.01)
            shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(x0),Pt(y0),Pt(w),Pt(h));shape.name=item['name']
            sp=shape._element.spPr
            for n in list(sp):
                if n.tag.endswith(('}prstGeom','}custGeom')):sp.remove(n)
            geom=el('a:custGeom');geom.extend([el('a:avLst'),el('a:gdLst'),el('a:ahLst'),el('a:cxnLst'),el('a:rect',l='l',t='t',r='r',b='b')]);lst=el('a:pathLst');geom.append(lst)
            unit=1000
            for sub in item['paths']:
                pp=el('a:path',w=round(w*unit),h=round(h*unit),fill='norm' if sub['filled'] else 'none',stroke='1',extrusionOk='0')
                for code,points in sub['segments']:
                    pts=[[(p[0]-x0)*unit,(p[1]-y0)*unit] for p in points]
                    tag={1:'a:moveTo',2:'a:lnTo',3:'a:quadBezTo',4:'a:cubicBezTo',79:'a:close'}[code];node=el(tag)
                    if code!=79:
                        for p in pts:xy(node,p)
                    pp.append(node)
                lst.append(pp)
            sp.insert(1,geom)
            # Suppress imported theme effects on scientific relations.
            effect_list=el('a:effectLst');sp.append(effect_list)
            for ref in shape._element.xpath('.//a:effectRef'):ref.set('idx','0')
            shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(item['color']);shape.line.color.rgb=RGBColor.from_string(item['color']);shape.line.width=Pt(item['width'])
            line=sp.get_or_add_ln();line.set('cap','rnd')
            if item.get('dash'):line.append(el('a:prstDash',val='dash'))
    slide.notes_slide.notes_text_frame.text=scene['description']+'\nEditable source: text labels, vector relations and original image objects.\nIllustrations © Takashi Mifune / Irasutoya; their terms are separate from the author-code MIT license.\n'+'\n'.join(dict.fromkeys(v['page'] for v in scene['artwork'].values()))+'\nhttps://www.irasutoya.com/p/terms.html'
    # Keynote requires the notes-master ID as well as its relationship.
    # python-pptx creates the relation when notes_slide is first accessed.
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.oxml.ns import qn
    rid=next(r.rId for r in prs.part.rels.values() if r.reltype==RT.NOTES_MASTER)
    masters=el('p:notesMasterIdLst');entry=el('p:notesMasterId')
    entry.set(qn('r:id'),rid);masters.append(entry)
    prs._element.insert(1,masters)
    prs.save(dest)
    return {'slides':1,'text_objects':sum(x['kind']=='text' for x in scene['objects']),
            'vector_objects':sum(x['kind']=='path' for x in scene['objects']),
            'image_objects':sum(x['kind']=='image' for x in scene['objects'])}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path);parser.add_argument('--work-dir',type=Path)
    parser.add_argument('--pptx-python',default=sys.executable)
    parser.add_argument('--pptx-stage',type=Path)
    args=parser.parse_args()
    if args.pptx_stage:
        print(json.dumps(write_pptx(args.pptx_stage,args.out)));sys.exit()
    if not args.work_dir:parser.error('--work-dir is required')
    work=args.work_dir.resolve();capture(work)
    res=subprocess.run([args.pptx_python,__file__,'--pptx-stage',str(work/'scene.json'),'--out',str(work/'interchange.pptx')],capture_output=True,text=True,check=True)
    (work/'object_counts.json').write_text(res.stdout)
    print(f'Open {work / "interchange.pptx"} in Keynote; update the existing Figure 2 page, save the same .key file, and export a PDF for inspection.')
