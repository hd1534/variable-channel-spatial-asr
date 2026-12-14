"""Draw the architecture figures of the meeting model and of H, C2, C3, GSS and C4 (C4 on this page only).

    python3 docs/make_architecture.py

Writes ``docs/model-architecture.html`` and replaces the figures between the ``ARCH`` markers of ``docs/index.html``
(copy that file to the submission afterwards).  Shapes and parameter counts are those of ``meeting/model.py``,
``meeting/asr.py`` and ``trackc2/model.py``.
"""
import html
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
E=html.escape
class G:
    n=0
    def __init__(s,w,h,label):
        G.n+=1; s.w,s.h,s.o,s.label,s.key=w,h,[],label,f'ah{G.n}'
    live=False  # set by overview(live=True) for the interactive architecture.html; never in the submission figures
    def raw(s,t): s.o.append(t)
    def on(s,cls,key=''):
        if s.live: s.o.append(f'<g class="{cls}"'+(f' data-id="{key}"' if key and cls!='col' else '')+(f' data-col="{key}"' if cls=='col' else '')+'>')
    def off(s):
        if s.live: s.o.append('</g>')
    def box(s,cx,y,w,h,lines,c='op',fs=13):
        s.o.append(f'<rect x="{cx-w/2}" y="{y}" width="{w}" height="{h}" rx="6" class="{c}"/>')
        lines=[lines] if isinstance(lines,str) else lines
        lh=fs+4; y0=y+h/2-(len(lines)-1)*lh/2+fs*.36
        for i,l in enumerate(lines):
            small=i>0
            s.o.append(f'<text x="{cx}" y="{y0+i*lh:.1f}" text-anchor="middle" font-size="{fs-1 if small else fs}" class="{"mono" if small else "b"}">{E(l)}</text>')
    def txt(s,x,y,t,fs=12,a='start',c=''):
        s.o.append(f'<text x="{x}" y="{y}" font-size="{fs}" text-anchor="{a}" class="{c}">{E(t)}</text>')
    def line(s,*p,arrow=True,c='ln'):
        d='M'+' L'.join(f'{x} {y}' for x,y in p)
        s.o.append(f'<path d="{d}" class="{c}"'+(' marker-end="url(#@)"' if arrow else '')+'/>')
    def plus(s,x,y,t='+',r=11):
        s.o.append(f'<circle cx="{x}" cy="{y}" r="{r}" class="plus"/><text x="{x}" y="{y+5}" text-anchor="middle" font-size="16">{t}</text>')
    def frame(s,x,y,w,h,t='',c='fr'):
        s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" class="{c}"/>')
        if t: s.txt(x+w-10,y+20,t,14,'end','b')
    # pre-norm residual sublayers, drawn upwards from y (bottom); returns y of the top output
    def block(s,cx,y,w,subs,tag,key=''):
        top=y-len(subs)*122-16
        s.on('hit',key); s.frame(cx-w/2-30,top,w+60,y-top)
        s.txt(cx+w/2+22,top+20,tag,12.5,'end','b'); s.off()
        for i,(name,dim,c) in enumerate(subs):
            b=y-14 if False else y
            s.line((cx,y),(cx,y-18),arrow=True)
            s.on('hit',f'{key}.ln{i}'); s.box(cx,y-42,w,24,'LayerNorm','ln0',12); s.off()
            s.line((cx,y-42),(cx,y-50))
            s.on('hit',f'{key}.{i}'); s.box(cx,y-92,w,42,[name,dim],c,13); s.off()
            s.line((cx,y-92),(cx,y-98))
            s.on('hit',f'{key}.add{i}'); s.plus(cx,y-109)
            s.line((cx,y-5),(cx-w/2-16,y-5),(cx-w/2-16,y-109),(cx-12,y-109),c='res'); s.off()
            y-=122
        s.line((cx,y+2),(cx,top),arrow=False)
        return top
    def svg(s):
        return f'<svg viewBox="-12 0 {s.w+24} {s.h}" role="img" aria-label="{E(s.label)}" style="min-width:{int(s.w*.72)}px"><defs><marker id="{s.key}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#333"/></marker></defs>'+''.join(s.o).replace('url(#@)',f'url(#{s.key})')+'</svg>'

figs=[]
# ---------- Fig 1
def head_card(i,x,w,y):
    """What one output head answers, as a picture (interactive page only): ``y`` is the card's top, 76 high."""
    import math
    C=('#3b7dd8','#e07b39','#3aa66a'); x0=x-w/2; o=[f'<rect x="{x0}" y="{y}" width="{w}" height="76" rx="6" style="fill:#fff;stroke:#bbb;stroke-width:1"/>']
    def tx(xx,yy,t,fs=11,c='#555',a='middle',wt=400): o.append(f'<text x="{xx}" y="{yy}" font-size="{fs}" text-anchor="{a}" fill="{c}" font-weight="{wt}">{E(t)}</text>')
    if i==0:  # who talks when
        for k,segs in enumerate(([(0,.3),(.65,.9)],[(.25,.55)],[(.5,.75)])):
            yy=y+14+k*13; tx(x0+12,yy+4,'ABC'[k],11,C[k],wt=700)
            o.append(f'<line x1="{x0+22}" y1="{yy}" x2="{x0+w-10}" y2="{yy}" stroke="#e6e6e6" stroke-width="7" stroke-linecap="round"/>')
            for a_,b_ in segs: o.append(f'<line x1="{x0+22+(w-32)*a_:.0f}" y1="{yy}" x2="{x0+22+(w-32)*b_:.0f}" y2="{yy}" stroke="{C[k]}" stroke-width="7" stroke-linecap="round"/>')
        tx(x,y+68,'누가 언제 말하나 (0.125초마다)')
    elif i==1:  # is this query a real talker
        for q in range(8):
            cx=x0+12+q*(w-24)/7; on=q<3
            o.append(f'<circle cx="{cx:.1f}" cy="{y+22}" r="5" fill="{C[q] if on else "#fff"}" stroke="{C[q] if on else "#bbb"}" stroke-width="1.2"/>')
            tx(cx,y+40,'✓' if on else '×',11,'#2e7d32' if on else '#aaa')
        tx(x,y+58,'진짜 사람인가',10.5); tx(x,y+71,'→ 인원 수',10.5)
    elif i==2:  # which way
        cx,cy,r=x,y+28,20; a=math.radians(50)
        o.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#bbb" stroke-width="1"/>')
        for k in range(36): kk=math.radians(k*10); o.append(f'<line x1="{cx+(r-3)*math.cos(kk):.1f}" y1="{cy-(r-3)*math.sin(kk):.1f}" x2="{cx+r*math.cos(kk):.1f}" y2="{cy-r*math.sin(kk):.1f}" stroke="#ccc" stroke-width="1"/>')
        o.append(f'<line x1="{cx}" y1="{cy}" x2="{cx+(r-4)*math.cos(a):.1f}" y2="{cy-(r-4)*math.sin(a):.1f}" stroke="{C[0]}" stroke-width="2"/><circle cx="{cx+(r+5)*math.cos(a):.1f}" cy="{cy-(r+5)*math.sin(a):.1f}" r="4" fill="{C[0]}"/>')
        o.append(f'<circle cx="{cx}" cy="{cy}" r="2.5" fill="#333"/>')
        tx(x,y+70,'어느 방향 (10° 칸 36개)',10.5)
    else:  # how far
        bx0,bx1,yy=x0+10,x0+w-10,y+30
        for k in range(9): xx=bx0+(bx1-bx0)*k/8; o.append(f'<line x1="{xx:.1f}" y1="{yy-4}" x2="{xx:.1f}" y2="{yy+4}" stroke="#bbb" stroke-width="1"/>')
        o.append(f'<line x1="{bx0}" y1="{yy}" x2="{bx1}" y2="{yy}" stroke="#bbb" stroke-width="1"/><circle cx="{bx0}" cy="{yy}" r="3" fill="#333"/>')
        xx=bx0+(bx1-bx0)*4.5/8; o.append(f'<rect x="{bx0+(bx1-bx0)*4/8:.1f}" y="{yy-5}" width="{(bx1-bx0)/8:.1f}" height="10" style="fill:{C[0]};fill-opacity:.35;stroke:none"/><circle cx="{xx:.1f}" cy="{yy-12}" r="4" fill="{C[0]}"/>')
        tx(bx0,yy+16,'0.4',9.5,'#888'); tx(bx1,yy+16,'5 m',9.5,'#888')
        tx(x,y+70,'얼마나 먼가 (8칸)',10.5)
    return ''.join(o)


def overview(live=False, summaries=None, asr=None):
    """Fig. 1.  With ``live`` (the interactive architecture.html only) every part is wrapped in a group carrying the id
    the page explains it by, each tower can be folded into one box that the page moves into place, and the lines between
    towers are left for the page to draw; without it the output is exactly the figure of the submission page.
    ``asr`` (live only): the text of meeting_h's legend line; adds its ASR tower on the left, whose tokens a join the sum."""
    g=G(1560,1260,'전체 구조'); g.live=live
    P,V,F,D=170,660,990,1340
    L={'P':P,'V':V,'F':F,'D':D}  # what the page needs to lay the figure out again (live only)
    def wire(key,name,arrow=True,label=None):  # a line between towers: the page draws it for the current folding
        g.raw(f'<g class="hit" data-id="{key}" data-wire="{name}"><path class="ln"'+(' marker-end="url(#@)"' if arrow else '')+'/>')
        if label: g.txt(0,0,*label)
        g.raw('</g>')
    # position
    g.on('col','pos')
    for (cx,l,sz),k in zip(((75,['PHAT 지연 무늬','[B,12,T,57] ⊕ 좌표차 2'],150),(240,['원래 값','위상80 · 차40 · 크기40'],160),(400,['SRP 방향 지도','[B,T,36]'],130)),('pos.gcc','pos.raw','pos.srp')):
        g.on('hit',k); g.box(cx,1130,sz,50,l,'fix',12.5); g.off()
    g.on('hit','pos.audio'); g.txt(235,1235,'마이크 4개 오디오 [B, 4, S]',14,'middle','b'); g.off()
    g.line((235,1220),(235,1205),(75,1205),(75,1182)); g.line((235,1205),(240,1205),(240,1182)); g.txt(400,1200,'PHAT + 좌표에서',11,'middle','mono'); g.line((152,1155),(160,1155)) if False else None
    g.on('hit','pos.pair_in'); g.box(75,1045,140,46,['pair_in  MLP + LN','59→128→128'],'pos',12.5); g.off()
    g.on('hit','pos.raw_in'); g.box(240,1045,160,46,['raw_in MLP ×3 (합)','가린 종류는 학습 벡터'],'pos',12); g.off()
    g.on('hit','pos.srp_in'); g.box(400,1045,120,46,['srp_in  MLP','36→256→256'],'pos',12.5); g.off()
    for x in (75,240,400): g.line((x,1130),(x,1093))
    g.on('hit','pos.add'); g.plus(P,1008); g.off(); g.line((75,1045),(75,1008),(P-12,1008)); g.line((240,1045),(240,1008),(P+12,1008))
    g.line((P,997),(P,981)); g.on('hit','pos.cls'); g.box(P,945,210,36,['concat CLS (학습 128)'],'pos',12.5); g.txt(P+112,968,'[B·T, 13, 128]',11.5,c='mono'); g.off()
    g.line((P,945),(P,928),arrow=False)
    t=g.block(P,928,190,[('쌍 어텐션  4 heads','13×13, Q K V: 128→128','att'),('FFN','128→512→128','ffn')],'2× Pair Block',key='pos.pair')
    g.line((P,t),(P,t-18)); g.on('hit','pos.pair_out'); g.box(P,t-58,200,40,['CLS만 → LN → Linear','128→256'],'pos',12.5); g.off(); g.line((P,t-58),(P,t-72)); y=t-83; g.on('hit','pos.add2'); g.plus(P,y); g.off()
    g.line((400,1045),(400,y),(P+12,y))
    g.line((P,y-11),(P,y-24),arrow=False)
    t=g.block(P,y-24,190,[('시간 자기 어텐션 + RoPE','T×T, 8 heads × 32','att'),('FFN','256→1024→256','ffn')],'3× Space Block',key='pos.space')
    g.line((P,t),(P,t-12)); g.on('hit','pos.norm'); g.box(P,t-36,250,24,'LayerNorm · 쌍이 없으면 벡터 하나','ln0',11.5); g.off(); sy=t-52
    L['full']={'pos':(-14,t-36,484,1206)}; L['sy']=sy
    if live:
        g.line((P,t-36),(P,sy),arrow=False)
        g.on('tr hit','pos.tokaz'); g.box(400,sy+36,150,44,['보조: 토큰 방위','Linear 256→36'],'loss',12); g.line((300,sy),(300,sy+58),(324,sy+58)); g.off(); g.off()
        wire('pos.out','s',label=('위치 토큰 s  [B, T, 256]',13,'middle','b'))
    else:
        g.line((P,t-36),(P,t-52),arrow=False)
        g.line((P,sy),(845,sy),(845,995),(F-12,1003)); g.txt(470,sy-8,'위치 토큰 s  [B, T, 256]',13,'middle','b')
        g.box(400,sy+36,150,44,['보조: 토큰 방위','Linear 256→36'],'loss',12); g.line((300,sy),(300,sy+58),(324,sy+58))
    # voice
    g.on('col','voi')
    g.on('hit','voi.ecapa'); g.box(585,1130,150,50,['ECAPA-TDNN ❄','[B,W,192]→[B,T,192]'],'frz',12); g.off()
    g.on('hit','voi.mel'); g.box(740,1130,140,50,['log-mel 40','[B,T,8·40=320]'],'fix',12.5); g.off()
    g.on('hit','voi.audio'); g.txt(660,1235,'기준 마이크 1개 [B, S]',14,'middle','b'); g.off(); g.line((660,1220),(660,1205),(585,1205),(585,1182)); g.line((660,1205),(740,1205),(740,1182))
    g.on('hit','voi.ecapa_in'); g.box(585,1045,140,46,['ecapa_in','Linear 192→256 + LN'],'voi',12); g.off(); g.on('hit','voi.mel_in'); g.box(740,1045,140,46,['mel_in','Linear 320→256 + LN'],'voi',12); g.off()
    g.line((585,1130),(585,1093)); g.line((740,1130),(740,1093)); g.on('hit','voi.add'); g.plus(V,1008); g.off(); g.line((585,1045),(585,1008),(V-12,1008)); g.line((740,1045),(740,1008),(V+12,1008))
    g.line((V,997),(V,981)); g.on('hit','voi.voice_in'); g.box(V,941,180,40,['voice_in','GELU → Linear 256→256'],'voi',12.5); g.off(); g.line((V,941),(V,925)); g.on('tr hit','voi.mask'); g.box(V,889,210,36,['가린 토큰 → 학습 벡터 256','(학습 때만)'],'msk',12); g.off(); g.line((V,889),(V,872),arrow=False)
    t=g.block(V,872,190,[('시간 자기 어텐션 + RoPE','T×T, 8 heads × 32','att'),('FFN','256→1024→256','ffn')],'1× Voice Block',key='voi.block')
    g.line((V,t),(V,t-12)); g.on('hit','voi.norm'); g.box(V,t-36,190,24,'LayerNorm','ln0',12); g.off(); g.off()
    L['full']['voi']=(498,t-36,811,1206)
    if live: wire('voi.out','v',label=('목소리 토큰 v  [B, T, 256]',13,'middle','b'))
    else:
        g.line((V,t-36),(V,t-56),(815,t-56),(815,1013),(F-12,1011))
        g.txt(700,t-66,'목소리 토큰 v  [B, T, 256]',13,'middle','b')
    # fusion
    g.on('col','fus')
    g.on('hit','fus.energy'); g.box(F,1130,150,50,['토큰 음량','[B,T,1]'],'fix',12.5); g.off(); g.on('hit','fus.energy_in'); g.box(F,1045,140,46,['energy_in','Linear 1→256'],'fus',12.5); g.off(); g.line((F,1205),(F,1182)); g.on('hit','fus.audio'); g.txt(F,1222,'기준 마이크',13,'middle'); g.off(); g.line((F,1130),(F,1093)); g.line((F,1045),(F,1020)); g.on('hit','fus.add'); g.plus(F,1008); g.txt(F+18,1004,'s + v + e + a' if asr else 's + v + e',12.5,c='mono'); g.off(); g.line((F,997),(F,978),arrow=False)
    t=g.block(F,978,190,[('시간 자기 어텐션 + RoPE','T×T, 8 heads × 32','att'),('FFN','256→1024→256','ffn')],'3× Fusion Block',key='fus.block')
    g.line((F,t),(F,t-12)); g.on('hit','fus.norm'); g.box(F,t-36,190,24,'LayerNorm','ln0',12); g.off()
    if not live: g.off()
    hy=t-70; g.line((F,t-36),(F,hy),arrow=False); g.on('hit','fus.H'); g.txt(F-10,hy+18,'H [B, T, 256]',12.5,'end','mono'); g.off()
    L['full']['fus']=(858,t-36,1122,1206); L['hy']=hy
    g.on('tr hit','fus.contrast'); g.box(F-72,hy-72,116,44,['보조: 대조','Linear 256→128'],'loss',12); g.line((F,hy-10),(F-72,hy-10),(F-72,hy-26)); g.off()
    if live: g.off(); wire('fus.kv','kv',label=('K, V',12.5,'start','mono'))
    # decoder
    g.on('col','dec')
    g.on('hit','dec.queries'); g.box(D,1130,220,50,['화자 질의 8개 (학습)','nn.Parameter [8, 256]'],'dec',12.5); g.off(); g.line((D,1130),(D,1110),arrow=False)
    t=g.block(D,1110,200,[('교차 어텐션  Q=질의, K·V=H','8×T, 8 heads × 32','att2'),('질의 자기 어텐션','8×8, 8 heads × 32','att'),('FFN','256→1024→256','ffn')],'4× Decoder Block',key='dec.block')
    cy=1110-71; L['cy']=cy
    if not live:
        g.line((F,hy),(1150,hy),(1150,cy),(D-102,cy)); g.txt(1158,cy-8,'K, V',12.5,c='mono')
    g.line((D,t),(D,t-14)); g.on('hit','dec.norm'); g.box(D,t-38,200,24,'LayerNorm','ln0',12); g.off(); g.off()
    L['full']['dec']=(1208,t-38,1472,1190)
    by=t-62; hy2=by-100; L['by'],L['hy2']=by,hy2
    xs=(1120,1265,1375,1480); L['head0']=xs[0]-87
    if live: wire('dec.q','q',arrow=False); g.raw('<g data-top="1">')
    else: g.line((D,t-38),(D,by),arrow=False)
    g.on('hit','dec.q'); g.txt(D+8,by+14,'q [B,8,256]',12,c='mono'); g.off()
    g.line((D,by),(1160,by),arrow=False); g.line((D,by),(1480,by),arrow=False)
    heads=[(xs[0],170,['활동: query_out(q)·Fᵀ','(8×256)(256×T)']),(xs[1],100,['존재','256→1']),(xs[2],100,['방위','256→36']),(xs[3],95,['거리','256→8'])]
    hk=('head.act','head.exist','head.az','head.dist')
    for i,(x,w,l) in enumerate(heads):
        g.on('hit',hk[i]); g.box(x,hy2,w,46,l,'dec',12.5); g.off(); g.line((x+40 if i==0 else x,by),(x+40 if i==0 else x,hy2+48))
    if not live:
        g.line((F,hy),(F,hy2+23),(xs[0]-87,hy2+23)); g.txt(F+2,hy2-6,'frame_out 256→256',11,'middle','mono')
    outs=['[B, 8, T]','[B, 8]','[B, 8, 36]','[B, 8, 8]']
    for (x,w,_),o in zip(heads,outs):
        g.line((x,hy2),(x,hy2-16)); g.txt(x,hy2-22,o,12,'middle','mono')
    ly=hy2-95-(84 if live else 0)  # the interactive page puts a small picture of what each head answers between head and loss
    if live:
        for i,(x,w,_) in enumerate(heads):
            g.on('hit',hk[i]); g.raw(head_card(i,x,w,hy2-114)); g.off()
    lk=('loss.act','loss.exist','loss.az','loss.dist')
    for i,((x,w,_),l) in enumerate(zip(heads,(['2·BCE + dice'],['BCE'],['0.3·CE'],['0.1·CE']))):
        g.on('tr hit',lk[i]); g.line((x,hy2-38),(x,ly+36)); g.box(x,ly-62,w,30,l,'loss',12.5); g.off()
    g.on('tr hit','loss.match'); g.box(1292,ly,490,34,['헝가리안 짝짓기: 비용은 활동·존재만: 2·BCE + 2·dice − 존재 확률 (층마다)'],'loss',12.5)
    for x,_,_ in heads: g.line((x,ly),(x,ly-30))
    g.off()
    if live: g.raw('</g>'); wire('head.frame_out','fo',label=('frame_out 256→256',11,'middle','mono'))
    if asr:  # meeting_h: the frozen ASR encoder, drawn on its own and moved to the left by the page
        A=1800; g.on('col','asr')
        g.on('hit','h.ref'); g.txt(A,1235,'기준 마이크 1개 [B, S]',14,'middle','b'); g.off(); g.line((A,1220),(A,1182))
        g.on('hit','h.mel'); g.box(A,1130,220,50,['log-mel 128 (Whisper 방식)','[B, 128, 100프레임/초]'],'fix',12.5); g.off(); g.line((A,1130),(A,1093))
        g.on('hit','h.stem'); g.box(A,1045,290,46,['conv2d ×3 (3×3, stride 2) → Linear','시간 ÷8 → 초당 약 13토큰 · 폭 1024'],'frz',12); g.off(); g.line((A,1045),(A,1022))
        g.on('hit','h.enc')
        for k in range(1,25):
            y=1018-16*k; tap=k in H_TAPS
            g.raw(f'<rect x="{A-110}" y="{y}" width="150" height="13" rx="2" class="frz"'+(' style="stroke:#d35400;stroke-width:2"' if tap else '')+'/>')
        g.raw(f'<text transform="translate({A-124} {1018-16*12.5}) rotate(-90)" font-size="12.5" text-anchor="middle">Transformer 24층 ❄ · 폭 1024 · 16헤드 · FFN 4096</text>')
        g.off()
        g.on('hit','h.taps')
        for k in H_TAPS:
            y=1018-16*k+6.5; g.raw(f'<line x1="{A+40}" y1="{y}" x2="{A+120}" y2="{y}" stroke="#d35400" stroke-width="1.4"/>'); g.txt(A+48,y-3,f'h{k}',11,c='mono')
        g.line((A+120,1018-16*2+6.5),(A+120,588))
        g.box(A,540,290,46,['6개 층 · 토큰마다 LayerNorm','초당 13 → 0.125초 토큰 (선형 보간)'],'fix',12); g.off()
        g.line((A,540),(A,522))
        g.on('hit','h.mix'); g.box(A,476,290,46,['층 가중합  Σ softmax(w)ₖ · hₖ','w 6개, 0에서 시작 → 처음 1/6씩'],'dec',12); g.off(); g.line((A,476),(A,458))
        g.on('hit','h.asr_in'); g.box(A,412,290,46,['asr_in  LN → Linear 1024→256','0에서 시작 → 처음 a = 0'],'dec',12); g.off()
        g.off()
        L['full']['asr']=(A-175,412,A+175,1206); L['A']=A
        wire('h.a','a',label=('ASR 토큰 a  [B, T, 256]',13,'middle','b'))
    # legend
    if live: g.raw('<g data-legend="1">')
    lx,ly0=520,40
    for i,(c,t) in enumerate((('fix','수식 (학습 없음)'),('frz','❄ 동결'),('pos','위치'),('voi','목소리'),('fus','음량'),('dec','디코더'),('att','자기 어텐션'),('att2','교차 어텐션'),('ffn','FFN'),('loss','손실(학습 때만)'))):
        x=lx+(i%5)*150; yy=ly0+(i//5)*28
        g.raw(f'<rect x="{x}" y="{yy}" width="20" height="16" rx="3" class="{c}"/>'); g.txt(x+26,yy+13,t,12.5)
    g.txt(lx,ly0+80,'점선 화살표 = 잔차(residual)  ·  S = 오디오 표본 수, T = S/2000 토큰(0.125초)  ·  40초 학습: T=320, W=80  ·  B=12',12.5)
    g.txt(lx,ly0+104,asr or '학습 파라미터 10,879,371개  ·  동결 ECAPA 20,767,552개(따로)',12.5,c='b')
    if live: g.raw('</g>')
    if live:  # each tower folded into one box; the page puts it in place (drawn at the origin here)
        L['fold']={'pos':(380,200),'voi':(330,200),'fus':(240,200),'dec':(240,200)}
        L['gap']={'pos':14,'voi':47,'fus':86}; L['base']=1206; L['order']=['pos','voi','fus','dec']
        if asr: L['fold']['asr']=(300,200); L['gap'].update(asr=40,voi=90); L['order'].insert(0,'asr')
        for name,(x0,y0,x1,y1) in L['full'].items():
            title,lines,cls,*art=(summaries or {}).get(name,(name,[],'fix'))
            same=asr and name!='asr'  # meeting_h: the towers it shares with meeting_b say so, folded and open
            w,h=L['fold'][name]
            g.raw(f'<g class="colbox" data-col="{name}" data-id="col.{name}" tabindex="0" role="button" aria-label="{E(title)} 펼치기">')
            g.raw(f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" class="{cls} cb"/>')
            mid=w/2; top=32
            g.txt(mid,top,title,18,'middle','b')
            if art:  # a small picture of what the tower does, drawn in the box's own coordinates; the lines go under it
                g.raw(art[0])
                for i,l in enumerate(lines): g.txt(mid,h-38-(len(lines)-1-i)*20,l,12.5,'middle')
                g.txt(mid,h-14,'▾ 눌러서 펼치기',12.5,'middle','hintt')
            else:
                for i,l in enumerate(lines): g.txt(mid,top+30+i*23,l,12.5,'middle')
                g.txt(mid,top+30+len(lines)*23+12,'▾ 눌러서 펼치기',12.5,'middle','hintt')
            if same: g.raw(f'<rect x="{w-122}" y="-11" width="112" height="22" rx="11" style="fill:#fff;stroke:#888"/>'); g.txt(w-66,4,'Fig. 1과 같음',11.5,'middle','b')
            g.raw('</g>')
            g.raw(f'<g class="fold" data-col="{name}" role="button" tabindex="0" aria-label="접기"><rect x="{x0+2}" y="{y1+12}" width="62" height="24" rx="5" class="foldr"/>')
            g.txt(x0+33,y1+29,'▴ 접기',12.5,'middle','b'); g.raw('</g>')
            if same: g.raw(f'<g class="same" data-col="{name}">'); g.txt(x0+6,y1+64,'meeting_b (Fig. 1)와 같은 탑',12.5,'start','hintt'); g.raw('</g>')
    g.layout=L
    return g

figs.append(('전체 구조 (meeting_b)','각 탑은 아래에서 위로 흐릅니다. 모든 블록은 pre-norm 구조(x ← x + Dropout(0.1)(Sublayer(LN(x))))이며, 위치 토큰 s와 목소리 토큰 v는 같은 시각끼리 더합니다(concat 아님). 디코더의 네 출력 헤드는 4층이 공유합니다.',overview()))

# ---------- Fig 2 features
g=G(1500,800,'입력 특징 계산')
def chain(x,y,items,w=205,gap=34):
    for i,(l,c) in enumerate(items):
        cx=x+w/2+i*(w+gap); g.box(cx,y,w,62,l,c,12.5)
        if i: g.line((cx-w/2-gap,y+31),(cx-w/2-2,y+31))
def row(y,name): g.txt(10,y-10,name,14,c='b')
row(50,'① PHAT 지연 무늬 (pair_delays)')
chain(10,50,[(['STFT 512 / hop 250','[B,4,257,8T]'],'fix'),(['U = X / |X|','크기 제거'],'fix'),(['U_i · U_j* , 8프레임 평균','[B,257,T] × 12쌍'],'fix'),(['행렬곱 (57×257)(257×T)','지연 −14…+14, 0.5 간격'],'fix'),(['gcc [B,12,T,57]','100 Hz 미만·나이퀴스트 제외'],'fix'),(['concat [gcc×10, 좌표 차÷0.1 m]','[B,12,T,59]'],'pos')])
row(180,'② SRP 방향 지도 (direction_map)')
chain(10,180,[(['gcc [B,12,T,57]'],'fix'),(['방위 u_k 36개','τ = (p_j−p_i)·u·SR / c'],'fix'),(['τ 위치 선형 보간','[B,T,36] / 쌍'],'fix'),(['활성 쌍 평균','[B,T,36]'],'fix'),(['×10 → srp_in','36→256→256'],'pos')])
row(330,'③ 마이크 원래 값 (pair_raw): 세 종류가 나란히 나온다')
g.box(112,380,205,62,['STFT 512 / hop 250','[B,4,257,8T]'],'fix',12.5)
for i,(l1,l2,o1,o2) in enumerate((('U=X/|X|,  U_i·U_j* 8프레임 평균','[B,257,T] × 12쌍','멜 (40×257) 가중 평균','실수부 40 + 허수부 40 = 80'),('|X|² 8프레임 평균 → 멜 (40×257)','10·log10  [B,4,40,T]','L_i − L_j (±40 dB) ÷ 10','크기 차 40'),('위와 같은 L_j','최대 −60 dB에서 자름','마이크마다 평균 0 · 분산 1','절대 음량 40'))):
    yy=330+10+i*58
    g.box(450,yy,270,46,[l1,l2],'fix',12); g.box(800,yy,250,46,[o1,o2],'fix',12); g.line((215,411),(285,411),(285,yy+23),(313,yy+23)); g.line((586,yy+23),(673,yy+23)); g.line((926,yy+23),(1010,yy+23),(1010,411),(1048,411),arrow=(i==0))
g.box(1155,380,210,62,['concat  [B,12,T,160]','nolevel은 절대 음량 40을 안 씀'],'pos',12)
row(580,'④ log-mel (기준 마이크)')
chain(10,580,[(['STFT |X|²','[B,257,8T]'],'fix'),(['멜 (40×257) · log','[B,40,8T]'],'fix'),(['최대 −60 dB에서 자름','녹음마다 평균 0, 분산 1'],'fix'),(['8프레임 묶기','[B,T,320]'],'voi')])
row(700,'⑤ ECAPA (기준 마이크, 동결)')
chain(10,700,[(['1.5초 창, 0.5초 간격','[B·W, 24000]'],'fix'),(['Fbank 80, 창마다 평균 빼기','[B·W, 80, 151]'],'frz'),(['ECAPA-TDNN ❄','Fig. 6'],'frz'),(['L2 정규화','[B,W,192]'],'frz'),(['실제 시각 선형 보간','[B,T,192]'],'voi')])
figs.append(('입력 특징: 수식과 행렬 크기','모두 float32로 계산하며 기울기가 흐르지 않습니다. STFT는 Hann 창 512, hop 250이며 8프레임이 토큰 하나(0.125초)입니다. 12쌍은 순서쌍(i≠j)이므로 (i,j)와 (j,i)를 모두 포함합니다.',g))

# ---------- Fig 3 pair attention
g=G(1500,560,'쌍 어텐션')
g.txt(10,24,'시각 t 하나에서 마이크 쌍 12개 + CLS를 섞는다 (그림은 마이크 0·1만 켜진 M=2)',14,c='b')
steps=[(['x  [B,12,T,128]','pair_in + raw_in'],'pos'),(['cat CLS','[B,13,T,128]'],'pos'),(['permute + reshape','[B·T,13,128]'],'pos'),(['Pair Block ×2','keep 마스크 [B·T,13]'],'att'),(['x[:, 0]  (CLS)','[B·T,128]'],'pos'),(['reshape','[B,T,128]'],'pos'),(['LN, Linear','[B,T,256]'],'pos')]
for i,(l,c) in enumerate(steps):
    cx=95+i*210; g.box(cx,50,176,56,l,c,12.5)
    if i: g.line((cx-122,78),(cx-90,78))
names=['CLS']+[f'{i}→{j}' for i in range(4) for j in range(4) if i!=j]
on={'CLS','0→1','1→0'}
ox,oy,c0=110,190,24
for a,n in enumerate(names):
    g.txt(ox-6,oy+a*c0+16,n,11,'end','mono'); g.raw(f'<text transform="translate({ox+a*c0+15},{oy-6}) rotate(-50)" font-size="11" class="mono">{n}</text>')
    for b,m in enumerate(names):
        f='#2f6fb0' if m in on else '#e6e6e6'
        g.raw(f'<rect x="{ox+b*c0}" y="{oy+a*c0}" width="{c0-2}" height="{c0-2}" fill="{f}" style="{"stroke:#e0301e;stroke-width:3" if a==0 and m in on else "stroke:#fff"}"/>')
g.txt(ox,oy+13*c0+22,'어텐션 13×13: 열 = K(읽히는 쪽). 회색 열은 꺼진 마이크라 읽히지 않는다.',12.5)
g.txt(520,185,'내부 행렬 (헤드 4개, 헤드 폭 32)',14,c='b')
for i,l in enumerate(('Q = LN(x)·W_q      (13×128)(128×128) → 4 × [13×32]','[K ; V] = LN(x)·W_kv (13×128)(128×256) → 4 × [13×32] 각각','A = softmax(Q·Kᵀ / √32 , 마스크)   (13×32)(32×13) → [13×13]','Y = A·V             (13×13)(13×32) → [13×32]','out = concat(4 heads)·W_o  (13×128)(128×128)','출력 = x + Dropout(out)           ← 잔차','출력 = x + Dropout(FFN(LN(x)))    ← 잔차,  FFN: 128→512→GELU→Dropout→128','RoPE 없음: 쌍의 순서에는 뜻이 없고, 좌표 차가 자리를 알려 준다.','마이크 1개면 쌍이 없다 → 위치 탑의 끝에서 학습 벡터 no_space 하나로 바뀐다.')):
    g.txt(520,222+i*30,l,13,c='mono')
figs.append(('쌍 어텐션의 안쪽','시각마다 독립이라 배치를 B·T로 펼친다. 빨간 칸이 CLS가 읽는 곳이고, 마지막 층에서는 이 첫 줄의 결과만 남는다.',g))

# ---------- Fig 4 time attention block with matrices
g=G(1500,800,'시간 블록')
g.txt(10,24,'Space · Voice · Fusion 블록 (d=256, 8 heads, 헤드 폭 32, RoPE)',14,c='b')
cx=170
t=g.block(cx,400+ 60,200,[('시간 자기 어텐션 + RoPE','T×T, 8 heads × 32','att'),('FFN','256→1024→256','ffn')],'nn.Module Block')
g.line((cx,490),(cx,462),arrow=True); g.txt(cx,508,'x [B,T,256]',12.5,'middle','mono'); g.line((cx,t),(cx,t-22)); g.txt(cx,t-28,'x [B,T,256]',12.5,'middle','mono')
def mat(x,y,w,h,name,dim,c):
    g.raw(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" class="{c}"/>'); g.txt(x+w/2,y+h/2+5,name,15,'middle','b'); g.txt(x+w/2,y+h+18,dim,12,'middle','mono')
y=80
mat(420,y,50,150,'x','T×256','pos'); g.txt(482,y+80,'→ W_q 256×256',12,c='mono'); g.txt(482,y+105,'→ W_kv 256×512',12,c='mono')
mat(640,y,40,150,'Q','T×32','att'); g.txt(690,y+80,'·',22); mat(710,y+55,150,40,'Kᵀ','32×T','att'); g.txt(872,y+80,'=',20); mat(900,y,150,150,'A','T×T','att2'); g.txt(1062,y+80,'·',22); mat(1082,y,40,150,'V','T×32','att'); g.txt(1135,y+80,'=',20); mat(1165,y,40,150,'Y','T×32','att')
g.txt(1215,y+70,'× 8 heads',13,c='b'); g.txt(1215,y+95,'→ concat T×256',12,c='mono'); g.txt(1215,y+118,'→ W_o 256×256',12,c='mono')
g.txt(640,y+195,'A = softmax(QKᵀ/√32).  RoPE는 Q와 K를 시각에 따라 회전 → 상대 시간만 보므로 길이가 자유롭다(40초 T=320, 60초 T=480).',12.5)
y=340
mat(420,y,60,120,'x','T×256','pos'); g.txt(492,y+65,'× W₁',13); mat(560,y,150,120,'GELU','T×1024','ffn'); g.txt(722,y+65,'Dropout, × W₂',13); mat(830,y,60,120,'out','T×256','pos')
g.txt(560,y-12,'FFN: Linear 256→1024, GELU, Dropout 0.1, Linear 1024→256',13,c='b')
g.txt(420,540,'블록 종류별 크기 (파라미터 = 블록 하나)',14,c='b')
rows=[('','폭 d','heads × 폭','Q 길이 × K 길이','RoPE','마스크','FFN','파라미터','개수'),('Pair','128','4 × 32','13 × 13','없음','꺼진 쌍','128→512→128','198,272','2'),('Space / Voice / Fusion','256','8 × 32','T × T','있음','없음','256→1024→256','789,760','3 / 1 / 3'),('Decoder 교차','256','8 × 32','8 × T','없음','없음','—','1,053,440','4'),('Decoder 자기','256','8 × 32','8 × 8','없음','없음','256→1024→256','(위에 포함)','')]
xs2=[420,600,680,790,930,1000,1090,1240,1380]
for r,row_ in enumerate(rows):
    for c_,v in zip(xs2,row_): g.txt(c_,570+r*28,v,12.5,c='b' if r==0 else 'mono')
g.raw('<line x1="420" y1="578" x2="1440" y2="578" stroke="#333"/>')
g.txt(420,730,'어텐션 한 개 = W_q(d×d) + W_kv(d×2d) + W_o(d×d), 모두 bias 포함. 합성곱은 학습하는 쪽에 하나도 없다(ECAPA 안에만 있다).',12.5)
figs.append(('시간 블록의 안쪽: 행렬곱과 잔차','모든 잔차 연결은 pre-norm 방식입니다. LayerNorm이 서브레이어 앞에 있고 덧셈 뒤에는 정규화가 없으며, 탑 끝에 LayerNorm을 한 번 더 둡니다.',g))

# ---------- Fig 5 decoder output
g=G(1500,540,'디코더 출력')
g.txt(10,24,'디코더 층 ℓ = 1…4: 교차 → 자기 → FFN (각각 pre-norm 잔차). 층마다 같은 출력 머리를 쓴다.',14,c='b')
def mat2(x,y,w,h,name,dim,c): mat(x,y,w,h,name,dim,c)
y=70
mat(60,y,200,70,'n = LN(q)','8×256','dec'); g.line((262,105),(300,105)); g.box(400,78,190,54,['query_out','256→256, GELU, 256→256'],'dec',12); g.line((497,105),(540,105)); mat(545,y,200,70,'Q′','8×256','dec'); g.txt(758,110,'·',22)
mat(780,y-10,300,200,'F ᵀ','256×T','fus'); g.txt(1092,110,'=',20); mat(1120,y,300,70,'활동 logit','8×T','att2'); g.txt(1120,190,'÷ √256  + bias(학습 1개)',12.5,c='mono'); g.txt(1120,214,'sigmoid > 문턱 → 말함',12.5)
mat(60,y+230,200,90,'H','T×256','fus'); g.line((262,y+275),(300,y+275)); g.box(400,y+248,190,54,['frame_out','Linear 256→256'],'fus',12); g.line((497,y+275),(930,y+275),(930,y+216))
g.box(160,462,170,48,['존재','Linear 256→1'],'dec'); g.box(400,462,190,48,['방위','Linear 256→36 (10° 칸)'],'dec'); g.box(640,462,190,48,['거리','Linear 256→8 (0.4~5 m)'],'dec')
g.txt(780,482,'해석(decode): 존재 > 문턱, 두 창 이상 이긴 질의(중복 IoU 0.7 제거) → 0.25초 창(토큰 2개)마다 활동이 가장 큰 질의를 화자로 고름',12.5); g.txt(780,504,'인원 수 = 남은 질의 수. 방위는 최고점 주변 5칸의 원형 평균.',12.5)
g.txt(60,447,'n에서 바로 나가는 선형 머리 (위와 같은 n):',12.5)
figs.append(('질의에서 출력까지','활동은 질의 벡터와 프레임 벡터의 내적이다(MaskFormer 방식과 같은 꼴). 8개 질의는 한 화자에 하나씩 짝지어진다.',g))

# ---------- Fig 6 ECAPA
g=G(1500,720,'ECAPA')
g.txt(10,24,'ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, 동결 ❄, 20,767,552개). 입력 [80, 151] = 1.5초 Fbank',14,c='b')
xs3=[105,330,555,780]
bx=[(['Conv1d k5','80→1024, ReLU, BN'],'frz'),(['SE-Res2Block','k3 dilation 2'],'frz'),(['SE-Res2Block','k3 dilation 3'],'frz'),(['SE-Res2Block','k3 dilation 4'],'frz')]
for cx_,(l,c) in zip(xs3,bx): g.box(cx_,70,180,60,l,c,13)
for a,b in zip(xs3,xs3[1:]): g.line((a+90,100),(b-92,100)); 
g.txt(218,90,'1024×151',11,'middle','mono')
for x_ in xs3[1:]: g.line((x_+0,130),(x_,180),(960,180) if x_!=780 else (960,180),arrow=False)
g.box(1020,155,150,50,['concat 3개','3072×151'],'frz',12.5); 
g.line((1097,180),(1130,180)); g.box(1210,150,150,60,['MFA: Conv1d k1','3072→3072'],'frz',12.5); g.line((1287,180),(1310,180)); g.box(1395,150,160,60,['Attentive stats','pooling (아래)'],'frz',12.5)
# se-res2
g.frame(20,250,820,440,'SE-Res2Block (d = 2, 3, 4)')
ys=390
g.box(110,ys,130,50,['Conv1d k1','1024→1024'],'frz',12); g.line((35,ys+25),(43,ys+25)); g.line((177,ys+25),(200,ys+25))
g.box(255,ys-8,100,66,['8등분','각 128'],'frz',12)
g.line((307,ys+25),(335,ys+25))
for i in range(4):
    yy=300+i*62; nm=['y1 = x1','y2 = K(x2)','y3 = K(x3+y2)','… y8 = K(x8+y7)'][i]
    g.box(430,yy,180,44,[nm,'' if i==0 else 'Conv1d k3 128→128, dil d'] if i else [nm,'그대로'],'frz',12)
    g.line((335,ys+25),(335,yy+22),(338,yy+22)) ; 
    g.line((522,yy+22),(545,yy+22),(545,ys+25),(556,ys+25),arrow=False)
    if i in(1,2): g.line((430,yy+46),(430,yy+60))
g.box(605,ys,95,50,['concat','1024'],'frz',12); g.line((653,ys+25),(670,ys+25)); g.box(730,ys,110,50,['Conv1d k1','1024→1024'],'frz',12)
g.box(730,470,130,60,['SE: 평균 → 1024→','128→1024, σ로 곱'],'frz',12); g.line((730,440),(730,470)); g.plus(730,565); g.line((730,530),(730,552))
g.line((30,ys+25),(30,620),(730,620),(730,577),c='res'); g.txt(380,640,'잔차: x + SE(...)   (채널 수가 같아 그대로 더함)',12.5,'middle'); g.line((742,565),(800,565)); g.txt(805,569,'out',12,c='mono')
# asp
g.frame(880,250,600,440,'Attentive Statistics Pooling')
g.box(1180,290,360,44,['x, 평균, 표준편차를 채널 축으로 concat','3072×3 = 9216 × 151'],'frz',12.5); g.line((1180,334),(1180,352)); g.box(1180,354,360,44,['Conv1d k1 9216→128, ReLU, BN, tanh',''],'frz',12.5); g.line((1180,398),(1180,416)); g.box(1180,418,360,44,['Conv1d k1 128→3072, softmax(시간)','가중치 α'],'frz',12.5); g.line((1180,462),(1180,480)); g.box(1180,482,360,44,['가중 평균 · 가중 표준편차','3072×2 = 6144'],'frz',12.5); g.line((1180,526),(1180,544)); g.box(1180,546,360,44,['BN → Conv1d k1 6144→192','임베딩 192'],'frz',12.5); g.line((1180,590),(1180,608)); g.txt(1180,628,'L2 정규화 → voice [B,W,192]',13,'middle','mono')
figs.append(('유일한 합성곱: 동결 ECAPA 안쪽','새로 학습하는 부분에는 합성곱이 없습니다. 다중 스케일(8등분), dilation 2·3·4, 잔차 연결과 SE 블록은 모두 동결된 ECAPA 내부에 있습니다.',g))

# ---------- Fig 7 training
g=G(1500,470,'학습 경로')
g.txt(10,24,'학습 한 스텝 (train.py): 장면 생성 → 특징 → 가리기 → 모델 → 손실',14,c='b')
it=[(['TrainStream','12장면 × 40초, M=1~4 추첨'],'fix'),(['rotate','좌표계를 무작위 회전'],'fix'),(['render + features','방 응답 · 잡음 · 수식 특징'],'fix'),(['jitter_levels','크기 특징만 흔들기'],'msk'),(['가리기 (장면의 절반은 없음)','아래 확률'],'msk'),(['MeetingModel','bf16'],'att'),(['talker_loss + 보조','합계 아래'],'loss')]
for i,(l,c) in enumerate(it):
    cx=105+i*215; g.box(cx,55,195,60,l,c,12)
    if i: g.line((cx-118,85),(cx-100,85))
g.txt(20,170,'손실 (모델 출력을 float32로 바꿔 계산)',14,c='b')
for i,l in enumerate(('L = L_화자 (디코더 4층 평균) + 0.3 · L_토큰방위 + 0.3 · L_대조','L_화자 = BCE(존재) + 2 · BCE(활동) + dice(활동) + 0.3 · CE(방위, 10° 부드러운 정답) + 0.1 · CE(거리)   ← 방위·거리는 M ≥ 2에서 짝지어진 질의만','L_토큰방위 = CE(Linear 256→36 (s)),  말하는 사람이 한 명인 토큰만, M ≥ 2','L_대조 = CE(10 · cos(프레임 128, 화자 평균 128)),  한 명만 말하는 토큰','(시험용 meeting_c만, 이번 평가에서 뺌) 숨긴 마이크 손실: MLP 258→256→57. 보고한 모델에서는 쓰지 않는다(mic_out 80,953개는 안 배움).','AdamW lr 3e-4, warm-up 1,000, 코사인(2% 하한), weight decay 0.01(1차원 파라미터 제외), grad clip 1.0, 배치 12, 30,000스텝')):
    g.txt(20,202+i*30,l,13,c='mono')
g.txt(20,392,'가리는 절반의 장면에서: 위상 0.3 · 크기 차 0.5 · 절대 음량 0.7(장면 통째), 목소리는 15%는 전체, 나머지는 30% 구간(M≥2만, 절대 음량도 함께)',13,c='mono'); g.txt(20,425,'모델 네 개의 차이: meeting_b = 그대로 · meeting_b_nolevel = 절대 음량 40을 뺌(10,857,227개) · meeting_b12 = M 1·2만 학습 · meeting_voice = 위치·twin·목소리 가리기 없음',13,c='b')
figs.append(('학습 경로와 손실','동일한 구조를 네 가지 학습 설정으로 비교합니다.',g))

code='''<span class=c># Block (meeting/model.py): 모든 층의 잔차는 이 세 줄이다</span>
x = x + drop(cross(nx(x), memory))      <span class=c># 디코더만: 교차  (Q=x, K·V=memory)</span>
x = x + drop(att(n1(x), keep=keep))     <span class=c># 자기 어텐션</span>
x = x + drop(ff(n2(x)))                 <span class=c># Linear d→4d, GELU, Dropout, Linear 4d→d</span>

<span class=c># MeetingModel.forward 흐름 (B, T=320: 40초)</span>
<span class=c># 위치</span>
x = pair_in(cat[gcc*10, offset])        <span class=s># [B,12,T,59] → [B,12,T,128]</span>
x += raw_in[phase](80) + raw_in[difference](40) + raw_in[level](40)   <span class=s># [B,12,T,128]</span>
x = cat[cls, x] → [B·T, 13, 128]        <span class=s># 쌍 어텐션 2층, keep = 켜진 쌍</span>
x = pair_out(x[:, 0])                   <span class=s># CLS만 [B,T,128] → [B,T,256]</span>
x += srp_in(direction_map*10) * (쌍 있음)  <span class=s># [B,T,36] → [B,T,256]</span>
s = space_norm(space_layers×3(x))       <span class=s># [B,T,256]; 쌍이 없으면 no_space 벡터</span>
<span class=c># 목소리</span>
v = voice_in(ecapa_in(192) + mel_in(320))   <span class=s># [B,T,256]; 가린 토큰은 voice_hidden</span>
v = voice_norm(voice_layers×1(v))
<span class=c># 융합</span>
H = fusion_norm(fusion_layers×3(s + v + energy_in(energy)))   <span class=s># [B,T,256]</span>
<span class=c># 질의</span>
q = queries                             <span class=s># [B,8,256]</span>
for layer in decoder×4:
    q = layer(q, memory=H)
    n = query_norm(q)
    activity = query_out(n) @ frame_out(H)ᵀ / √256 + bias   <span class=s># [B,8,T]</span>
    exist, azimuth, distance = Linear(n)                    <span class=s># [B,8] [B,8,36] [B,8,8]</span>'''
params=[('pair_in','Linear 59→128, LN, GELU, Linear 128→128',24448),('raw_in (3종류)','Linear d→128, LN, GELU, Linear 128→128  ×3',71168),('srp_in','Linear 36→256, LN, GELU, Linear 256→256',75776),('pair_layers ×2','Block(128, 4 heads)',396544),('pair_out','LN 128, Linear 128→256',33280),('space_layers ×3','Block(256, 8 heads, RoPE)',2369280),('ecapa_in','Linear 192→256, LN',49920),('mel_in','Linear 320→256, LN',82688),('voice_in','GELU, Linear 256→256',65792),('voice_layers ×1','Block(256, 8 heads, RoPE)',789760),('energy_in','Linear 1→256',512),('fusion_layers ×3','Block(256, 8 heads, RoPE)',2369280),('decoder ×4','Block(256, 8 heads, 교차+자기)',4213760),('query_out · frame_out','MLP 256→256→256 · Linear 256→256',131584+65792),('exist · azimuth · distance','256→1 · 36 · 8',257+9252+2056),('token_azimuth · contrast','보조 머리: 256→36 · 256→128',9252+32896),('mic_out','숨긴 마이크 머리(시험용 meeting_c에서만 학습, 보고한 모델은 안 배움)',80953),('LayerNorm 4개','space · voice · fusion · query',512*4),('학습 벡터','질의 8×256, CLS, 가림 벡터, 쌍 없음 벡터, bias',8*256+128+384+256+256+1)]
tot=sum(p[2] for p in params); assert tot==10879371,tot
tab=''.join(f'<tr><td class=mono>{E(a)}</td><td>{E(b)}</td><td class=n>{c:,}</td></tr>' for a,b,c in params)+f'<tr><th colspan=2>합계</th><th class=n>{tot:,}</th></tr>'

# ========== A100 models
more=[]
# ---------- H
g=G(1500,1120,'meeting_h')
g.txt(20,28,'동결 Qwen3-ASR 오디오 인코더 (317,477,504개를 불러 24층까지만 씀, 기울기 없음)',14,c='b')
A=330
g.box(A,1040,300,46,['기준 마이크 [B, S]','초 단위로 0 채움'],'fix',12.5); g.line((A,1040),(A,1022))
g.box(A,976,300,46,['log-mel 128 (Whisper와 같음)','STFT 400 / hop 160 → [B,128,100n]'],'fix',12.5); g.line((A,976),(A,958))
g.box(A,886,340,72,['1초(100프레임)마다 Conv2d k3 s2 p1 ×3, GELU','128×100 → 64×50 → 32×25 → 16×13','채널 1 → 480 → 480 → 480'],'frz',12.5); g.line((A,886),(A,868))
g.box(A,822,340,46,['flatten 480·16=7680 → Linear 1024','+ 사인 위치 13개(초마다 다시 시작)'],'frz',12.5); g.txt(A+180,850,'[B, 13n, 1024]',12,c='mono'); g.line((A,822),(A,800),arrow=False)
t=g.block(A,800,230,[('자기 어텐션 (녹음 전체)','16 heads × 64, RoPE 없음','frz'),('FFN','1024→4096→1024, GELU','frz')],'24× Encoder Layer ❄')
g.line((A,t),(A,t-20),arrow=False)
tap=t-20
for i,k in enumerate((2,4,8,12,18,24)):
    x=90+i*96; g.box(x,tap-70,78,40,[f'{k}층 뒤','h_%d'%k],'frz',12); g.line((A,tap),(x,tap),(x,tap-28))
    g.line((x,tap-70),(x,tap-96),(A,tap-96),(A,tap-112),arrow=(i==5))
y=tap-160
g.box(A,y,360,48,['층마다 토큰별 정규화(학습 없음) → 선형 보간','초당 13 → 0.125초 토큰, 여섯 상태 [B,6,T,1024]'],'fix',12.5); g.line((A,y),(A,y-18))
g.box(A,y-64,420,46,['m = Σ softmax(w)_k · h_k','w: 학습 6개 (0에서 시작) → [B,T,1024]'],'dec',12.5); g.line((A,y-64),(A,y-82))
g.box(A,y-128,360,46,['asr_in: LayerNorm → Linear 1024→256','0에서 시작 · 가린 목소리 토큰에서는 0'],'dec',12.5)
g.line((A,y-128),(A,y-146),(760,y-146),(760,640),(1003,640))
g.txt(560,y-152,'a  [B, T, 256]',12.5,'middle','mono')
for i,(n_,c_,yy) in enumerate((('위치 탑 (Fig. 1) → s','pos',860),('목소리 탑 (Fig. 1) → v','voi',780),('토큰 음량 → e','fus',720))): pass
g.box(920,1000,240,46,['위치 탑','s [B,T,256]'],'pos',13); g.box(1190,1000,240,46,['목소리 탑','v [B,T,256]'],'voi',13); g.box(1400,1000,150,46,['토큰 음량','e [B,T,256]'],'fus',13)
g.txt(1080,1070,'여기는 meeting_b와 같다 (Fig. 1)',13,c='b')
g.plus(1015,640); g.line((920,1000),(920,700),(1003,646)); g.line((1190,1000),(1190,720),(1024,648)); g.line((1400,1000),(1400,660),(1027,642))
g.txt(1035,630,'s + v + e + a',13,c='mono'); g.line((1015,629),(1015,602))
g.box(1015,540,320,62,['융합 3층 + 디코더 4층 (Fig. 1)','질의 8개 → 활동 8×T · 존재 · 방위 · 거리'],'att',13.5); g.line((1015,540),(1015,512)); g.txt(1015,500,'누가 · 언제 · 어디서 (겹침 포함)',14,'middle','b')
for i,l in enumerate(('추가 파라미터: w 6개 + LN 2,048 + Linear 262,400 = 264,454개 (학습 대상 총 11,143,825개)','a = 0에서 시작하므로 첫 스텝은 meeting_b와 같다','실험 목적: ASR 인코더의 특징을 더하면 화자 구분 정확도가 높아지는지 확인','앞쪽 층을 더 본다: 음색은 앞쪽 층에 남아 있을 것으로 기대 (배운 비율 w는 결과에 기록)')): g.txt(620,50+i*27,l,13)
more.append(('모델 H (meeting_h): ASR 인코더 은닉층을 더한다','동결 Qwen3-ASR 인코더를 순수 PyTorch로 구현해 6개 층의 은닉 상태를 추출합니다. 공개 가중치에 무작위 입력(3·12·60초)을 넣어 원본 라이브러리와 출력이 일치함을 확인했습니다.',g))
# ---------- C overall
g=G(1560,1330,'C2 C3')
M,Z,DC=230,760,1290
g.txt(20,28,'C2 · C3: 화자마다 한 줄(row). 한 회의의 화자가 K명이면 K줄이 같은 소리를 듣고 각자의 말만 쓴다.',14.5,c='b')
g.box(M,1230,330,50,['마이크 1~4개','meeting 모델 (따로 학습)'],'att',13); g.line((M,1230),(M,1206))
g.box(M,1150,330,56,['활동 [K, T]  (누가 언제)','학습 때: 정답에 화자 구분 오류를 섞음'],'fix',13); g.line((M,1150),(M,1126))
g.box(M,1060,330,66,['화자 k가 보는 상태 [K, 토큰]','0 무음 · 1 나만 · 2 남만 · 3 겹침'],'dec',13)
g.box(Z,1230,340,50,['기준 마이크 하나 [회의, S]','→ log-mel 128 (H와 같음)'],'fix',13); g.line((Z,1230),(Z,1206))
g.box(Z,1146,340,60,['임베딩 + Encoder 1~18층 ❄','회의마다 한 번만 [회의, 13n, 1024]'],'frz',13); g.line((Z,1146),(Z,1126))
g.box(Z,1076,340,50,['x[owner]: 줄 수만큼 복사','[줄, 13n, 1024]'],'fix',13); g.line((Z,1076),(Z,1052),arrow=False)
top=578; g.frame(Z-240,top,480,474); g.txt(Z+228,top+22,'6× (19~24층)',13.5,'end','b')
g.line((Z,1052),(Z,1030)); g.box(Z,984,300,46,['StateTransform','a[상태] ⊙ x + b[상태]'],'dec',13); g.line((M+165,1092),(430,1092),(430,1007),(Z-152,1007)); g.txt(440,1000,'상태',12.5)
g.line((Z,984),(Z,962)); g.box(Z,936,300,26,'LayerNorm ❄','ln0',12); g.line((Z,936),(Z,920)); g.box(Z,860,300,60,['자기 어텐션 ❄ (녹음 전체)','q, v에 LoRA r=8'],'frz',13); g.line((Z,860),(Z,846)); g.plus(Z,834); g.line((Z,972),(Z-190,972),(Z-190,834),(Z-12,834),c='res')
g.line((Z,823),(Z,808)); g.box(Z,782,300,26,'LayerNorm ❄','ln0',12); g.line((Z,782),(Z,768)); g.box(Z,722,300,46,['FFN ❄','1024→4096→1024'],'frz',13); g.line((Z,722),(Z,708)); g.plus(Z,696); g.line((Z,816),(Z-190,816),(Z-190,696),(Z-12,696),c='res')
g.line((Z,685),(Z,668)); g.box(Z,620,330,48,['C3만: StreamMix (2·4·6번째 층 뒤)','같은 회의의 줄끼리, 같은 시각에서'],'att2',13); g.line((Z,620),(Z,582))
g.box(Z,532,340,48,['ln_post → Linear 1024 → GELU → Linear 2048 ❄',''],'frz',12.5); g.line((Z,532),(Z,510)); g.box(Z,462,340,48,['StateTransform (2048)','오디오 토큰 [줄, 13n, 2048]'],'dec',13); g.line((M,1060),(M,486),(Z-172,486))
g.line((Z+170,486),(1010,486),(1010,1180),(DC-182,1180)); g.txt(1018,1140,'오디오 자리에',12); g.txt(1018,1156,'끼움',12)
g.box(DC,1150,360,60,['프롬프트 토큰 임베딩 ❄','<|audio_pad|>×13n … language English<asr_text>'],'fix',12.5); g.line((DC,1150),(DC,1128),arrow=False)
g.frame(DC-230,690,460,438); g.txt(DC+218,714,'28× Qwen3 디코더 층',13.5,'end','b')
g.line((DC,1128),(DC,1096)); g.box(DC,1070,300,26,'RMSNorm ❄','ln0',12); g.line((DC,1070),(DC,1054)); g.box(DC,984,320,70,['자기 어텐션 ❄ (인과, RoPE)','q 16×128 · k,v 8×128','q,k,v,o에 LoRA r=16'],'frz',12.5); g.line((DC,984),(DC,970)); g.plus(DC,958); g.line((DC,1112),(DC-200,1112),(DC-200,958),(DC-12,958),c='res')
g.line((DC,947),(DC,926)); g.box(DC,900,300,26,'RMSNorm ❄','ln0',12); g.line((DC,900),(DC,884)); g.box(DC,814,320,70,['SwiGLU MLP ❄','2048→6144→2048','gate, up, down에 LoRA r=16'],'frz',12.5); g.line((DC,814),(DC,800)); g.plus(DC,788); g.line((DC,938),(DC-200,938),(DC-200,788),(DC-12,788),c='res'); g.line((DC,777),(DC,690),arrow=False)
g.line((DC,690),(DC,662)); g.box(DC,622,300,40,['RMSNorm ❄'],'ln0',12.5); g.line((DC,622),(DC,612),arrow=False); g.box(DC-85,546,190,54,['lm_head ❄','2048→151,936'],'frz',12.5); g.box(DC+130,546,180,54,['state_head','2048→4, 오디오 자리만'],'loss',12.5); g.line((DC,612),(DC-85,612),(DC-85,602)); g.line((DC,612),(DC+130,612),(DC+130,602))
g.line((DC-85,546),(DC-85,520)); g.txt(DC-85,508,'화자 k의 글자',14,'middle','b'); g.line((DC+130,546),(DC+130,520)); g.txt(DC+130,508,'진짜 상태',13,'middle')
g.txt(20,330,'학습하는 것 (나머지는 모두 동결)',14,c='b')
for i,(a_,b_) in enumerate((('StateTransform 6×(4×1024×2) + (4×2048×2)','65,536'),('인코더 LoRA 6층 × (q, v) × (8×1024 + 1024×8)','196,608'),('디코더 LoRA 28층 × (q k v o gate up down), r=16','%s'%format(28*16*((2048+2048)+(2048+1024)*2+(2048+2048)+(2048+6144)*2+(6144+2048)),',')),('state_head 2048×4 + 4','8,196'),('C3 StreamMix 3개 × 724,992','2,174,976'),('합계  C2 17,702,916','C3 19,877,892'))):
    g.txt(20,350+i*26,a_,13,c='mono'); g.txt(560,350+i*26,b_,13,'end','mono')
for i,l in enumerate(('손실 = 글자 교차 엔트로피(그 화자의 말) + 0.2 × 상태 교차 엔트로피','LoRA lr 1e-4, 나머지 3e-4 · 회의 2개 × 누적 2 · 6,000스텝 · A100 이상','C3는 C2의 best.pt에서 이어 시작한다 (StreamMix는 0에서 시작 → 첫 스텝은 C2와 같음)','한계: 소리는 기준 마이크 하나만 듣는다. 여러 마이크의 이득은 meeting 모델의 활동으로만 들어온다.')): g.txt(20,110+i*30,l,13.5)
more.append(('모델 C2 · C3 (trackc2): 화자마다 한 줄로 전사한다','C2는 StreamMix를 제외한 동일한 구조입니다. 디코더는 Qwen3-ASR-1.7B를 사용하며, 화자별로 독립된 스트림을 출력하므로 별도의 화자 번호 매칭이 필요하지 않습니다.',g))
# ---------- C inside
g=G(1500,730,'C inside')
g.txt(20,28,'① 상태: 두 사람이 겹쳐 말하는 예',14,c='b')
def bar(x,y,w,c,t=''):
    g.raw(f'<rect x="{x}" y="{y}" width="{w}" height="26" class="{c}"/>'); 
    if t: g.txt(x+w/2,y+18,t,12,'middle')
g.txt(20,70,'화자 1이 말함',12.5); bar(150,52,200,'pos'); g.txt(20,106,'화자 2가 말함',12.5); bar(280,88,220,'voi')
g.txt(20,152,'줄 1의 상태',12.5); bar(120,134,30,'fix','0'); bar(150,134,130,'pos','1 나만'); bar(280,134,70,'att2','3 겹침'); bar(350,134,150,'msk','2 남만'); bar(500,134,60,'fix','0')
g.txt(20,188,'줄 2의 상태',12.5); bar(120,170,30,'fix','0'); bar(150,170,130,'msk','2 남만'); bar(280,170,70,'att2','3 겹침'); bar(350,170,150,'voi','1 나만'); bar(500,170,60,'fix','0')
g.txt(20,226,'겹친 구간에서 두 줄은 같은 소리·같은 상태를 받는다.',12.5); g.txt(20,246,'C3: 앞뒤 단독 발화로 표현이 달라진 경우 겹침에서 서로의 문맥을 쓴다',12.5)
g.txt(640,28,'② StateTransform (state s_t ∈ {0,1,2,3})',14,c='b')
g.box(760,60,170,46,['x_t','[1024]'],'frz',13); g.txt(862,88,'⊙',20); g.box(970,60,150,46,['a[s_t]','4×1024, 1에서 시작'],'dec',12); g.plus(1078,83); g.box(1190,60,150,46,['b[s_t]','4×1024, 0에서 시작'],'dec',12); g.line((1115,83),(1090,83)); g.line((1046,83),(1066,83)); g.txt(1290,88,'= 시작은 항등',13)
g.txt(640,160,'③ LoRA: 동결한 가중치 W에 저랭크 행렬 BA를 더함',14,c='b')
g.box(740,186,150,46,['x','[…, 1024]'],'fix',12.5); g.box(960,178,170,36,['W ❄  1024×1024'],'frz',12.5); g.box(930,226,110,36,['A  8×1024'],'dec',12.5); g.box(1060,226,120,36,['B  1024×8 (0)'],'dec',12.5); g.line((815,209),(875,196)); g.line((815,209),(875,240)); g.line((985,244),(1000,244)); g.plus(1180,209); g.line((1045,196),(1168,206)); g.line((1120,244),(1172,217)); g.txt(1205,214,'W x + B A x ,  A의 표준편차 1/√1024',12.5,c='mono')
g.txt(20,300,'④ StreamMix (C3): 시각 t마다 같은 회의의 줄끼리 어텐션',14,c='b')
items=[(['x [줄 R, T, 1024]'],'frz'),(['LayerNorm','1024'],'ln0'),(['down','1024→256'],'dec'),(['q / kv','256→256 / 512'],'dec'),(['어텐션 [T, 4, R, R]','4 heads × 64'],'att2'),(['GELU','[R,T,256]'],'ffn'),(['up (0에서 시작)','256→1024'],'dec')]
for i,(l,c) in enumerate(items):
    cx=100+i*190; g.box(cx,330,160,50,l,c,12.5)
    if i: g.line((cx-110,355),(cx-82,355))
g.plus(1400,355); g.line((1320,355),(1388,355)); g.line((100,330),(100,312),(1400,312),(1400,343),c='res')
ox,oy,c0=180,450,42
own=[0,0,1,1,1]; names=['회의A 화자1','회의A 화자2','회의B 화자1','회의B 화자2','회의B 화자3']
for a_ in range(5):
    g.txt(ox-10,oy+a_*c0+26,names[a_],12,'end')
    for b_ in range(5): g.raw(f'<rect x="{ox+b_*c0}" y="{oy+a_*c0}" width="{c0-3}" height="{c0-3}" fill="{"#f9a78b" if own[a_]==own[b_] else "#eeeeee"}"/>')
g.txt(ox,oy+5*c0+20,'R×R 마스크: 다른 회의의 줄(회색)은 보지 않는다',12.5)
for i,l in enumerate(('Q = h W_q   (T×R×256) → 4 heads × 64','K, V = h W_kv (T×R×512)','A_t = softmax(Q Kᵀ / √64, 같은 회의만)   [R×R]  — 시각 t마다 따로','출력 = x + W_up · GELU(A V)','· 시간축으로는 섞지 않는다. 시간은 앞뒤를 모두 보는 인코더 층이 맡는다','· 줄끼리 누가 어느 소리를 가져갈지 서로 보고 정한다','· 디코더(과거만 봄)가 아니라 양방향 인코더에 둔 이유: 겹친 뒤에 나오는 단독 발화도 쓸 수 있다')): g.txt(480,470+i*32,l,13,c='mono' if i<4 else '')
more.append(('C2 · C3의 부품','상태 변환(StateTransform), LoRA, 흐름 간 어텐션(StreamMix)의 구조와 크기입니다. 모두 학습 시작 시점에는 원본 출력을 바꾸지 않도록 초기화합니다.',g))
# ---------- GSS
g=G(1530,520,'GSS')
g.txt(20,28,'학습 없는 음원 분리 (gss.py, M ≥ 2): meeting 모델의 활동을 안내로 쓴다',14,c='b')
it=[(['마이크 M개','STFT 1024 / hop 256','X [M, 513, F]'],'fix'),(['방향만 남김','z = x / ‖x‖'],'fix'),(['활동 사전확률','말한 화자 + 잡음만 후보'],'att'),(['cACGMM EM 20회','γ_k(f,t) ∝ π_k(t)·|B_k|⁻¹·(zᴴB_k⁻¹z)⁻ᴹ'],'fix'),(['공분산','Φ_k = Σγ_k x xᴴ / Σγ_k'],'fix'),(['MVDR (Souden)','w = Φ_n⁻¹Φ_k e / tr(·)'],'fix'),(['화자 k의 음성','→ Qwen3-ASR ❄ → 글자'],'frz')]
wd=[170,140,170,310,200,190,190]; x=20
for i,((l,c),w_) in enumerate(zip(it,wd)):
    g.box(x+w_/2,70,w_,74,l,c,12.5)
    if i: g.line((x-20,107),(x-2,107))
    x+=w_+22
for i,l in enumerate(('· 화자가 움직이지 않으므로 목표의 공분산 Φ_k는 녹음 전체에서, 방해 Φ_n은 그 턴의 앞뒤 2초에서 잰다','· 잔향 방의 합성 시험(세 사람, 정답 활동): 겹친 구간의 SI-SDR','     RT60 0.25초   분리 전 −0.9 dB  →  마이크 2개 4.4 dB  →  4개 8.3 dB','     RT60 0.50초   분리 전 −1.1 dB  →  마이크 2개 2.4 dB  →  4개 5.3 dB','· 위 수치는 음원 분리 품질(SI-SDR)입니다. 화자별 전사 오류율(cpWER)은 표 15.2에서 비교합니다.')): g.txt(30,200+i*32,l,13.5)
g.txt(20,400,'전사 경로 (meeting_asr.py)',14,c='b')
for i,(l,c) in enumerate(((['활동 [K, T]','meeting 모델 / 정답'],'att'),(['구간으로','0.5초 안의 틈은 잇고 0.1초 넓힘'],'fix'),(['cut: 기준 마이크에서 자름','gss: 위의 분리 음성'],'fix'),(['Qwen3-ASR-1.7B ❄','같은 소리는 한 번만 전사'],'frz'),(['화자별로 잇기','cpWER (정답 구간과 비교)'],'loss'))):
    cx=150+i*290; g.box(cx,430,250,60,l,c,12.5)
    if i: g.line((cx-163,460),(cx-128,460))
more.append(('GSS와 전사 경로: 학습 없이 겹친 말을 나눈다','같은 화자 구분 결과에 소리만 바꿔(자르기 / 분리) 마이크가 늘 때 전사가 좋아지는지 본다.',g))

# ---------- C4 overall (page only, not index.html)
c4figs=[]
g=G(1560,1250,'C4')
X1,X2,X3,XD=230,640,1000,1370
g.txt(20,28,'C4: 마이크 1~4개를 한 가중치로. C2를 얼리고, 화자 줄(row)마다 마이크 쌍을 읽는 층만 배운다.',14.5,c='b')
for i,l in enumerate(('학습하는 것: SpaceMix 2개 1,515,776개뿐 (c4.json, freeze_base)',
                      '얼린 것: Qwen3-ASR-1.7B, C2가 배운 17,702,916개(C2 best.pt), meeting_h의 쌍 인코더 492,672개(pair_from)',
                      'SpaceMix의 up은 0에서 시작 → 첫 스텝은 C2와 같고, 마이크 1개면 끝까지 C2와 같다',
                      '마이크 수 2:3:4 = 0.4 : 0.2 : 0.4 (1개는 배울 것이 없다) · 3,000스텝 · 검증 M=4',
                      '손실은 C2와 같다: 글자 CE + 0.2 × 상태 CE (기울기는 SpaceMix로만 흐른다)')):
    g.txt(20,62+i*24,l,13,c='mono' if i<2 else '')
lift=len(g.o)  # the diagram below is drawn on its own grid and moved up under the text
# inputs
g.box(435,1180,560,52,['마이크 1~4개 (켜진 것만)','audio [회의, 4, S] · mask [회의, 4] · 좌표 [회의, 4, 2]'],'fix',13)
g.box(X3,1180,320,52,['활동 [K, T] (0.125초)','meeting 모델 / 학습 때 정답 + 오류'],'att',13)
# column 1: reference and shared encoder
g.line((X1,1154),(X1,1120)); g.box(X1,1070,330,50,['기준 마이크 고르기','0.125초 dB의 80%−20%가 최대 · 클리핑 제외'],'fix',12.5)
g.line((X1,1070),(X1,1046)); g.box(X1,990,330,56,['log-mel + Encoder 1~18층 ❄','회의마다 한 번 → 공유 h [회의, 13n, 1024]'],'frz',12.5)
g.line((X1,990),(X1,966)); g.box(X1,916,330,50,['x[owner]: 줄 수만큼 복사','[줄, 13n, 1024]'],'fix',12.5)
# column 2: pair tokens
g.line((X2,1154),(X2,1120)); g.box(X2,1070,330,50,['쌍 특징 (meeting과 같은 계산)','PHAT 57 + 좌표차 2 · 위상 80 · 차 40'],'fix',12.5)
g.line((X2,1070),(X2,1046)); g.box(X2,990,330,56,['쌍 인코더 ❄ (meeting_h)','pair_in · raw_in(크기는 가림 벡터) · Pair 2층'],'frz',12.5)
g.line((X2,990),(X2,966)); g.box(X2,916,330,50,['0.125초 → 1/13초 격자','쌍 토큰 [회의, 13n, 13, 128]'],'pos',12.5)
# column 3: signatures
g.line((715,1196),(790,1196),(790,1095),(X3-165,1095)); g.line((X3,1154),(X3,1120))
g.box(X3,1070,330,50,['화자별 공간 공분산 (최소제곱)','R(t) ≈ Σ a_k(t) R_k + N  →  R_k [K, F, 4, 4]'],'dec',12.5)
g.line((X3,1070),(X3,1046)); g.box(X3,990,330,56,['혼자 말할 때의 쌍 특징','R_k에서 지연 무늬 · 위상 · 차'],'fix',12.5)
g.line((X3,990),(X3,966)); g.box(X3,916,330,50,['같은 쌍 인코더 ❄','서명 [줄, 13, 128] · 풀림 [줄]'],'pos',12.5)
# states
g.line((1160,1180),(XD,1180),(XD,1120)); g.box(XD,1070,300,50,['줄 k가 보는 상태 [줄, 13n]','0 무음 · 1 나만 · 2 남만 · 3 겹침'],'dec',12.5)
# encoder stack
top=520; g.frame(X1-205,top,410,370); g.txt(X1+193,top+22,'6× (19~24층)',13.5,'end','b')
g.frame(X1-190,708,380,174,'1·4번째 층 앞만','fr')
g.line((X1,916),(X1,872))
g.box(X1,822,330,50,['(선택) VoiceEnroll  Q = 줄 x','c4_enroll에서만 · K·V = 그 화자가 말한 공유 h'],'msk',12.5)
g.line((X1-165,1018),(40,1018),(40,847),(X1-165,847)); g.txt(48,1010,'공유 h',12,c='mono')
g.line((X1,822),(X1,792))
g.box(X1,742,330,50,['SpaceMix  Q = 줄 x','K·V = MLP[쌍, 서명, 쌍⊙서명], 열린 쌍'],'att2',12.5)
g.line((X2,916),(X2,778),(X1+165,778)); g.txt(X2+8,800,'쌍 토큰',12,c='mono')
g.line((X3,916),(X3,754),(X1+165,754)); g.txt(X3+8,800,'서명',12,c='mono')
g.line((X1,742),(X1,706))
g.box(X1,660,330,46,['StateTransform (C2 ❄)','a[상태] ⊙ x + b[상태]'],'dec',12.5)
g.line((XD,1070),(XD,683),(X1+165,683)); g.txt(XD-8,676,'상태',12.5,'end')
g.line((X1,660),(X1,636))
g.box(X1,580,330,56,['Encoder 층 ❄ (자기 어텐션 + FFN)','q, v의 LoRA r=8도 C2 것 ❄'],'frz',12.5)
g.line((X1,580),(X1,496))
g.box(X1,440,360,56,['ln_post → 투영 ❄ → StateTransform','오디오 토큰 [줄, 13n, 2048]'],'dec',12.5)
# decoder
g.line((X1+180,468),(XD-170,468))
g.box(XD,438,340,60,['Qwen3 디코더 28층 ❄','LoRA r=16도 C2 것 ❄ · 프롬프트는 Fig. 9'],'frz',12.5)
g.line((XD,438),(XD,416),arrow=False); g.line((XD,416),(XD-85,416),(XD-85,402)); g.line((XD,416),(XD+90,416),(XD+90,402))
g.box(XD-85,356,170,46,['lm_head ❄','화자 k의 글자'],'frz',12.5); g.box(XD+90,356,170,46,['state_head','진짜 상태 (손실만)'],'loss',12.5)
# notes
for i,l in enumerate(('· 마이크 1개: 열린 쌍이 없어 SpaceMix는 0을 더한다 → C2와 정확히 같다',
                      '· VoiceEnroll은 마이크 1개에서도 바꾸므로 본 비교에서는 끈다 (c4_enroll에서 --without으로 몫을 잰다)',
                      '· 기준 마이크: --ref quality(기본) / first(가장 작은 번호, C2·C3의 이전 평가)',
                      '· 고장 시험: --fault noise|clip 으로 0번 마이크를 망가뜨린다(평가만)')):
    g.txt(470,548+i*24,l,13)
g.o.insert(lift,'<g transform="translate(0,-170)">'); g.o.append('</g>'); g.h-=170
c4figs.append(('모델 C4 (trackc2): 마이크 쌍을 읽는 화자 줄','얼린 C2 위에 SpaceMix 두 층만 배운다. 마이크 쌍 특징은 meeting_h에서 검증한 쌍 인코더를 얼려 쓰고, 화자 서명은 활동으로 공간 공분산을 풀어 만든다. 점선 상자(목소리 등록)는 따로 돌리는 선택 실행이다. 학습 전이다.',g))
# ---------- C4 inside
g=G(1500,780,'C4 inside')
g.txt(20,28,'① 서명: 아무도 혼자 말하지 않아도 풀린다',14,c='b')
g.txt(20,70,'화자 1',12.5); bar(110,52,300,'pos','')
g.txt(20,106,'화자 2',12.5); bar(110,88,150,'voi',''); bar(410,88,150,'voi','')
g.txt(20,142,'화자 3',12.5); bar(260,124,300,'dec','')
for x,t in ((185,'{1, 2}'),(335,'{1, 3}'),(485,'{2, 3}')): g.txt(x,172,t,12.5,'middle','mono')
for i,l in enumerate(('시각 t의 공간 공분산(주파수마다 4×4):  R(t) ≈ a_1(t) R_1 + a_2(t) R_2 + a_3(t) R_3 + N',
                      'a_k(t) = 화자 k가 말하나(0/1), N = 늘 켜진 잡음.  미지수 R_1, R_2, R_3, N을 최소제곱으로 푼다',
                      'R_k의 쌍 위상·지연 = 그 화자가 혼자 말할 때의 무늬 → 토큰과 같은 쌍 인코더에 넣어 서명으로',
                      '못 푸는 경우: 두 화자의 활동이 늘 같거나, 0.5초 미만만 다를 때 → 학습 벡터 하나로 대신',
                      '시험: 이 그림의 장면(소리 지연이 다른 세 화자)에서 12쌍 × 3명의 지연을 모두 맞혔다')):
    g.txt(640,62+i*26,l,13,c='mono' if i<2 else '')
g.txt(20,250,'② SpaceMix: 시각마다 열린 쌍에 어텐션 (1·4번째 층 앞)',14,c='b')
items=[(['쌍 토큰 p','[줄, T, 13, 128]'],'pos'),(['서명 s','[줄, 13, 128]'],'pos'),(['[p, s, p⊙s]','384'],'fix'),(['K·V MLP','384→256→512'],'dec'),(['Q: LN → Linear','1024→256'],'dec'),(['어텐션','4 heads, 13개 중 열린 것'],'att2'),(['GELU → up','256→1024 (0에서)'],'dec'),(['× 열린 쌍이 있나','M=1이면 0'],'msk')]
for i,(l,c) in enumerate(items):
    cx=90+i*176; g.box(cx,280,156,50,l,c,12.5)
    if i: g.line((cx-98,305),(cx-80,305))
g.plus(1450,305); g.line((1400,305),(1438,305)); g.txt(1450,270,'+ x',12.5,'middle','mono')
g.txt(20,370,'열린 쌍 (예: 마이크 0과 2만 켜짐)',12.5)
labels=['CLS']+[f'{i}{j}' for i in range(4) for j in range(4) if i!=j]
for k,l in enumerate(labels):
    open_=k==0 or l in ('02','20')
    g.raw(f'<rect x="{250+k*52}" y="352" width="46" height="28" fill="{"#f9a78b" if open_ else "#eeeeee"}"/>'); g.txt(273+k*52,371,l,12,'middle','mono')
g.txt(950,371,'회색은 가린다 · 마이크 순서를 바꿔도 결과가 같다(시험함)',12.5)
g.txt(20,440,'③ (선택, c4_enroll) VoiceEnroll: 그 화자가 말하는 토큰의 공유 h를 읽는다 (1·4번째 층 앞)',14,c='b')
items=[(['공유 h','[회의, T, 1024] (18층)'],'frz'),(['LN + 표시','혼자 / 겹침 학습 벡터'],'dec'),(['K·V','1024→512'],'dec'),(['Q: LN → Linear','줄 x 1024→256'],'dec'),(['어텐션 [줄, 4, T, T]','상태 1·3인 토큰만'],'att2'),(['GELU → up','256→1024 (0에서)'],'dec')]
for i,(l,c) in enumerate(items):
    cx=110+i*230; g.box(cx,470,200,50,l,c,12.5)
    if i: g.line((cx-130,495),(cx-102,495))
g.plus(1470,495); g.line((1310,495),(1458,495)); g.txt(1470,460,'+ x',12.5,'middle','mono')
g.txt(20,560,'완전히 겹친 순간에는 두 줄이 같은 소리·같은 상태를 받는다(C2·C3의 한계). 서명(마이크 2개 이상)과 등록한 목소리가 두 줄을 다르게 만든다.',13)
g.txt(20,610,'④ 기준 마이크와 고장 시험 (trackc2/space.py)',14,c='b')
for i,l in enumerate(('choose_reference: 켜진 마이크마다 0.125초 dB의 80% − 20%(음성 대비 잡음 추정)가 가장 큰 것. |x| ≥ 0.99가 0.1% 넘으면 제외(모두 그렇지 않으면)',
                      'fault noise: 그 마이크에 같은 세기의 백색 잡음(SNR 0 dB) · fault clip: 10배 키워 ±1에서 자름. 단순 감쇠는 SNR이 그대로라 쓰지 않는다',
                      '평가: C2(first) · C2(quality) · C4(quality)를 정답 활동에서 비교 → 품질 규칙이 고장 마이크를 피하는지',
                      '시뮬레이션에서는 마이크 품질이 같아 고장이 없을 때는 차이가 거의 없을 것으로 본다(측정 전)')):
    g.txt(20,640+i*26,l,13)
c4figs.append(('C4의 부품','서명을 푸는 법, 새 층의 크기, 기준 마이크 고르기. 새 층은 처음에는 아무것도 바꾸지 않는다.',g))

# ---------- next designs (page only, not index.html): design/meeting_x.graph.yaml, design/mc_sa.graph.yaml
nextfigs=[]
def hl(g,cx,y,w,h):  # orange outline: changed from meeting_h
    g.raw(f'<rect x="{cx-w/2-4}" y="{y-4}" width="{w+8}" height="{h+8}" rx="8" style="fill:none;stroke:#d35400;stroke-width:2.5"/>')
def tag(g,x,y,t):  # small orange label at a box's top-right corner (x = right edge)
    w=13*len(t)+16; g.raw(f'<rect x="{x-w}" y="{y-11}" width="{w}" height="22" rx="11" style="fill:#fff;stroke:#d35400;stroke-width:1.4"/>'); g.txt(x-w/2,y+4,t,11.5,'middle','b')
def stack(g,cx,y,w,h,n=3,d=7):  # copies behind a box: the same weights run once per microphone
    for k in range(n,0,-1): g.raw(f'<rect x="{cx-w/2+k*d}" y="{y-k*d}" width="{w}" height="{h}" rx="6" class="frz" style="opacity:.55"/>')

# meeting_x
g=G(1560,1250,'meeting_x'); G.n-=1; g.key='ahx1'  # own marker id: the figures counted after this one keep theirs
g.txt(20,28,'meeting_x: 이제까지 효과가 확인된 것을 한 모델에 모은다 (구현됨, 학습 전)',14.5,c='b')
for i,l in enumerate(('구조 = meeting_h에서 절대 음량 입력만 뺀 것. 대부분의 변화는 학습 장면·마이크 비중·손실에 있다 (주황 = meeting_h에서 바뀐 것, 점선 = 학습 때만 쓰는 교사)',
                      '① 같은 자리 두 사람 장면 0.15 새로 (학습 코드가 지금은 한 번도 뽑지 않는다) → 평가 세트 together: M4 0.910 < M2 0.930',
                      '② 마이크 수 비중 1:1:1:1 → 2:2:1:1 (b12는 M1 +3%p, 대신 M3·4 하락) → M1 0.829 < 목소리 전용 0.883',
                      '③ 증류: M=1 장면에서 meeting_voice의 "두 토큰이 같은 사람인가" 행렬을 따라가게 → 같은 약점',
                      '④ 데이터는 meeting_h_big과 같게 (train-other-500, 방 +2,400, 점 소음) · meeting_h(_big) best.pt에서 이어 20,000스텝 (A100 약 4~5시간, 추정)',
                      '⑤ 전사: 활동을 얼린 C4에 넣어 화자마다 글자 (비교: GSS + Qwen3-ASR, 기준 마이크 자르기)')):
    g.txt(20,62+i*26,l,13)
g.box(780,1190,1480,40,['마이크 1~4개 (켜진 것만) · audio [B, 4, S] · mask [B, 4] · 좌표 [B, 4, 2]   —   학습 때 M = 1:2:3:4 를 2:2:1:1로 뽑음'],'fix',13); hl(g,780,1190,1480,40)
# ASR
A=190
g.line((A,1190),(A,1156)); g.box(A,1110,250,46,['log-mel 128 (기준 마이크)','[B, 128, F]'],'fix',12.5)
g.line((A,1110),(A,1082)); g.box(A,1002,250,80,['Qwen3-ASR 인코더 24층 ❄','2·4·8·12·18·24층 은닉','[B, 6, T, 1024]'],'frz',12.5)
g.line((A,1002),(A,972)); g.box(A,922,250,50,['층 가중합 softmax(w)','w 6개 (meeting_h에서 12층 최대)'],'dec',12.5)
g.line((A,922),(A,894)); g.box(A,848,250,46,['asr_in  LN → 1024→256','ASR 토큰 a'],'dec',12.5)
# position
P=520
g.line((P,1190),(P,1158)); g.box(P,1100,290,58,['쌍 특징 (학습 없음)','PHAT 57 + 좌표차 2 · 위상 80 · 차 40','+ SRP 36방위'],'fix',12); hl(g,P,1100,290,58); tag(g,P+150,1100,'절대 음량 뺌')
g.line((P,1100),(P,1068)); g.box(P,1022,290,46,['pair_in · raw_in MLP','+ CLS → [B·T, 13, 128]'],'pos',12.5)
g.line((P,1022),(P,996)); g.box(P,950,290,46,['2× Pair Block','쌍 어텐션 13×13 + FFN'],'att',12.5)
g.line((P,950),(P,926)); g.box(P,886,290,40,['CLS → 256  + srp_in(36→256)'],'pos',12.5)
g.line((P,886),(P,866)); g.box(P,816,290,50,['3× Space Block (RoPE) → LN','M = 1이면 학습 벡터 하나'],'att',12.5)
g.box(P-100,750,150,40,['보조: 토큰 방위 0.3'],'loss',12); g.line((P-100,816),(P-100,790))
# voice
V=850
g.line((V,1190),(V,1158)); g.box(V,1100,270,58,['ECAPA ❄ 192 · log-mel 40×8','기준 마이크 1개','[B, T, 192] · [B, T, 320]'],'frz',12)
g.line((V,1100),(V,1068)); g.box(V,1022,270,46,['ecapa_in + mel_in → voice_in','[B, T, 256]'],'voi',12.5)
g.line((V,1022),(V,996)); g.box(V,950,270,46,['가린 토큰 → 학습 벡터','M≥2 학습 때만: 30% 구간 · 15% 전체'],'msk',12)
g.line((V,950),(V,926)); g.box(V,880,270,46,['1× Voice Block (RoPE) → LN','목소리 토큰 v'],'att',12.5)
# sum and fusion
F=1130
g.line((F,1190),(F,1156)); g.box(F,1112,160,44,['토큰 음량','energy_in 1→256'],'fus',12.5)
g.line((A,848),(A,760),(1090,760),arrow=False); g.txt(A+10,754,'a [B, T, 256]',12,c='mono')
g.line((P,816),(P,775),(1090,775),arrow=False); g.txt(P+10,770,'s',12,c='mono')
g.line((V,880),(V,790),(1090,790),arrow=False); g.txt(V+10,785,'v',12,c='mono')
g.line((1090,760),(1090,790),arrow=False); g.line((1090,775),(F-13,775)); g.plus(F,775); g.line((F,1112),(F,788)); g.txt(F+16,800,'e',12,c='mono')
g.txt(F+16,765,'s + v + e + a',12.5,c='mono')
g.line((F,764),(F,742)); g.box(F,682,300,60,['3× Fusion Block (RoPE) → LN','H [B, T, 256]'],'att',12.5)
g.box(F-205,628,130,40,['보조: 대조 0.3'],'loss',12); g.line((F-150,682),(F-150,668))
g.line((F,682),(F,652)); g.box(F,592,300,60,['4× Decoder Block','질의 8개: 교차(H) · 자기 · FFN'],'att2',12.5)
g.line((F,592),(F,552)); g.box(F,500,420,52,['활동 [8, T] · 존재 [8] · 방위 [8, 36] · 거리 [8, 8]','활동 = query_out(q) · frame_out(H)ᵀ'],'dec',12.5)
g.line((1060,500),(1060,456)); g.box(1060,420,330,36,['헝가리안 짝 → 2·BCE+dice · BCE · 0.3 CE · 0.1 CE'],'loss',12)
# distillation (option)
X=1395
g.line((X,1190),(X,1118)); g.box(X,1062,190,56,['meeting_voice ❄','교사 · M=1 장면만'],'msk',12.5); hl(g,X,1062,190,56); tag(g,X+97,1062,'증류')
g.line((X,1062),(X,1022)); g.box(X,972,190,50,['교사 π·πᵀ','[B, T, T] 같은 사람일 확률'],'msk',12)
g.line((X,972),(X,936)); g.box(X,890,190,46,['증류 BCE 0.5','학생 π·πᵀ와 비교'],'loss',12); hl(g,X,890,190,46)
g.line((1340,526),(X,526),(X,888)); g.txt(X+8,700,'학생 활동',12,c='mono'); g.txt(X+8,718,'→ π·πᵀ',12,c='mono')
# transcription
T_=1450
g.line((1300,500),(1300,404),(T_-100,404)); g.txt(1306,470,'활동 > 0.5',12,c='mono')
g.line((1520,1190),(1520,1140),arrow=False); g.line((1520,1140),(1540,1140),(1540,432),(1530,432),arrow=False)
g.box(T_,376,200,56,['C4 ❄','C2 + 마이크 쌍(SpaceMix)'],'frz',12.5)
g.line((T_,376),(T_,346)); g.box(T_,300,200,46,['화자마다 글자','→ cpWER'],'fix',12.5)
g.txt(1532,800,'오디오',12,'end','mono')
nextfigs.append(('meeting_x: 이제까지 한 것을 모은 회의 모델 (설계)','meeting_h를 바탕으로 평가 세트의 세 약점을 하나씩 겨냥한다. 탑 안쪽은 Fig. 1~6과 같다. 바뀐 것은 주황, 학습 때만 쓰는 교사(증류)는 점선이다. 그래프 파일 design/meeting_x.graph.yaml.',g))

# MC-SA
g=G(1560,1250,'MC-SA'); G.n-=1; g.key='ahx2'  # own marker id: the figures counted after this one keep theirs
g.txt(20,28,'MC-SA: 다채널 통합 화자·전사 모델 (설계만, 이번 일정에서는 학습하지 않음)',14.5,c='b')
for i,l in enumerate(('지금: 화자 구분(meeting)과 전사(C2·C4)를 따로 학습하고 Qwen 인코더는 얼림 · 마이크는 C4의 마지막 두 층 앞에서만 섞음',
                      '여기: ① 인코더를 마이크마다 공유 가중치로 돌리며 4·8·12·16·20층 뒤에서 마이크끼리 섞는다 (ChannelMix, 0에서 시작, M=1이면 0)',
                      '      ② 화자 질의 하나가 활동과 그 사람의 글자를 함께 낸다 · ③ 화자 구분 손실과 글자 손실을 같이 학습 (짝짓기 하나를 둘이 공유)',
                      '학습: 인코더 LoRA r=32 + ChannelMix + 줄 만들기 + 디코더 LoRA r=16 · 1단계 정답 활동으로 글자만 6,000스텝 → 2단계 전체 20,000스텝',
                      '비용(추정): 스텝당 약 15초(C2의 2.3초 × 마이크 수 × 인코더 역전파) × 26,000스텝 ≈ A100 4.5일 → 12/10 동결 전에 못 끝남')):
    g.txt(20,62+i*26,l,13,c='')
g.box(780,1190,1480,40,['마이크 1~4개 (켜진 것만) · audio [B, 4, S] · mask [B, 4] · 좌표 [B, 4, 2]'],'fix',13)
M_=330
g.line((M_,1190),(M_,1152)); stack(g,M_,1104,280,48); g.box(M_,1104,280,48,['log-mel 128','켜진 마이크마다 · [B, M, 128, F]'],'fix',12.5)
g.line((M_,1104),(M_,1074)); stack(g,M_,1028,280,46); g.box(M_,1028,280,46,['conv ×3 → Linear ❄','[B, M, N, 1024] (초당 약 13)'],'frz',12.5)
g.frame(M_-185,662,370,348); g.txt(M_,1000,'Qwen3-ASR 인코더 24층 · 마이크마다 공유 가중치',12.5,'middle','b')
g.line((M_,1028),(M_,978))
ys=[(938,'enc','층 1~4  (LoRA r=32)'),(884,'mix','ChannelMix'),(834,'enc','층 5~8'),(780,'mix','ChannelMix')]
for y,k,t in ys:
    if k=='enc': stack(g,M_,y,250,40,2,5); g.box(M_,y,250,40,[t],'frz',12.5)
    else: g.box(M_,y,250,36,[t,'같은 시각의 마이크끼리 + 쌍 토큰'],'att2',11.5); hl(g,M_,y,250,36)
for a_,b_ in ((938,920),(884,874),(834,816)): g.line((M_,a_),(M_,b_))
g.line((M_,780),(M_,760),arrow=False); g.txt(M_,750,'⋮  층 9~20, 12·16·20층 뒤에도 ChannelMix',12,'middle')
g.line((M_,736),(M_,716)); stack(g,M_,676,250,40,2,5); g.box(M_,676,250,40,['층 21~24'],'frz',12.5)
# pair tokens
Pp=760
g.line((Pp,1190),(Pp,1154)); g.box(Pp,1104,270,50,['쌍 특징 (meeting과 같은 계산)','PHAT · 위상 · 크기 차 · 좌표'],'fix',12.5)
g.line((Pp,1104),(Pp,1076)); g.box(Pp,1028,270,48,['쌍 인코더 (meeting_x에서)','함께 학습 · [B, 12, N, 128]'],'pos',12.5)
g.line((Pp,1028),(Pp,902),(457,902)); g.line((Pp,902),(Pp,798),(457,798)); g.txt(Pp+8,960,'쌍 토큰 p (K·V)',12,c='mono')
# pool, speakers
g.line((M_,676),(M_,648)); g.box(M_,592,280,54,['마이크 축 어텐션 풀링','[B, N, 1024] · 마이크 수와 무관'],'dec',12.5)
g.line((M_+140,619),(Pp-152,619)); g.box(Pp,590,300,58,['화자 질의 8개 → 4× 디코더 블록','교차(z) · 자기 · FFN → q [B, 8, 1024]'],'att2',12.5)
g.line((Pp,590),(Pp,546)); g.box(Pp,496,300,50,['활동 [8, N] = q·zᵀ','존재 [8] · 방위 [8, 36]'],'dec',12.5)
g.line((Pp,496),(Pp,456)); g.box(Pp,420,330,36,['헝가리안 짝 → 2·BCE+dice · BCE · 0.3 CE'],'loss',12)
# rows
R_=1220
g.line((M_+150,700),(R_,700),(R_,642)); g.txt(R_-10,692,'마이크별 h',12,'end','mono')
g.line((Pp+150,604),(R_-182,604)); g.txt(Pp+160,596,'q',12,c='mono')
g.line((Pp+150,521),(1080,521),(1080,568)); g.txt(1088,540,'활동 → 상태',12,c='mono')
g.box(R_,570,360,72,['줄 만들기 (질의마다)','마이크 토큰을 질의의 방향 가중치로 섞기','상태 StateTransform · 질의 FiLM → 2048'],'dec',12); hl(g,R_,570,360,72)
g.line((R_,570),(R_,522)); g.box(R_,462,360,60,['Qwen3 디코더 28층 ❄ + LoRA r=16','화자 줄마다 따로 · [B, 8, L, 151,936]'],'frz',12.5)
g.line((R_,462),(R_,442),arrow=False); g.line((R_,442),(R_-90,442),(R_-90,424)); g.line((R_,442),(R_+100,442),(R_+100,424))
g.box(R_-90,378,170,46,['lm_head ❄','짝 화자의 글자 CE 1.0'],'frz',12); g.box(R_+100,378,170,46,['state_head','상태 CE 0.2'],'loss',12)
for i,l in enumerate(('· 짝짓기 하나: 질의 k의 글자 정답 = 활동 손실에서 짝지어진 화자의 말',
                      '· 글자 손실의 기울기가 ChannelMix까지 흘러, 겹친 말을',
                      '  가르는 섞기를 글자로 직접 배운다',
                      '· 확인 못 한 것: M=1에서 C2와 같은 결과를 내는지,',
                      '  4마이크 × 60초 활성값이 메모리에 드는지')):
    g.txt(1010,1000+i*24,l,12.5)
MCSA=g

# meeting_m (phone)
g=G(1560,1250,'meeting_m'); G.n-=1; g.key='ahx3'  # own marker id: the figures counted after this one keep theirs
g.txt(20,28,'meeting_m: 스마트폰 한 대 안에서 도는 판 (구현됨, 학습 전)',14.5,c='b')
for i,l in enumerate(('무거운 곳은 화자 구분 모델(학습 가능 11M)이 아니라 얼린 Qwen3-ASR-1.7B다 → Qwen3-ASR-0.6B 하나로 바꾼다 (주황 = meeting_x에서 바뀐 것)',
                      '① 0.6B 인코더(1.86억, 폭 896, 18층 — 가중치 이름·모양 확인)를 화자 구분의 말소리 단서와 전사에 함께 쓴다',
                      '② 위치·목소리·융합·디코더는 meeting_x와 같은 구조·폭 → meeting_x best.pt에서 이어 받고 asr_in(896→256)만 새로 배운다',
                      '③ meeting_x를 교사로 활동·존재를 증류 (질의끼리 헝가리안으로 짝) · 10,000스텝, A100 약 1.5시간 (추정)',
                      '④ 전사는 학습 없이: 화자 구간을 잘라 0.6B로 전사 (서버판 cut과 같은 조각) · 인코더 토큰 재사용은 다음 단계')):
    g.txt(20,62+i*26,l,13)
g.box(780,1190,1480,40,['폰 마이크 1~4개 (보통 2~3개, 간격 약 0.1~0.15 m) · audio [1, 4, S] · mask · 기종별 좌표'],'fix',13)
A=190
g.line((A,1190),(A,1156)); g.box(A,1110,250,46,['log-mel 128 (기준 마이크)','[B, 128, F]'],'fix',12.5)
g.line((A,1110),(A,1082)); g.box(A,1002,250,80,['Qwen3-ASR-0.6B 인코더 18층 ❄','2·3·6·9·14·18층 은닉','[B, 6, T, 896]'],'frz',12.5); hl(g,A,1002,250,80); tag(g,A+129,1002,'1.7B → 0.6B')
g.line((A,1002),(A,972)); g.box(A,922,250,50,['층 가중합 softmax(w)','같은 순번 자리로 이어 받음'],'dec',12.5)
g.line((A,922),(A,894)); g.box(A,848,250,46,['asr_in  LN → 896→256','0에서 시작'],'dec',12.5); hl(g,A,848,250,46)
P=520
g.line((P,1190),(P,1158)); g.box(P,1100,290,58,['쌍 특징 (학습 없음)','PHAT · 위상 · 크기 차','+ SRP 36방위'],'fix',12)
g.line((P,1100),(P,1068)); g.box(P,1022,290,46,['pair_in · raw_in MLP','+ CLS'],'pos',12.5)
g.line((P,1022),(P,996)); g.box(P,950,290,46,['2× Pair Block','쌍 어텐션'],'att',12.5)
g.line((P,950),(P,926)); g.box(P,886,290,40,['CLS → 256  + srp_in'],'pos',12.5)
g.line((P,886),(P,866)); g.box(P,816,290,50,['3× Space Block (RoPE) → LN','M = 1이면 학습 벡터 하나'],'att',12.5)
V=850
g.line((V,1190),(V,1158)); g.box(V,1100,270,58,['ECAPA ❄ 192 (21M) · log-mel','기준 마이크 1개','60초에 3초 창 120개'],'frz',12)
g.line((V,1100),(V,1068)); g.box(V,1022,270,46,['ecapa_in + mel_in → voice_in','[B, T, 256]'],'voi',12.5)
g.line((V,1022),(V,926)); g.box(V,880,270,46,['1× Voice Block (RoPE) → LN','목소리 토큰 v'],'att',12.5)
F=1130
g.line((F,1190),(F,1156)); g.box(F,1112,160,44,['토큰 음량','energy_in 1→256'],'fus',12.5)
g.line((A,848),(A,760),(1090,760),arrow=False); g.txt(A+10,754,'a [B, T, 256]',12,c='mono')
g.line((P,816),(P,775),(1090,775),arrow=False); g.txt(P+10,770,'s',12,c='mono')
g.line((V,880),(V,790),(1090,790),arrow=False); g.txt(V+10,785,'v',12,c='mono')
g.line((1090,760),(1090,790),arrow=False); g.line((1090,775),(F-13,775)); g.plus(F,775); g.line((F,1112),(F,788)); g.txt(F+16,800,'e',12,c='mono')
g.txt(F+16,765,'s + v + e + a',12.5,c='mono')
g.line((F,764),(F,742)); g.box(F,682,300,60,['3× Fusion Block (RoPE) → LN','H [B, T, 256]'],'att',12.5)
g.line((F,682),(F,652)); g.box(F,592,300,60,['4× Decoder Block','질의 8개'],'att2',12.5)
g.line((F,592),(F,552)); g.box(F,500,420,52,['활동 [8, T] · 존재 [8] · 방위 [8, 36]','meeting_x와 같은 머리'],'dec',12.5)
g.line((1060,500),(1060,456)); g.box(1060,420,330,36,['헝가리안 짝 → 2·BCE+dice · BCE · 0.3 CE'],'loss',12)
# teacher
X=1395
g.line((X,1190),(X,1118)); g.box(X,1062,190,56,['meeting_x ❄','교사 (학습 때만)'],'msk',12.5); hl(g,X,1062,190,56); tag(g,X+97,1062,'증류')
g.line((X,1062),(X,1022)); g.box(X,972,190,50,['교사 활동 · 존재','질의끼리 헝가리안 짝'],'msk',12)
g.line((X,972),(X,936)); g.box(X,890,190,46,['증류 BCE 0.5','학생 활동·존재와 비교'],'loss',12); hl(g,X,890,190,46)
g.line((1340,526),(X,526),(X,888)); g.txt(X+8,700,'학생 활동',12,c='mono')
# transcription (left, reuses the encoder output)
g.line((45,1190),(45,560),(A-120,560)); g.txt(52,700,'기준 마이크',12,c='mono'); g.txt(52,718,'오디오',12,c='mono')
g.line((920,500),(700,500),(700,560),(A+120,560)); g.txt(710,552,'활동 > 0.5 구간',12,c='mono')
g.box(A,540,240,56,['화자 구간 자르기 (cut)','서버판과 같은 조각'],'fix',12)
g.line((A,540),(A,512)); g.box(A,460,240,52,['Qwen3-ASR-0.6B ❄','학습 없이 그대로'],'frz',12.5); hl(g,A,460,240,52)
g.line((A,460),(A,428)); g.box(A,384,240,44,['화자마다 글자 → cpWER'],'fix',12)
# what goes onto the phone
g.box(1130,212,780,112,[],'fix',12)
for i,l in enumerate(('폰에 올리는 것 (추정, 폰에서 재지 않음)',
                      '· Qwen3-ASR-0.6B int8: 9.38억 × 1바이트 ≈ 0.94 GB (인코더 1.86억 + 디코더)',
                      '· ECAPA 21M · 화자 구분 11M (ONNX int8) · 합계 약 1 GB',
                      '· 폰에서도 맥에서도 재지 않았다 — 크기만 가중치 파일에서 셈')):
    g.txt(752,236+i*25,l,13 if i else 13.5,c='b' if i==0 else '')
nextfigs.append(('MC-SA: 다채널 통합 화자·전사 모델 (설계만)','인코더 안쪽에서 마이크끼리 섞고, 화자 질의 하나가 언제·어디서·무엇을 함께 낸다. 겹쳐 그린 상자는 마이크마다 같은 가중치로 도는 부분, 주황은 지금 구조에 없는 새 부품이다. 학습하지 않는다. 그래프 파일 design/mc_sa.graph.yaml.',MCSA))
nextfigs.append(('meeting_m: 스마트폰에서 도는 판 (설계)','소개글의 "스마트폰·일상 기기"에 맞춰, 무거운 Qwen3-ASR-1.7B를 0.6B 하나로 바꾸고 그 인코더를 화자 구분과 전사가 나눠 쓴다. 화자 구분 부분은 meeting_x와 같고 meeting_x에서 증류한다. 주황은 meeting_x에서 바뀐 것이다. 그래프 파일 design/meeting_m.graph.yaml.',g))

css='''body{margin:0;background:#fff;color:#1b1b1b;font-family:"IBM Plex Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;line-height:1.55}main{max-width:1560px;margin:0 auto;padding:28px 20px 60px}h1{font-size:26px;margin:0 0 6px}h2{font-size:19px;margin:40px 0 4px}p{margin:0 0 12px;max-width:95ch}.s{overflow-x:auto;border:1px solid #ccc;border-radius:8px;padding:10px}svg{display:block;width:100%;height:auto}
svg text{white-space:pre;font-family:inherit;fill:#1b1b1b}.mono,code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}svg text.mono{font-family:ui-monospace,Menlo,monospace}svg text.b{font-weight:600}
rect{stroke:#555;stroke-width:1.2}.op{fill:#eee}.fix{fill:#f2f2f2}.frz{fill:#dfeaf7}.pos{fill:#cfe8d5}.voi{fill:#f6d3e0}.fus{fill:#fbeccb}.dec{fill:#ded3f2}.att{fill:#ffcfa8}.att2{fill:#f9a78b}.ffn{fill:#bfe3f2}.ln0{fill:#fdf6b2}.msk{fill:#e3e0da;stroke-dasharray:4 3}.loss{fill:#fff;stroke:#c0392b}.fr{fill:none;stroke:#888;stroke-dasharray:5 4}
.ln{fill:none;stroke:#333;stroke-width:1.5}.res{fill:none;stroke:#333;stroke-width:1.4;stroke-dasharray:5 3}.plus{fill:#fff;stroke:#333;stroke-width:1.4}pre{background:#f6f6f6;border:1px solid #ddd;border-radius:8px;padding:14px;overflow-x:auto;font-size:13px}.c{color:#6a7}.s1,.s2{}pre .s{overflow:visible;border:0;padding:0;color:#06c}table{border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid #ddd;padding:5px 14px;text-align:left}.n{text-align:right;font-family:ui-monospace,Menlo,monospace}'''

# ---------- index.html only: short figures that draw just what a model adds to meeting_b
def flow(g,x,y,items,h=56,gap=34,tags=None):
    """Boxes left to right with arrows; returns the (left, right, centre) of each box."""
    out=[]
    for i,(l,c,w) in enumerate(items):
        if i: g.line((x-gap,y+h/2),(x-2,y+h/2))
        g.box(x+w/2,y,w,h,l,c,12.5); out.append((x,x+w,x+w/2)); x+=w+gap
    for i,t in (tags or {}).items():
        a,b,cx=out[i]; g.box(cx,y+h+6,b-a-16,24,t,'dec',11.5)
    return out

g=G(1500,400,'meeting_h 요약')
g.txt(20,32,'H가 더한 것: 동결 ASR 인코더의 은닉층 (보라색은 추가 학습 모듈, ❄ 동결, 회색은 meeting_b와 같은 구조)',14,c='b')
r=flow(g,20,62,[(['기준 마이크','[B, S]'],'fix',140),(['log-mel 128','100프레임/초'],'fix',150),(['Qwen3-ASR 인코더 ❄','24층 · 317,477,504개'],'frz',220),
              (['6개 층을 읽음','2·4·8·12·18·24층'],'frz',190),(['층 가중합','softmax(w), w 6개'],'dec',190),(['asr_in','LN → Linear 1024→256'],'dec',210)])
g.txt(r[-1][1]+14,96,'a  [B,T,256]',13,c='mono')
g.frame(10,200,560,96,'meeting_b와 같음 (Fig. 1)')
for x,(l,w) in zip((30,215,400),((['위치 탑','s [B,T,256]'],165),(['목소리 탑','v [B,T,256]'],165),(['토큰 음량','e [B,T,256]'],150))): g.box(x+w/2,228,w,50,l,'fix',12.5)
g.plus(700,253); g.line((570,253),(688,253)); g.txt(600,244,'s + v + e',12.5,c='mono')
g.line((r[-1][2],118),(r[-1][2],170),(700,170),(700,241)); g.txt(712,190,'+ a',13,c='mono')
g.line((712,253),(758,253)); g.box(900,228,280,50,['융합 3층 + 디코더 4층','meeting_b와 같은 구조'],'fix',12.5); g.line((1040,253),(1078,253)); g.txt(1088,258,'누가 · 언제 · 어디서',13.5,c='b')
g.txt(20,340,'추가 파라미터 264,454개 (w 6개 + LN 2,048 + Linear 262,400) · 학습 대상 총 11,143,825개',13)
g.txt(20,366,'asr_in이 0에서 시작하므로 첫 스텝은 meeting_b와 같다. 인코더 안쪽은 아래 Fig. 10에 있다.',13)
h_brief=('모델 H (meeting_h): ASR 인코더 은닉층을 더한다','<code>meeting_b</code>에 동결 ASR 인코더의 6개 층 출력을 가중합해 더한 부분만 나타냈습니다. 인코더 내부 구조는 아래 Fig. 10에서 확인할 수 있습니다.',g)

g=G(1560,520,'C2 C3 요약')
g.txt(20,32,'C2 · C3: 화자마다 한 줄이 같은 소리를 듣고 자기 말만 쓴다 (보라색·주황색만 새로 학습, ❄ 동결)',14,c='b')
g.txt(20,60,'① 누가 언제',13,c='b')
r1=flow(g,20,72,[(['마이크 1~4개',''],'fix',140),(['meeting 모델','Fig. 1, 따로 학습'],'fix',180),(['활동 [K, T]','누가 언제'],'fix',160),(['화자 k가 보는 상태','0 무음 · 1 나만 · 2 남만 · 3 겹침'],'fix',260)])
g.txt(20,190,'② 소리 (기준 마이크 하나)',13,c='b')
r2=flow(g,20,202,[(['기준 마이크','→ log-mel 128'],'fix',160),(['인코더 1~18층 ❄','회의마다 한 번'],'frz',180),(['줄 수만큼 복사','[줄, 13n, 1024]'],'fix',160),
                  (['인코더 19~24층 ❄',''],'frz',250),(['C3만: StreamMix','2·4·6번째 층 뒤, 줄끼리'],'att2',230),(['투영 ❄','오디오 토큰 [줄, 13n, 2048]'],'frz',230)],
         tags={3:'층마다 StateTransform · LoRA(q, v) r=8',5:'StateTransform (2048)'})
g.line((r1[3][2],128),(r1[3][2],160),(r2[3][2],160),(r2[3][2],200)); g.txt(r1[3][2]+10,152,'상태',12.5)
g.txt(20,330,'③ 글자',13,c='b')
r3=flow(g,20,342,[(['프롬프트 + 오디오 토큰','오디오 자리에 끼움'],'fix',220),(['Qwen3 디코더 28층 ❄','Qwen3-ASR-1.7B'],'frz',240),(['lm_head ❄','2048→151,936'],'frz',170)],tags={1:'LoRA r=16 (q k v o gate up down)'})
g.line((r2[-1][2],290),(r2[-1][2],316),(r3[0][2],316),(r3[0][2],340)); g.txt(r3[-1][1]+14,376,'화자 k의 글자',13.5,c='b')
g.box(r3[2][2]+330,342,190,56,['state_head','2048→4, 학습 때 상태 맞히기'],'loss',12); g.line((r3[1][2]+70,342),(r3[1][2]+70,326),(r3[2][2]+330,326),(r3[2][2]+330,340))
g.txt(20,452,'새로 배우는 것: C2 17,702,916개, C3 19,877,892개 (StreamMix 2,174,976개를 더함) · 나머지는 모두 동결',13)
g.txt(20,478,'손실 = 글자 교차 엔트로피(그 화자의 말) + 0.2 × 상태 교차 엔트로피. 층 안쪽은 아래 Fig. 12, 부품 크기는 Fig. 13에 있다.',13)
c_brief=('모델 C2 · C3 (trackc2): 화자마다 한 줄로 전사한다','<code>meeting_b</code>의 화자 활동 출력을 받아, 동결 Qwen3-ASR에 학습 가능한 모듈(StateTransform · LoRA · StreamMix)만 결합한 구조입니다.',g)
H_TAPS=(2,4,8,12,18,24)  # the encoder layers meeting_h reads (meeting/asr.py ASR_LAYERS)
C_ROWS=((0,30,0),(30,160,1),(160,230,3),(230,380,2),(380,440,0)),((0,30,0),(30,160,2),(160,230,3),(230,380,1),(380,440,0))  # two talkers' states, for the folded C2·C3 box

# what each model uses, for the cards at the top of chapter 10: (name, params, line, parts on, figure title, group)
# the cards are grouped by how far the model reaches into the ASR
GROUPS=('ASR 없음 · 화자 구분만 학습','ASR 사용 · 동결한 ASR에 소리만 넘김','ASR 은닉층까지 · 동결 ASR 인코더의 은닉층을 화자 구분에 씀','ASR까지 파인튜닝 · ASR에 LoRA를 붙여 함께 학습')
PARTS=(('위치','pos'),('목소리','voi'),('ASR 은닉층','dec'),('글자','att'))
CARDS=(('meeting_b','10,879,371개','주 모델. 마이크 1~4개를 무작위로 배운다',(1,1,0,0),'전체 구조',0),
       ('meeting_b12','','마이크 1·2개로만 배운다',(1,1,0,0),'전체 구조',0),
       ('meeting_voice','','위치 입력·twin·목소리 가리기 없이 (위치 줄기는 있지만 안 씀)',(0,1,0,0),'전체 구조',0),
       ('meeting_b_nolevel','10,857,227개','마이크별 절대 음량을 뺀다',(1,1,0,0),'전체 구조',0),
       ('meeting_h','11,143,825개','ASR 인코더 은닉층을 더한다',(1,1,1,0),'모델 H',2),
       ('c2 · c3','C2 17.7M · C3 19.9M 학습','화자마다 한 줄로 전사한다',(1,1,1,1),'모델 C2',3),
       ('GSS','학습 없음','마이크 여러 개로 분리한 뒤 동결 ASR로 전사',(1,1,0,1),'GSS',1))

def card_svg(on):
    cells=''.join(f'<rect x="{i*46+1}" y="1" width="42" height="18" rx="4" class="{c if v else "off"}"/>' for i,((_,c),v) in enumerate(zip(PARTS,on)))
    return f'<svg viewBox="0 0 184 20" class="mcard-glyph" aria-hidden="true">{cells}</svg>'


def picker(seq: list[tuple[str, str, G, str]]) -> str:
    """Show the four experiments in order and distinguish their processing paths."""
    rows: tuple[tuple[str, ...], ...] = (
        ("model-meeting", "11장", "<code>meeting_b</code>와 대조군 셋", "회의 모델 학습", "없음", "없음"),
        ("model-g-frozen", "12장", "자르기", "<code>meeting_b</code>", "기준 마이크에서 구간만 자름", "동결 Qwen3-ASR"),
        ("model-g-frozen", "12장", "GSS", "<code>meeting_b</code>", "GSS로 다채널 음원 분리", "동결 Qwen3-ASR"),
        ("model-g-hidden", "13장", "<code>meeting_h</code>", "동결 ASR 인코더 은닉층을 더해 회의 모델 학습", "없음", "없음"),
        ("model-g-tuned", "14장", "C2 · C3", "<code>meeting_b</code>", "화자별 활동 상태를 ASR에 입력", "Qwen3-ASR에 LoRA 적용"),
        ("model-g-tuned", "14장", "SASR (백본 3종)", "<code>meeting_b</code>", "경량 분리기 학습", "경량 백본에 LoRA 적용"),
    )
    body: str = "".join(
        f'<tr><th scope="row"><a href="#{anchor}">{chapter}</a><span class="sys-sub">{model}</span></th>'
        f'<td>{who}</td><td>{audio}</td><td>{asr}</td></tr>'
        for anchor, chapter, model, who, audio, asr in rows
    )
    return (
        '<ol style="list-style: none; padding-inline-start: 0;">'
        '<li><strong>실험 1 · 공간·음색 기반 화자 구분</strong> (<a href="#model-meeting">11장</a>): 먼저 공간 단서와 목소리를 함께 활용해 누가 언제 말했는지 구분하는 화자 질의 모델 <code>meeting_b</code>와 세 대조군(<code>b12</code> · <code>voice</code> · <code>nolevel</code>)을 학습했습니다.</li>'
        '<li><strong>실험 2 · 동결 ASR 결합 전사</strong> (<a href="#model-g-frozen">12장</a>): 발화 구간을 찾은 뒤에는 기존 전사기(동결 <code>Qwen3-ASR</code>)를 연결해 구간 자르기와 다채널 GSS 음원 분리로 화자별 대화를 받아쓸 수 있는지 확인했습니다.</li>'
        '<li><strong>실험 3 · ASR 은닉층을 활용한 화자 구분</strong> (<a href="#model-g-hidden">13장</a>): 반대로 동결 ASR 인코더가 음성을 처리하며 추출한 6개 층 특징을 화자 구분에도 활용해 보았고, 이렇게 만든 <code>meeting_h</code>가 화자 구분 평균 1위를 기록했습니다.</li>'
        '<li><strong>실험 4 · 화자 조건부 ASR 파인튜닝</strong> (<a href="#model-g-tuned">14장</a>): 마지막으로 화자별 발화 정보를 이용해 전사기 자체를 LoRA로 추가 학습한 <code>C2 · C3</code>와 경량 분리기 기반 <code>SASR</code>(백본 3종)까지 실험했습니다.</li>'
        '</ol>'
        '<div class="mcards">'
        '<div class="mcard"><div class="mcard-head"><strong>① 화자 구분</strong></div><div class="mcard-line">마이크 1~4개 오디오에서 참석자별 발화 구간을 추정합니다(<code>meeting_b</code> · <code>meeting_h</code>).</div></div>'
        '<div class="mcard"><div class="mcard-head"><strong>② 화자별 처리</strong></div><div class="mcard-line">구간 자르기 · GSS 다채널 분리 · 화자 상태 변환 · 경량 분리기 중 하나로 화자별 신호를 준비합니다.</div></div>'
        '<div class="mcard"><div class="mcard-head"><strong>③ 다화자 전사</strong></div><div class="mcard-line">동결 <code>Qwen3-ASR</code> 또는 LoRA 파인튜닝 백본으로 각 화자의 발화를 받아씁니다.</div></div>'
        '</div>'
        '<div tabindex="0" role="region" aria-labelledby="cap-model-flow" class="table-wrap" style="margin-block-start:1rem"><table>'
        '<caption id="cap-model-flow">표 10.1 · 실험별 화자 구분·화자별 처리·전사 방식<span class="cap-sub">화자 구분 전용 모델은 ①에서 끝나며, 전사 실험(12·14장)은 동일한 <code>meeting_b</code> 발화 구간 위에서 ②·③ 방식만 바꿔 비교합니다.</span></caption>'
        '<thead><tr><th scope="col" style="width:10rem">장 · 모델</th><th scope="col">① 화자 구분</th><th scope="col">② 화자별 처리</th><th scope="col">③ 전사</th></tr></thead>'
        f'<tbody>{body}</tbody></table></div>'
        '<div class="remark" style="margin-block-start:1rem"><strong>미완성 통합 모델 (<code>C4</code>, <code>trackc2/c4</code>)</strong> · 다채널 공간 특징을 ASR 인코더에 직접 넣어 화자별로 전사하는 통합 모델까지 구현했으나, Colab에서 A100을 확보하지 못해 기한 안에 본 학습을 마치지 못했습니다.</div>\n'
    )


# ---------- C2·C3 and GSS as towers (interactive page only): read bottom-up like Fig. 1, each tower folds into one box
def fold_boxes(g,L,summaries,badge=None):
    """The folded box of every tower (drawn at the origin; the page moves it) and its fold button, as in overview()."""
    for name,(x0,y0,x1,y1) in L['full'].items():
        title,lines,cls,art=summaries[name]; w,h=L['fold'][name]
        g.raw(f'<g class="colbox" data-col="{name}" data-id="col.{name}" tabindex="0" role="button" aria-label="{E(title)} 펼치기">')
        g.raw(f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" class="{cls} cb"/>')
        g.txt(w/2,32,title,18,'middle','b'); g.raw(art)
        for i,l in enumerate(lines): g.txt(w/2,h-38-(len(lines)-1-i)*20,l,12.5,'middle')
        g.txt(w/2,h-14,'▾ 눌러서 펼치기',12.5,'middle','hintt')
        if badge and name in badge: g.raw(f'<rect x="{w-132}" y="-11" width="122" height="22" rx="11" style="fill:#fff;stroke:#888"/>'); g.txt(w-71,4,badge[name],11.5,'middle','b')
        g.raw('</g>')
        g.raw(f'<g class="fold" data-col="{name}" role="button" tabindex="0" aria-label="접기"><rect x="{x0+2}" y="{y1+12}" width="62" height="24" rx="5" class="foldr"/>')
        g.txt(x0+33,y1+29,'▴ 접기',12.5,'middle','b'); g.raw('</g>')
def twire(g,key,name,label):
    g.raw(f'<g class="hit" data-id="{key}" data-wire="{name}"><path class="ln" marker-end="url(#@)"/>'); g.txt(0,0,label,13,'middle','b'); g.raw('</g>')
def nested_fig1(g,x,y,w,key,title):
    """Fig. 1 as it is, scaled into a tower (its own arrow id, so the page keeps unique ids)."""
    f=overview(); s=f.svg(); s=re.sub(r' style="[^"]*"','',s,count=1)
    s=s.replace('<svg ',f'<svg x="{x}" y="{y}" width="{w}" height="{w*f.h/(f.w+24):.0f}" ',1)
    g.on('hit',key); g.frame(x-14,y-34,w+28,w*f.h/(f.w+24)+48); g.txt(x-2,y-12,title,13.5,c='b'); g.raw(s); g.off()
    return y-34
def who_col(g,W,keys,mics,boxes,title):
    """The meeting model's tower: microphones, Fig. 1 in full, then what C2·C3 or GSS take from it. Returns the top."""
    g.on('col','who'); g.on('hit',keys[0]); g.txt(W,1235,mics,14,'middle','b'); g.off(); g.line((W,1220),(W,1194))
    y=nested_fig1(g,W-330,660,660,keys[1],title)
    for k,(l,c) in zip(keys[2:],boxes):
        g.line((W,y),(W,y-22)); y-=72; g.on('hit',k); g.box(W,y,340,50,l,c,12.5); g.off()
    g.off(); return y
def state_art(p,rows=C_ROWS,act=False):
    """Two talkers over time; coloured by what each one sees (C2·C3) or just by who speaks (GSS). A cursor reads it."""
    cls={0:'#f2f2f2',1:None,2:'#e3e0da',3:'#f9a78b'}; o=[]
    for r,(segs,col) in enumerate(zip(rows,('#cfe8d5','#f6d3e0'))):
        y=50+r*30; o.append(f'<text x="38" y="{y+14}" font-size="12" text-anchor="end" font-weight="700">{"AB"[r]}</text>')
        for a,b,st in segs:
            fill=(col if st in (1,3) else '#f2f2f2') if act else (cls[st] or col)
            o.append(f'<rect x="{44+a*0.6:.1f}" y="{y}" width="{(b-a)*0.6:.1f}" height="20" style="fill:{fill};stroke:#999;stroke-width:.8"/>')
            if not act and b-a>=70: o.append(f'<text x="{44+(a+b)*0.3:.1f}" y="{y+14}" font-size="10.5" text-anchor="middle">{"0123"[st]}</text>')
    o.append(f'<line id="{p}-cur" x1="44" y1="44" x2="44" y2="106" stroke="#d35400" stroke-width="2"/>')
    o.append(f'<text x="165" y="124" font-size="11" text-anchor="middle" fill="#777">{"누가 언제 말하나 (0.25초마다)" if act else "0 무음 · 1 나만 · 2 남만 · 3 겹침"}</text>')
    o.append(f'<text x="165" y="138" font-size="11" text-anchor="middle" fill="#777">{"→ 말한 구간을 턴으로" if act else "같은 순간도 화자마다 다르게 읽는다"}</text>')
    return ''.join(o)
def mix_art(p):
    o=[]; dots=[(56,'A1','#cfe8d5'),(110,'A2','#f6d3e0'),(190,'B1','#cfe8d5'),(244,'B2','#f6d3e0'),(298,'B3','#ffcfa8')]
    for i,(a,b) in enumerate([(0,1),(2,3),(2,4),(3,4)]):
        xa,xb=dots[a][0],dots[b][0]; o.append(f'<path id="{p}-m{i}" d="M{xa} 92 Q{(xa+xb)/2} {92-(18+abs(xb-xa)/4)} {xb} 92" fill="none" stroke="#c0392b" stroke-width="2.2" opacity=".15"/>')
    for x,n,c in dots: o.append(f'<circle cx="{x}" cy="98" r="12" style="fill:{c};stroke:#555"/><text x="{x}" y="102" font-size="10.5" text-anchor="middle" font-weight="700">{n}</text>')
    o.append('<line x1="150" y1="56" x2="150" y2="114" stroke="#888" stroke-dasharray="4 3"/>')
    o.append('<text x="165" y="132" font-size="11" text-anchor="middle" fill="#777">회의 A의 줄 2개 | 회의 B의 줄 3개</text>')
    o.append('<text x="165" y="146" font-size="11" text-anchor="middle" fill="#777">C3: 같은 회의의 줄끼리만 서로 본다</text>')
    return ''.join(o)
def words_art(p):
    o=[]
    for r,c in enumerate(('#cfe8d5','#f6d3e0')):
        y=56+r*34; o.append(f'<text x="38" y="{y+15}" font-size="12" text-anchor="end" font-weight="700">줄{r+1}</text>')
        for i,(a,w) in enumerate(((0,44),(48,30),(82,56),(142,40),(186,66),(256,34))[:6 if r==0 else 4]):
            o.append(f'<rect id="{p}-w{r}{i}" x="{46+a+(24 if r else 0)}" y="{y}" width="{w}" height="20" rx="3" style="fill:{c};stroke:#999" opacity="0"/>')
    o.append('<text x="165" y="132" font-size="11" text-anchor="middle" fill="#777">줄마다 그 화자의 말만 쓴다</text>')
    return ''.join(o)
def mask_art():
    o=[]
    for f in range(7):
        for t in range(14):
            v=math.sin(t*0.7+f)+0.6*math.cos(f*1.3-t*0.4); c='#3b7dd8' if v>0.3 else ('#e07b39' if v<-0.4 else '#ddd')
            o.append(f'<rect x="{40+t*11}" y="{46+f*10}" width="10" height="9" style="fill:{c};stroke:none"/>')
    o.append(f'<path d="M200 80 H214" stroke="#aaa" stroke-width="1.1"/><path d="M214 76 L220 80 L214 84" fill="none" stroke="#777"/>')
    o.append('<text x="262" y="72" font-size="12" text-anchor="middle" font-weight="600">MVDR</text><text x="262" y="90" font-size="11" text-anchor="middle" fill="#777">화자마다</text>')
    o.append('<text x="165" y="132" font-size="11" text-anchor="middle" fill="#777">주파수·시각마다 누구 소리인지 나누고</text>')
    o.append('<text x="165" y="146" font-size="11" text-anchor="middle" fill="#777">그 비율로 빔포머를 만든다</text>')
    return ''.join(o)
def text_art():
    o=[]
    for r,(c,segs) in enumerate((('#3b7dd8',((0,60),(130,70))),('#e07b39',((70,50),)))):
        y=54+r*30; o.append(f'<text x="38" y="{y+14}" font-size="12" text-anchor="end" font-weight="700">{"AB"[r]}</text>')
        for a,w in segs: o.append(f'<rect x="{46+a}" y="{y}" width="{w}" height="20" rx="3" style="fill:{c};fill-opacity:.25;stroke:{c}"/><text x="{46+a+w/2}" y="{y+14}" font-size="10" text-anchor="middle">“…”</text>')
    o.append('<text x="165" y="132" font-size="11" text-anchor="middle" fill="#777">조각마다 전사하고 화자별로 잇는다</text>')
    return ''.join(o)

def c_towers():
    g=G(2000,1300,'C2 C3 구조'); g.live=True
    W,E,D=360,1000,1700; L={'full':{}}
    top=who_col(g,W,('c.mics','c.meeting','c.act','c.state'),'마이크 1~4개 [회의, 4, S]',
                ((['활동 [K, T] · 0.125초마다','시험: meeting 출력 / 학습: 정답 + 오류'],'fix'),(['화자 k가 보는 상태 [줄, T]','0 무음 · 1 나만 · 2 남만 · 3 겹침'],'fix')),
                'meeting 모델 = Fig. 1 meeting_b 그대로 (따로 학습, 출력만 쓴다)')
    L['full']['who']=(W-350,top,W+350,1206); L['wo']={'who':(W,top)}
    # sound: the frozen encoder with a state per row
    g.on('col','enc')
    g.on('hit','c.ref'); g.txt(E,1235,'기준 마이크 [회의, S]',14,'middle','b'); g.line((E,1220),(E,1182)); g.box(E,1130,280,50,['log-mel 128','Whisper 방식 · 회의마다 한 번'],'fix',12.5); g.off()
    g.line((E,1130),(E,1093)); g.on('hit','c.stem'); g.box(E,1045,300,46,['conv2d ×3 → Linear ❄','시간 ÷8 → 초당 약 13토큰 · 폭 1024'],'frz',12); g.off()
    g.line((E,1045),(E,1024)); g.on('hit','c.enc1'); g.box(E,966,300,56,['인코더 1~18층 ❄','회의마다 한 번 · 기울기 없음'],'frz',12.5); g.off()
    g.line((E,966),(E,946)); g.on('hit','c.copy'); g.box(E,898,300,46,['x[owner]: 줄 수만큼 복사','[줄, 13n, 1024]'],'fix',12.5); g.off()
    g.line((E,898),(E,858))
    g.on('hit','c.enc2'); g.frame(E-180,650,360,216,'× 6 (19~24층)'); g.off()
    g.on('hit','c.fddt'); g.box(E,814,300,40,['StateTransform (s = 그 줄의 상태)','x · scale[s] + shift[s]'],'dec',12); g.off()
    g.line((E,814),(E,794)); g.on('hit','c.enc2'); g.box(E,746,300,46,['인코더 층 ❄','q · v에 LoRA r=8 (학습)'],'frz',12.5); g.off()
    g.line((E,746),(E,728)); g.on('hit','c.mix'); g.box(E,684,300,42,['StreamMix (C3만)','2·4·6번째 층 뒤 · 같은 회의의 줄끼리'],'att2',12); g.off()
    g.line((E,684),(E,648)); g.on('hit','c.proj'); g.box(E,600,300,46,['투영 ❄','1024 → 2048'],'frz',12.5); g.off()
    g.line((E,600),(E,580)); g.on('hit','c.tokst'); g.box(E,532,300,46,['StateTransform (2048)','오디오 토큰에도 상태별 scale · shift'],'dec',12); g.off()
    g.on('hit','c.sw'); g.line((E-165,834),(E-200,834),(E-200,555),(E-152,555),c='res'); g.raw(f'<text transform="translate({E-207} 700) rotate(-90)" font-size="12" text-anchor="middle">같은 상태</text>'); g.off()
    g.off(); L['full']['enc']=(E-220,532,E+220,1206); L['wo']['enc']=(E,532)
    # words: the frozen decoder, one row per talker
    g.on('col','dec')
    g.on('hit','c.prompt'); g.box(D,1130,400,50,['프롬프트 (Qwen3-ASR 채팅 틀)','오디오 자리 13n개 + "language English<asr_text>"'],'fix',12); g.off()
    g.line((D,1130),(D,1093)); g.on('hit','c.place'); g.box(D,1045,400,46,['오디오 자리에 끼우기','자리 표시의 임베딩 → 오디오 토큰 (masked_scatter)'],'fix',12); g.off()
    g.line((D,1045),(D,1012)); g.on('hit','c.dec'); g.box(D,930,300,80,['Qwen3 디코더 28층 ❄','Qwen3-ASR-1.7B의 언어 모델','줄마다 따로, 자기 오디오만 본다'],'frz',12.5); g.off()
    g.on('hit','c.lora'); g.line((D+150,970),(D+168,970),arrow=False); g.box(D+254,948,172,44,['LoRA r=16 (학습)','q k v o gate up down'],'dec',11.5); g.off()
    g.line((D,930),(D,904),arrow=False); g.line((D-110,904),(D+110,904),arrow=False); g.line((D-110,904),(D-110,888)); g.line((D+110,904),(D+110,888))
    g.on('hit','c.lm'); g.box(D-110,842,190,46,['lm_head ❄','2048 → 151,936'],'frz',12.5); g.line((D-110,842),(D-110,822)); g.txt(D-110,814,'화자 k의 글자 → 글자 CE',13,'middle','b'); g.off()
    g.on('hit','c.shead'); g.box(D+110,842,190,46,['state_head','2048 → 4 · 학습 때만'],'loss',12.5); g.line((D+110,842),(D+110,822)); g.txt(D+110,814,'상태 0~3 → 0.2 × 상태 CE',13,'middle','b'); g.off()
    g.off(); L['full']['dec']=(D-230,800,D+345,1206)
    twire(g,'c.sw','state','상태 [줄, T]'); twire(g,'c.tw','tok','오디오 토큰 [줄, 13n, 2048]')
    L['wires']=[{'name':'state','from':'who','to':'enc','fo':L['wo']['who'],'ti':(E-150,834),'fd':60,'lane':24,'rank':0},
                {'name':'tok','from':'enc','to':'dec','fo':L['wo']['enc'],'ti':(D-200,1068),'fd':110,'lane':24,'rank':0}]
    L.update(fold={'who':(330,200),'enc':(330,200),'dec':(330,200)},gap={'who':80,'enc':80},base=1206,order=['who','enc','dec'])
    fold_boxes(g,L,{'who':('누가 언제 → 상태',['meeting 모델(Fig. 1)의 활동 → 화자별 상태'],'fix',state_art('cz')),
                    'enc':('Qwen3-ASR 인코더 ❄',['학습: StateTransform · LoRA r=8 · StreamMix'],'frz',mix_art('cz')),
                    'dec':('Qwen3 디코더 ❄ + LoRA',['학습: LoRA r=16 · state_head'],'frz',words_art('cz'))},badge={'who':'Fig. 1 모델 포함'})
    del L['wo']; g.layout=L; return g

def g_towers():
    g=G(2000,1300,'GSS 구조'); g.live=True
    W,S,R=360,1060,1640; L={'full':{}}
    top=who_col(g,W,('g.mics','g.meeting','g.act','g.seg'),'마이크 M개 [M, S]',
                ((['활동 [K, T] · 0.25초마다','meeting 모델의 예측 / 정답(참고치)'],'att'),(['구간(턴)으로','0.5초 안의 틈은 잇고 앞뒤 0.1초 넓힘'],'fix')),
                'meeting 모델 = Fig. 1 meeting_b 그대로 (출력만 쓴다)')
    L['full']['who']=(W-350,top,W+350,1206)
    g.on('col','sep')
    g.on('hit','g.stft'); g.txt(S,1235,'같은 녹음, 마이크 2개 이상',14,'middle','b'); g.line((S,1220),(S,1182)); g.box(S,1130,300,50,['STFT 1024 / hop 256','X [M, 513, F]'],'fix',12.5); g.off()
    g.line((S,1130),(S,1093)); g.on('hit','g.dir'); g.box(S,1045,300,46,['방향만 남김','z = x / ‖x‖'],'fix',12.5); g.off()
    g.line((S,1045),(S,1006)); g.on('hit','g.em'); g.box(S,940,300,64,['cACGMM EM 20회','클래스: 말한 화자들 + 잡음 1개','γₖ ∝ πₖ(t)·|Bₖ|⁻¹·(zᴴBₖ⁻¹z)⁻ᴹ'],'fix',12); g.off()
    g.on('hit','g.prior'); g.box(S-245,950,150,44,['활동 사전확률','말 안 한 화자는 0'],'att',12); g.line((S-170,972),(S-152,972)); g.off()
    g.line((S,940),(S,918)); g.on('hit','g.cov'); g.box(S,862,320,56,['공분산','Φₖ: 녹음 전체 · Φₙ: 그 턴 앞뒤 2초'],'fix',12.5); g.off()
    g.line((S,862),(S,842)); g.on('hit','g.mvdr'); g.box(S,796,300,46,['MVDR (Souden)','w = Φₙ⁻¹Φₖ e / tr(Φₙ⁻¹Φₖ)'],'fix',12.5); g.off()
    g.line((S,796),(S,776)); g.on('hit','g.out'); g.box(S,730,300,46,['ISTFT → 화자 k의 턴 음성','빔포머가 크기를 바꿈 → 정규화'],'fix',12); g.off()
    g.off(); L['full']['sep']=(S-330,730,S+170,1206)
    g.on('col','asr')
    g.on('hit','g.sound'); g.txt(R,1235,'기준 마이크',14,'middle','b'); g.line((R,1220),(R,1092)); g.box(R,1000,380,90,['자르기 방법','cut: 기준 마이크에서 그 구간을 자름','gss: 왼쪽의 분리 음성을 쓴다'],'fix',12.5); g.off()
    g.line((R,1000),(R,978)); g.on('hit','g.asr'); g.box(R,922,300,56,['Qwen3-ASR-1.7B ❄','조각마다 전사 · 같은 소리는 한 번'],'frz',12.5); g.off()
    g.line((R,922),(R,900)); g.on('hit','g.join'); g.box(R,844,300,56,['화자별로 잇기','시각 순으로 이어 cpWER를 잰다'],'loss',12.5); g.off()
    g.off(); L['full']['asr']=(R-210,844,R+200,1206)
    twire(g,'g.aw','act','활동 + 턴'); twire(g,'g.tw','turn','턴 (구간)'); twire(g,'g.sw','sep','분리 음성')
    L['wires']=[{'name':'act','from':'who','to':'sep','fo':(W,top),'ti':(S-320,972),'fd':70,'lane':24,'rank':0},
                {'name':'turn','from':'who','to':'asr','fo':(W,top),'ti':(R-190,1022),'fd':60,'lane':18,'rank':1},
                {'name':'sep','from':'sep','to':'asr','fo':(S,730),'ti':(R-190,1068),'fd':120,'lane':44,'rank':0}]
    L.update(fold={'who':(330,200),'sep':(330,200),'asr':(330,200)},gap={'who':70,'sep':80},base=1206,order=['who','sep','asr'])
    fold_boxes(g,L,{'who':('누가 언제 → 턴',['meeting 모델(Fig. 1) 또는 정답 활동'],'att',state_art('gz',act=True)),
                    'sep':('GSS 분리 (학습 없음)',['cACGMM 20회 → 화자마다 MVDR'],'fix',mask_art()),
                    'asr':('전사',['Qwen3-ASR ❄ → 화자별로 잇기 → cpWER'],'frz',text_art())},badge={'who':'Fig. 1 모델 포함'})
    g.layout=L; return g


def index_seq():
    """Figures in the order index.html shows them; 'more' ones are folded under the one before."""
    return ([(figs[0][0],figs[0][1],figs[0][2],'main')]+[(t,c,g,'more') for t,c,g in figs[1:]]
            +[(*more[3],'main'),(*h_brief,'main'),('H의 안쪽: 동결 ASR 인코더와 층 읽기',*more[0][1:],'more'),(*c_brief,'main'),('C2 · C3의 안쪽: 인코더·디코더 층',*more[1][1:],'more'),(*more[2],'more')])


# chapters 12-14 are cut by how far a model reaches into the ASR (the same groups as the cards): a new chapter starts before the first figure of the group
SUBHEADS={'GSS와 전사 경로':('12','model-g-frozen',GROUPS[1],'<p><code>meeting_b</code>가 추정한 동일한 발화 구간을 기준 마이크에서 그대로 잘라 넣을 때와, 다채널 비학습 음원 분리인 GSS(cACGMM + MVDR)로 겹친 음성을 분리해 넣을 때를 비교합니다. 두 경로 모두 <code>Qwen3-ASR-1.7B</code>는 동결한 채 신호만 넘기며, 잡음이 있는 3개 세트에서 5세션씩 채점했습니다(<a href="#lb-wer" data-goto-anchor="lb-wer">표 15.2</a>).</p>'),
          '모델 H':('13','model-g-hidden',GROUPS[2],'<p><code>meeting_h</code>는 동결한 <code>Qwen3-ASR</code> 오디오 인코더의 6개 층(2·4·8·12·18·24층)에서 얻은 특징을 가중합해 화자 구분에 활용합니다. 이때 전사는 수행하지 않습니다.<br><code>meeting_b</code>보다 학습 파라미터가 264,454개 늘어 총 11,143,825개를 학습합니다. 동결된 인코더의 파라미터 317,477,504개는 이 수에 포함하지 않습니다.<br>화자 구분 정확도는 네 가지 마이크 조건의 평균으로 1위를 기록했습니다(<a href="#lb-spk" data-goto-anchor="lb-spk">표 15.1</a>).</p>'),
          '모델 C2':('14','model-g-tuned',GROUPS[3],'<p><code>meeting_b</code>의 발화 구간을 바탕으로 전사기 자체를 LoRA로 파인튜닝한 두 갈래입니다. <code>C2 · C3</code>는 시점별 화자 상태(무음·단독·타인·겹침)를 <code>Qwen3-ASR</code>에 주입해 화자마다 한 줄씩 전사하며(<code>C3</code>는 화자 스트림 간 어텐션 <code>StreamMix</code> 추가), <code>SASR</code>은 경량 신경망 분리기 뒤에 경량 전사 백본 3종(Parakeet · Cohere nano · Moonshine)을 결합해 학습합니다(<a href="#lb-wer" data-goto-anchor="lb-wer">표 15.2</a>).</p><p>학습 파라미터는 LoRA를 포함해 <code>C2</code>가 17,702,916개, <code>C3</code>가 19,877,892개이며, <code>SASR</code>은 분리기 538,906개와 각 백본의 LoRA만 학습합니다.</p>')}


def index_blocks(seq, lo, hi):
    out=''
    for i,(t,c,g,kind) in enumerate(seq,1):
        if not lo<=i<=hi: continue
        cap=E(c).replace('&lt;code&gt;','<code>').replace('&lt;/code&gt;','</code>')
        fig=f'<figure class="fig-box arch"><div class="arch-scroll">{g.svg()}</div><figcaption>{cap}</figcaption></figure>'
        if kind=='main':
            for key,(num,hid,label,text) in SUBHEADS.items():
                if t.startswith(key):
                    out+=(f'</section>\n\n<section class="chapter-section" id="{hid}">\n<h2 id="ch-{hid}" class="chapter-h2" data-d1-title="{num}. {E(label)}">'
                          f'<span class="sec-num">{num}.</span>{E(label)}</h2>\n{text}\n')
            number: str = '11.1' if i == 1 else f'Fig. {i}'
            title: str = f'{E(t)} · Fig. 1' if i == 1 else E(t)
            out+=(f'<div class="subtopic-block"><h3 id="arch-fig-{i}" class="subtopic-h3" data-subtopic="{number} {title}"><span class="sub-num">{number}</span>{title}</h3>{fig}</div>\n')
        else:
            out+=f'<details class="arch-more" id="arch-fig-{i}"><summary><span class="sub-num">Fig. {i}</span>{E(t)}</summary>{fig}</details>\n'
    return out



def figures(items, start=1):
    return ''.join(f'<h2>Fig. {i}. {E(t)}</h2><p>{E(c)}</p><div class="s">{g.svg()}</div>' for i, (t, c, g) in enumerate(items, start))


def page():
    body = (figures(figs) + '<h1 style="margin-top:56px">A100에서 학습하는 모델과 전사</h1><p>H·C2·C3는 학습을 마쳤다.</p>' + figures(more, len(figs) + 1)
            + '<h1 style="margin-top:56px">C4: 마이크 여러 개를 전사에 직접 쓴다 (학습 전)</h1><p>제출 페이지(index.html)에는 아직 넣지 않았다.</p>'
            + figures(c4figs, len(figs) + len(more) + 1)
            + '<h1 style="margin-top:56px">다음 모델 설계 (학습 전)</h1><p>design/*.graph.yaml이 기준이다. meeting_x·meeting_m은 코드로 구현했고(configs/meeting), MC-SA는 설계만 있다. 제출 페이지에는 아직 넣지 않았다.</p>'
            + figures(nextfigs, len(figs) + len(more) + len(c4figs) + 1))
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>회의 모델 구조</title><style>{css}</style></head><body><main><h1>회의 모델 meeting_b의 구조</h1><p>meeting/model.py(MODEL_VERSION 2)를 '
            f'실제로 흘려 본 크기다. 그림은 한 녹음의 순전파를 따른다.</p>{body}<h2>PyTorch 코드 흐름</h2><pre>{code}</pre><h2>파라미터 (meeting_b)</h2>'
            f'<table><tr><th>모듈</th><th>층</th><th class=n>개수</th></tr>{tab}</table></main></body></html>')


def blocks(items, start, prefix):
    """The figures as the submission page writes them."""
    return ''.join(f'<div class="subtopic-block"><h3 id="{prefix}{i}" class="subtopic-h3" data-subtopic="{number} {title}"><span class="sub-num">{number}</span>{title}</h3>'
                   f'<figure class="fig-box arch"><div class="arch-scroll">{g.svg()}</div><figcaption>{E(c)}</figcaption></figure></div>\n'
                   for i, (t, c, g) in enumerate(items, start))


def between(text, name, new):
    a, b = f'<!-- ARCH:{name} -->', f'<!-- /ARCH:{name} -->'
    return text[: text.index(a) + len(a)] + '\n' + new + text[text.index(b) :]


if __name__ == '__main__':
    (HERE / 'model-architecture.html').write_text(page(), encoding='utf-8')
    index = HERE / 'index.html'
    text = index.read_text(encoding='utf-8')
    if '<!-- ARCH:meeting -->' in text:
        rows = ''.join(f'<tr><th scope="row"><code>{E(a)}</code></th><td>{E(b)}</td><td class="num">{c:,}</td></tr>' for a, b, c in params)
        seq = index_seq()
        text = between(text, 'meeting', index_blocks(seq, 1, len(figs)))
        text = between(text, 'a100', index_blocks(seq, len(figs) + 1, len(seq)))
        text = between(text, 'picker', picker(seq))
        text = between(text, 'code', f'<pre class="arch-code">{code}</pre>\n')
        text = between(text, 'params', rows + f'<tr><th scope="row">합계</th><td></td><td class="num">{tot:,}</td></tr>\n')
        index.write_text(text, encoding='utf-8')

