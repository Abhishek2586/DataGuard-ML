"""Designed A4 review handbook. Run with bundled Python/reportlab; no ML writes."""
import json
import math
import shutil
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'review_assets/final_midsem_pdf'
SRC = OUT / 'source'
CLAIMS = json.loads((SRC / 'verified_claims.json').read_text())
F = CLAIMS
N = F['counts']
CFG = F['config']
T = F['trace']
MET = {r['condition']: r for r in F['metrics']}
CLASSES = ['Airplane','Automobile','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']
NAMES = ['Pranav Bhandare','Sanskar Bhandari','Abhishek Bhangdiya','Krushnmegh Chakke']
W,H = A4
M = 40
CW = W - 2*M
NAVY = '#112B45'
TEAL = '#087F8C'
CYAN = '#0F9FC0'
VIOLET = '#6875AD'
AMBER = '#A87013'
INK = '#203B50'
GRAY = '#546979'
LIGHT = '#F3F7FA'
WHITE = '#FFFFFF'
PALE = '#E8F4F5'
WARN = '#FFF3DE'
LINE = '#DCE5EC'
COLORS = [VIOLET, '#D69E36', TEAL]
LABELS = ['Original Data','Test-Issue Dataset','DataGuard Version']

pdfmetrics.registerFont(TTFont('UI','C:/Windows/Fonts/segoeui.ttf'))
pdfmetrics.registerFont(TTFont('UIB','C:/Windows/Fonts/segoeuib.ttf'))
pdfmetrics.registerFont(TTFont('UII','C:/Windows/Fonts/segoeuii.ttf'))
pdfmetrics.registerFontFamily('UI',normal='UI',bold='UIB',italic='UII',boldItalic='UIB')
PDF = OUT / 'DataGuard_ML_Faculty_Review_Guide.pdf'
c = canvas.Canvas(str(PDF),pagesize=A4,pageCompression=1)
c.setTitle('DataGuard ML | Faculty Review Guide')
c.setAuthor('DataGuard ML | Group A2')
c.setSubject('Verified implementation, measured results, module ownership and viva preparation')
PAGE = 0
LAYOUT = []
PAGES = []

def rgb(value): return colors.HexColor(value)

def rect(x,y,w,h,fill=WHITE,stroke=None,radius=10):
    c.setFillColor(rgb(fill))
    c.setStrokeColor(rgb(stroke or fill))
    c.roundRect(x,H-y-h,w,h,radius,fill=1,stroke=bool(stroke))

def para(text,x,y,w,size=10.5,leading=None,color=INK,font='UI',maxh=None):
    style = ParagraphStyle('text',fontName=font,fontSize=size,leading=leading or size*1.38,
                           textColor=rgb(color),spaceAfter=0,allowWidows=0,allowOrphans=0)
    p = Paragraph(text,style)
    _,ph = p.wrap(w,1000)
    if maxh is not None and ph > maxh + 0.1:
        raise ValueError(f'Page {PAGE}: paragraph needs {ph:.1f}, allowed {maxh}: {text[:80]}')
    if x < M-1 or x+w > W-M+1 or y+ph > 782:
        raise ValueError(f'Page {PAGE}: text outside content bounds: {text[:80]} ({x},{y},{w},{ph})')
    p.drawOn(c,x,H-y-ph)
    LAYOUT.append({'page':PAGE,'kind':'text','x':x,'top':y,'width':w,'height':ph,'text':text})
    return y+ph

def txt(text,x,y,size=11,font='UI',color=INK):
    c.setFont(font,size); c.setFillColor(rgb(color)); c.drawString(x,H-y-size,text)

def line(x1,y1,x2,y2,color=LINE,width=1):
    c.setStrokeColor(rgb(color));c.setLineWidth(width);c.line(x1,H-y1,x2,H-y2)

def arrow(x1,y1,x2,y2,color=TEAL):
    line(x1,y1,x2,y2,color,1.6)
    angle=math.atan2(y2-y1,x2-x1)
    for delta in [-.55,.55]:
        line(x2,y2,x2-6*math.cos(angle+delta),y2-6*math.sin(angle+delta),color,1.6)

def pill(label,x,y,w=85,color=TEAL):
    rect(x,y,w,20,PALE if color==TEAL else WARN if color==AMBER else '#ECEFF8',radius=5)
    txt(label,x+9,y+4,8.2,'UIB',color)

def start(chapter,title,subtitle,tag='IMPLEMENTED'):
    global PAGE
    if PAGE: c.showPage()
    PAGE+=1
    c.setFillColor(rgb(LIGHT));c.rect(0,0,W,H,fill=1,stroke=0)
    rect(0,0,W,7,TEAL,radius=0)
    txt(f'DATAGUARD ML / {chapter.upper()}',M,23,8.5,'UIB',TEAL)
    pill(tag,W-M-95,22,95,AMBER if tag=='PLANNED' else TEAL)
    end=para(title,M,61,CW,26,29,NAVY,'UIB',maxh=60)
    para(subtitle,M,end+9,CW,10.3,14,GRAY,maxh=32)
    line(M,790,W-M,790)
    txt('DataGuard ML | Faculty Review Guide',M,803,8.4,color=GRAY)
    c.setFont('UIB',8.4);c.setFillColor(rgb(TEAL));c.drawRightString(W-M,H-811,f'Page {PAGE:02d}')
    c.bookmarkPage(f'page_{PAGE}')
    c.addOutlineEntry(f'{PAGE:02d} {title}',f'page_{PAGE}',0,False)
    PAGES.append({'page':PAGE,'title':title,'chapter':chapter})

def source(text):
    para('EVIDENCE  '+text,M,756,CW,8.1,10.4,GRAY,maxh=27)

def card(x,y,w,h,title,body='',color=TEAL,fill=WHITE,body_size=10.5):
    rect(x,y,w,h,fill,LINE)
    rect(x,y,4,h,color,radius=0)
    bottom=para(title,x+14,y+12,w-28,12.3,16,NAVY,'UIB',maxh=h-24)
    if body: para(body,x+14,bottom+7,w-28,body_size,body_size*1.36,INK,maxh=y+h-12-bottom-7)

def callout(y,label,body,fill=PALE,color=TEAL,h=77):
    rect(M,y,CW,h,fill)
    txt(label,M+14,y+11,8.5,'UIB',color)
    para(body,M+14,y+30,CW-28,11,15,INK,maxh=h-40)

def image(path,x,y,w,h,frame=False):
    path=ROOT/path if isinstance(path,str) and not Path(path).is_absolute() else Path(path)
    im=Image.open(path)
    iw,ih=im.size
    scale=min(w/iw,h/ih)
    dw,dh=iw*scale,ih*scale
    if frame: rect(x-4,y-4,w+8,h+8,WHITE,LINE)
    c.drawImage(ImageReader(im),x+(w-dw)/2,H-y-dh,dw,dh,mask='auto')
    LAYOUT.append({'page':PAGE,'kind':'image','path':str(path),'x':x,'top':y,'width':dw,'height':dh})
    return dh

def screenshot(name,x,y,w,h): return image(OUT/'screenshots'/name,x,y,w,h,True)

def table(rows,x,y,widths,size=10,rowheight=None):
    style=ParagraphStyle('cell',fontName='UI',fontSize=size,leading=size*1.25,textColor=rgb(INK))
    header_style=ParagraphStyle('header',parent=style,fontName='UIB',textColor=colors.white)
    data=[[Paragraph(str(v),header_style if i==0 else style) for v in row] for i,row in enumerate(rows)]
    t=Table(data,colWidths=widths,rowHeights=rowheight)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),rgb(NAVY)),('TEXTCOLOR',(0,0),(-1,0),colors.white),
                          ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),
                          ('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9),
                          ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,rgb('#EDF3F7')]),
                          ('LINEBELOW',(0,0),(-1,0),.5,rgb(TEAL))]))
    _,th=t.wrap(sum(widths),1000)
    if y+th>747: raise ValueError(f'Table overflow page {PAGE}')
    t.drawOn(c,x,H-y-th)
    LAYOUT.append({'page':PAGE,'kind':'table','x':x,'top':y,'width':sum(widths),'height':th})
    return y+th

def metric(x,y,w,value,label,color=TEAL):
    rect(x,y,w,85,WHITE,LINE)
    para(value,x+12,y+10,w-24,26,31,color,'UIB',maxh=31)
    para(label,x+12,y+48,w-24,9.5,12.5,GRAY,maxh=29)

def bullets(items,x,y,w,size=10.5,gap=7):
    for item in items:
        txt('•',x,y,size,'UIB',TEAL)
        y=para(item,x+13,y,w-13,size,size*1.38)+gap
    return y

def chart_curve(kind,x,y,w,h):
    rect(x,y,w,h,WHITE,LINE)
    title='Validation accuracy' if kind=='validation_accuracy' else 'Training loss'
    txt(title,x+14,y+11,11.2,'UIB',NAVY)
    px,py,pw,ph=x+36,y+45,w-53,h-105
    maximum=1 if kind=='validation_accuracy' else 2.5
    for i in range(6):
        v=maximum*i/5
        yy=py+ph-ph*i/5
        line(px,yy,px+pw,yy,LINE,.5)
        txt(f'{v*100:.0f}%' if maximum==1 else f'{v:.1f}',x+5,yy-6,8,color=GRAY)
    for i in range(5): txt(str(i+1),px+i*pw/4-2,py+ph+5,8,color=GRAY)
    txt('Epoch',px+pw/2-10,py+ph+20,8,color=GRAY)
    for index,condition in enumerate(['original','corrupted','cleaned']):
        points=[]
        for record in F['training_logs'][f'{condition}_seed42']:
            points.append((px+(record['epoch']-1)*pw/4,py+ph-record[kind]/maximum*ph))
        for a,b in zip(points,points[1:]): line(*a,*b,COLORS[index],1.6)
        for xx,yy in points:
            c.setFillColor(rgb(COLORS[index]));c.circle(xx,H-yy,2,fill=1,stroke=0)
        yy=y+h-36+index*11
        line(x+13,yy+5,x+27,yy+5,COLORS[index],1.7)
        txt(LABELS[index],x+34,yy,7.8,color=GRAY)

def accuracy_chart(x,y,w,h):
    rect(x,y,w,h,WHITE,LINE)
    txt('Correct on the same official test set',x+13,y+10,11.5,'UIB',NAVY)
    plotx=x+139;plotw=w-213
    for i,(cond,label,color) in enumerate(zip(['original','corrupted','cleaned'],LABELS,COLORS)):
        yy=y+42+i*34
        txt(label,x+13,yy+3,9.4,color=INK)
        rect(plotx,yy,plotw,20,'#EDF2F5',radius=3)
        rect(plotx,yy,plotw*MET[cond]['accuracy'],20,color,radius=3)
        txt(f"{MET[cond]['accuracy']:.2%}",plotx+plotw+9,yy+2,10,'UIB',color)
    txt('Bar scale: 0-100% accuracy',plotx,y+h-18,8.2,color=GRAY)

def confusion(x,y,w,h):
    rect(x,y,w,h,WHITE,LINE)
    txt('DataGuard Version / confusion matrix',x+12,y+10,10.5,'UIB',NAVY)
    data=MET['cleaned']['confusion_matrix']; maximum=max(max(row) for row in data)
    side=min(w-58,h-68);cell=side/10;xx=x+34;yy=y+32
    for r,row in enumerate(data):
        for col,val in enumerate(row):
            frac=val/maximum
            fill=colors.Color(.93-frac*.70,.97-frac*.47,.98-frac*.40)
            c.setFillColor(fill);c.rect(xx+col*cell,H-yy-(r+1)*cell,cell,cell,fill=1,stroke=0)
            c.setFont('UI',6.8);c.setFillColor(colors.white if frac>.65 else rgb(INK))
            c.drawCentredString(xx+(col+.5)*cell,H-yy-(r+.65)*cell,str(val))
        txt(str(r),xx-12,yy+r*cell+cell*.2,8,color=GRAY)
        txt(str(r),xx+r*cell+cell*.3,yy+side+3,8,color=GRAY)
    txt('Rows: actual / columns: predicted',x+12,y+h-19,8.2,color=GRAY)

def sources_short(text): source(text)

def build():
    # 01 cover
    start('At a glance','DataGuard ML','Evidence-Guided Image Dataset Auditing and Reversible Repair','IMPLEMENTED')
    para('B.Tech CSE (AI &amp; ML) • VIT Pune • Group A2',M,145,CW,12,16,TEAL,'UIB')
    para('Audit the data. Explain the evidence.<br/>Preserve the choice.',M,189,CW,30,36,NAVY,'UIB')
    para('A faculty review handbook, module ownership guide and viva companion grounded in the current working repository.',M,278,CW,12,17,GRAY)
    labels=['Image dataset','Suspicious patterns','Evidence + review','Selected version','Model comparison']
    for i,label in enumerate(labels):
        xx=M+i*(CW/5)
        rect(xx,346,CW/5-9,76,WHITE,LINE)
        txt(f'0{i+1}',xx+10,356,10,'UIB',TEAL)
        para(label,xx+10,380,CW/5-29,10.5,14,NAVY,'UIB')
        if i<4: arrow(xx+CW/5-7,384,xx+CW/5-1,384)
    for i,(title,body) in enumerate([
        ('Label quality','Held-out probabilities and Cleanlab evidence.'),('Copies & similarity','Pixel-hash identity and visual neighbors.'),
        ('Evidence-guided review','Transparent priorities and cautious selection.'),('Measured comparison','Three real CNN conditions; one preliminary run.')]):
        card(M+(i%2)*(CW/2+7),453+(i//2)*89,CW/2-7,79,title,body,body_size=10)
    para('THE FOUR MODULE OWNERS',M,653,CW,8.5,11,TEAL,'UIB')
    for i,name in enumerate(NAMES):
        txt(name,M+(i%2)*(CW/2+7),676+(i//2)*22,12,'UIB',NAVY)
    source('Current repository verified 28 Sep 2026. Read map: 02-06 data; 07-12 evidence/review; 13-18 evaluation/boundaries; 19-20 viva.')

    # 02 problem
    start('Problem','Models learn from the data we give them','Dataset quality shapes what a classifier learns and which examples receive attention.')
    para('Image-classification datasets can contain wrong labels, repeated images, unusual samples and degraded pixels. Blind training can weaken reliability. Blind deletion can remove useful rare examples.',M,155,CW,12,17)
    ex=F['examples']
    for i,(title,body) in enumerate([
        ('Wrong label','An image paired with the wrong class can teach an incorrect association.'),
        ('Repeated content','Extra occurrences give the same image more training influence.'),
        ('Blur or unusualness','A weak visual signal or a rare valid example needs inspection, not an automatic verdict.')]):
        y=238+i*116
        rect(M,y,CW,103,WHITE,LINE)
        example=ex[0] if i==0 else ex[2] if i==1 else ex[1]
        image(example['observed_image'],M+13,y+14,72,72)
        para(title,M+101,y+13,CW-117,13,17,NAVY,'UIB')
        if i==0:
            body=f"Evaluator reference: {CLASSES[example['reference_label']]} / current label: {CLASSES[example['observed_label']]}. " + body
        para(body,M+101,y+38,CW-117,11,15)
    callout(604,'WHY THIS MATTERS','Suspicious does not automatically mean wrong. Keep the evidence visible before changing the dataset.',h=77)
    para('These are actual benchmark examples. Injected issue tags are revealed only for evaluation and are not detector inputs.',M,695,CW,10,14,GRAY)
    source('Actual images + evaluator annotations; data/corrupt.py. A flag can also identify a correct label: the real case on page 12 demonstrates it.')

    # 03 solution
    start('Solution','What DataGuard ML does','A traceable workflow from observable data to a measured downstream comparison.')
    steps=[('Dataset','Pixels, current labels and stable IDs'),('Analyze','Features + independent evidence'),('Prioritize & review','Keep / review / remove copy / exclude'),('Create a version','Preserved sources + selected membership'),('Compare learning','Shared CNN recipe + saved predictions')]
    for i,(title,body) in enumerate(steps):
        y=156+i*75
        card(M,y,225,64,title,body,body_size=9.7)
        if i<4: arrow(M+112,y+65,M+112,y+74)
    screenshot('01_overview.png',M+245,157,CW-245,169)
    para('CURRENT PRODUCT',M+245,341,CW-245,8.5,12,TEAL,'UIB')
    para('The UI reads saved analysis. It does not start model fitting when a reviewer changes a filter.',M+245,360,CW-245,11,15)
    card(M+245,432,CW-245,99,'Benchmark mode','Controlled issues with hidden evaluator answers. Implemented now.',body_size=10.3)
    card(M,565,CW,87,'Real dataset audit mode','The same evidence/review idea can apply without known answers. Custom dataset import through this UI is PLANNED; it is not a working uploader.',AMBER,body_size=11)
    callout(674,'WHAT TO SAY','"We explain the evidence, create a cautious selection, and measure what changed."',h=66)
    source('pipeline.py; app/components/dashboard.py; frozen demo_run. Benchmark fitting runs outside the UI; review export persists a new live selection.')

    # 04 implemented map
    start('Milestone','The current working system','The Mid-Sem milestone is a working vertical slice, not just a frontend prototype.')
    groups=[('DATA FOUNDATION','CIFAR-10 loading; deterministic subset; disjoint validation/test; controlled flips, blur and copies; stable IDs; truth separation.'),
            ('EVIDENCE ENGINE','Frozen ResNet-18; exact hashes; cosine neighbors; PCA + Isolation Forest; clusters; grouped OOF; Cleanlab; quality; ID joins.'),
            ('DECISION ENGINE','L/A/D/Q priority; heuristic audit index; routing; required review reason; class safeguard; immutable selection export.'),
            ('EVALUATION & APP','Three CNN conditions; saved weights, predictions, metrics and curves; six product pages; automated integrity tests; frozen snapshot.')]
    for i,(title,body) in enumerate(groups):
        card(M+(i%2)*(CW/2+7),155+(i//2)*141,CW/2-7,129,title,body,[TEAL,VIOLET,CYAN,TEAL][i],body_size=10.4)
    screenshot('02_dataset.png',M,450,233,151)
    para('A FOUNDATION MILESTONE',M+252,450,CW-252,9,12,TEAL,'UIB')
    para('The often-used 32-40% label is a planned academic milestone estimate, not a measured percentage of engineering work.',M+252,474,CW-252,11,15)
    para('Completed integration is demonstrated by real artifacts, not by a frontend alone.',M+252,556,CW-252,11,15)
    card(M,627,CW,105,'PLANNED / End-Sem boundary','CIFAR-10N, custom import, reviewed relabeling, defer/restore, persistent review history, full rollback, matched baselines, multiple seeds, ablations, human pilot and final research/prior-art work.',AMBER,body_size=10.5)
    source('Current src/, app/, tests/ and frozen outputs. The older guide describes four pages and 24 tests; current code has six product pages and 30 passing tests.')

    # 05 protocol
    start('Dataset','Building a controlled benchmark','Known injected changes let us evaluate detectors after their predictions are finished.','MEASURED')
    card(M,155,CW,65,'CIFAR-10 / official population',f"{N['official_train']:,} training images + {N['official_test']:,} official test images; 32 x 32 RGB; ten classes.",body_size=10.7)
    mw=(CW-20)/3
    for i,(value,label) in enumerate([(f"{N['audit_base']:,}",'audit source images / 500 per class'),(f"{N['validation']:,}",'separate clean validation images'),(f"{N['test']:,}",'untouched official test images')]):
        metric(M+i*(mw+10),246,mw,value,label,[TEAL,VIOLET,CYAN][i])
    para('All 5,000 audit source images enter the training/audit pool. Validation is reserved outside that pool, from remaining official training data.',M,349,CW,11,15)
    for i,(example,label,value) in enumerate(zip(ex,['Base label changes','Base blurred images','Appended copies'],[N['base_flips'],N['base_blur'],N['appended_copies']])):
        x=M+i*(mw+10)
        rect(x,411,mw,163,WHITE,LINE)
        image(example['observed_image'],x+39,424,84,84)
        para(f'<b>{value:,}</b> / {label}',x+12,521,mw-24,10.5,14)
    callout(595,'5,000 IMAGES + 250 COPIES = 5,250 OCCURRENCES','A repeated copy is another training row even when its image content is identical. Copies reuse existing image references.',h=81)
    para(f"Copies inherit source issue tags: {N['label_occurrences']} label-affected and {N['blur_occurrences']} blur-affected occurrences. Issue families overlap; do not add their counts as exclusive categories.",M,696,CW,10.7,15)
    source('Frozen manifests/data_protocol.json + membership tables; raw CIFAR batches; evaluator truth. Blur radius 2.0, seed 42; validation selection seed 43.')

    # 06 firewall
    start('Integrity','The detector does not see the answers','Truth isolation is a schema and code boundary, not an operating-system security sandbox.')
    card(M,165,239,234,'ANALYSIS CAN SEE','sample_id<br/>image reference + pixels<br/>current observed label<br/>source_index + split<br/>decoded content hash<br/><br/>These describe the data being audited.',TEAL,body_size=11.5)
    card(M+CW-239,165,239,234,'EVALUATOR ONLY','reference label<br/>injected issue types<br/>source-copy relationship<br/>corruption parameters<br/><br/>These describe the benchmark answers.',VIOLET,body_size=11.5)
    rect(M+244,205,27,153,NAVY,radius=4)
    c.saveState();c.translate(M+258,H-277);c.rotate(90);c.setFont('UIB',9);c.setFillColor(colors.white);c.drawCentredString(0,0,'TRUTH BOUNDARY');c.restoreState()
    arrow(M+118,422,M+118,453)
    card(M,460,239,94,'Detection finishes first','Evidence and priorities are produced without benchmark answer columns.',body_size=10.5)
    arrow(M+CW-119,422,M+CW-119,453,VIOLET)
    card(M+CW-239,460,239,94,'Evaluation joins by ID','Answers are joined after detection to calculate issue-recovery metrics.',VIOLET,body_size=10.5)
    para('data/evaluator_only/midsem_v1_truth.parquet',M,576,CW,10.2,14,TEAL,'UIB')
    bullets(['Visible-schema validators reject reference and injection columns.',
             'Tests check forbidden fields and detector source access.',
             'Unique IDs and membership checks protect one-to-one joins.',
             'The UI does not show hidden answers as analysis evidence.'],M,605,CW,10.5,5)
    callout(683,'FACULTY MAY ASK','"How do you prevent leakage?" Separate contracts, APIs and tests; a folder name alone is not enough.',h=70)
    source('contracts/schemas.py + validators.py; test_integrity.py; evaluation/metrics.py. Benchmark generation knows answers; detector fitting does not consume them.')

    # 07 frozen features
    start('Features','Turning images into useful evidence','An embedding is a vector describing image content, rather than an assigned class.')
    widths=[110,214,151];xs=[M,M+129,M+364]
    for x,w,title,body in zip(xs,widths,['Image','Frozen ResNet-18','Image features'],['32 x 32 source RGB','ImageNet weights; classifier head removed',f"{F['embeddings']['shape'][1]} values per occurrence"]):
        card(x,160,w,104,title,body,body_size=10.5)
    arrow(M+113,208,M+126,208);arrow(M+346,208,M+361,208)
    para('WHAT THE EXTRACTOR ACTUALLY DOES',M,288,CW,9,12,TEAL,'UIB')
    bullets(['Official ResNet18_Weights.DEFAULT, recorded as IMAGENET1K_V1.',
             'Resize 256, crop 224, then ImageNet normalization.',
             'eval(), disabled parameter gradients and inference_mode().',
             'Labels are not used to create the embeddings.',
             f"Encode unique content once; map back to a {F['embeddings']['shape'][0]:,} x 512 float32 matrix."],M,312,CW,11,5)
    for i,(title,body) in enumerate([('Visual similarity','Which feature vectors point in similar directions?'),('Unusualness','Which vectors are less typical of this pool?'),('Image groups','Which vectors share a cluster neighborhood?')]):
        x=M+i*(mw+10)
        card(x,472,mw,115,title,body,[TEAL,VIOLET,CYAN][i],body_size=10.5)
    para('Decoded pixels take a separate path to exact-content hashes. Similar feature vectors do not establish identity. Actual sample shown: see page 12.',M,610,CW-72,11,15)
    image(T['image_ref'],M+CW-56,610,48,48)
    callout(670,'FACULTY MAY ASK','"Did you train ResNet on noisy labels?" No. It is frozen; the trained downstream SmallCNN is a separate model.',h=70)
    source('features/embeddings.py; frozen embeddings/extractor.json + embeddings.npy + embedding_index.parquet. ImageNet/CIFAR domain mismatch remains a limitation.')

    # 08 OOF
    start('Label evidence','Check labels without training on the same sample','OOF means each sample is checked by a classifier that did not train on it.','MEASURED')
    for i,(held,train) in enumerate([('A','B + C'),('B','A + C'),('C','A + B')]):
        x=M+i*(mw+10)
        card(x,164,mw,132,f'Hold out fold {held}',f'Train on {train}<br/><br/>Predict only {held}<br/>3,500 train / 1,750 held out',VIOLET,body_size=10.6)
    callout(313,'EXACT-COPY FAMILIES STAY TOGETHER','No hash-identical occurrence can train the classifier checking its held-out copy.',h=68)
    table([['Step','Actual implementation'],['Split','StratifiedGroupKFold, 3 folds, seed 42'],['Fit within each fold','StandardScaler + LogisticRegression (C=0.1, max_iter=1500)'],['Validate probabilities','Finite N x 10; nonnegative; each row sums to 1'],['Cleanlab input','OOF probabilities + current observed label'],['Cleanlab output','Self-confidence score + possible label-issue flag']],M,401,[143,CW-143],10)
    md=F['detector_metrics']['label_flip']
    for i,(value,label) in enumerate([(f"{md['precision']:.2%}",'Label precision'),(f"{md['recall']:.2%}",'Label recall'),(f"{md['average_precision']:.2%}",'Average precision')]):
        metric(M+i*(mw+10),612,mw,value,label,[TEAL,VIOLET,CYAN][i])
    para('High recall with lower precision is why flags guide review rather than automatic deletion. Self-confidence is the probability assigned to the observed label; it does not reveal the true class.',M,709,CW,10.3,14)
    source('detection/oof_predictions.py + label_issues.py; frozen oof_protocol.json and detector_metrics.json. Cleanlab flagged 1,461 occurrences against 525 affected targets.')

    # 09 other signals
    start('Evidence','Five signals, five different meanings','None of these alone proves that a sample is wrong.')
    rows=[('Exact copy','SHA-256 over decoded RGB shape + pixel bytes; group stored hashes.','Identity of prepared pixels; not a near-copy test.'),
          ('Visual similarity','L2-normalized embeddings; top-10 cosine neighbors; exclude self.','Context for review. Chunking saves memory, not all-pairs compute.'),
          ('Unusualness','PCA 512 to 64; 150-tree Isolation Forest; min-max severity.','PCA retains directions of variance; tree splits isolate sparse points faster.'),
          ('Image groups','MiniBatchKMeans; 20 clusters; distance to assigned centroid.','Mini-batches update cluster centers. Cluster IDs are context, not true classes.'),
          ('Image quality','Low Laplacian variance flags blur; extreme brightness and decode checks add warnings.','Blur/exposure cutoffs are engineering heuristics, not calibrated estimates.')]
    for i,(title,body,limit) in enumerate(rows):
        y=155+i*85
        rect(M,y,CW,76,WHITE,LINE)
        para(title,M+12,y+10,111,11,14,NAVY,'UIB')
        para(body,M+135,y+9,CW-150,10.5,14)
        para(limit,M+135,y+43,CW-150,9.6,13,GRAY)
    image(T['image_ref'],M+13,613,79,79)
    image(T['image_ref'],M+107,613,79,79)
    para('250 copies / 500 group members',M+206,610,CW-219,12,16,NAVY,'UIB')
    para('The detector flags both original and copy. Truth marks only the appended occurrence. Occurrence precision = 0.50, recall = 1.00; injected-group recovery = 1.00.',M+206,637,CW-219,10.4,14)
    para('Same pixel content; different occurrence IDs. Similarity and identity have different evaluation targets.',M,717,CW,10.3,14,GRAY)
    source('detection/*.py; evidence/build_evidence.py; frozen detector metrics. Degradation: precision 1.00, fixed-cutoff recall 0.3910, ranking AP 0.9851.')

    # 10 priority
    start('Scoring','From evidence to review priority','A transparent heuristic ranking, not a calibrated probability.','MEASURED')
    components=[('L','Label disagreement',.45),('A','Unusualness',.25),('D','Exact-copy evidence',.15),('Q','Quality warning',.15)]
    for i,(key,title,weight) in enumerate(components):
        y=158+i*72
        rect(M,y,CW,61,WHITE,LINE)
        txt(key,M+14,y+12,23,'UIB',TEAL)
        txt(title,M+62,y+12,11,'UIB',NAVY)
        rect(M+62,y+36,CW-122,7,'#ECF1F5',radius=2)
        rect(M+62,y+36,(CW-122)*weight,7,[TEAL,VIOLET,CYAN,AMBER][i],radius=2)
        txt(f'{weight:.0%}',W-M-46,y+13,12,'UIB',TEAL)
    rect(M,466,CW,79,NAVY)
    para('R = 100 x (0.45L + 0.25A + 0.15D + 0.15Q)',M+16,486,CW-32,16,22,WHITE,'UIB')
    para('L = 1 - label quality; each component is bounded in [0,1].',M+16,516,CW-32,10,14,WHITE)
    metric(M,571,162,f"{F['audit_index']:.2f}",'Heuristic Audit Index / 100')
    para('Dataset Trust Score = 100 - mean(priority)',M+183,576,CW-183,13,18,NAVY,'UIB')
    para('70.12 is a summary of this recipe, not "70% safe". Weights are chosen settings; they were not learned or proven optimal.',M+183,621,CW-183,11,15)
    callout(673,'TECHNICAL DETAIL','Missing components are explicit and available weights are renormalized. If no component is available, priority is NaN.',h=72)
    source('scoring/components.py + priority_score.py + trust_score.py; saved scores/audit_summary.json and scores.parquet. All measured rows have four components.')

    # 11 review selection
    start('Repair','Conservative cleaning, traceable selections','Suspicious samples remain available; verified redundancy can be excluded.','MEASURED')
    routing=[('Unreadable image','Exclude / QUARANTINE'),('Exact group with conflicting labels','Needs Review'),('Redundant same-label exact copy','Remove Redundant Copy'),('Priority >=55 or label/anomaly/quality flag','Needs Review'),('Otherwise','Keep in Dataset')]
    for i,(left,right) in enumerate(routing):
        y=153+i*37
        rect(M,y,CW,31,WHITE,LINE,radius=5)
        para(left,M+10,y+7,309,9.9,13)
        arrow(M+317,y+16,M+336,y+16)
        para(right,M+346,y+7,CW-356,9.3,12,TEAL,'UIB')
    actions=F['action_counts']
    for i,key in enumerate(['KEEP','REVIEW','DEDUPLICATE','QUARANTINE']):
        x=M+i*(CW/4+2)
        card(x,355,CW/4-6,70,key,f"{actions.get(key,0):,} occurrences",body_size=10)
    screenshot('04_review_clean.png',M,448,255,145)
    para('5,000 selected / 250 excluded',M+275,451,CW-275,13,18,NAVY,'UIB')
    para('KEEP and REVIEW stay selected. The label overlay is empty. Source pixels and observed labels are preserved.',M+275,496,CW-275,10.8,15)
    para('Reversible here means recoverable membership and preserved sources. Full restore/rollback history is still planned.',M+275,569,CW-275,10.8,15)
    callout(638,'CLASS BALANCE PROTECTION','Maximum automatic exclusion: 10% per observed class. Automatic excess is deferred to review; an override export over the cap is blocked. This is a configurable engineering safeguard.',h=102)
    source('repair/policy.py + preview.py + export_version.py; frozen versions/v1/. Export checks a matching retained representative. No decode failures occur in this run.')

    # 12 sample case
    start('Sample trace','One sample, four contributions','A real occurrence links all four modules and shows why model suggestions need caution.','MEASURED')
    rect(M,152,CW,108,NAVY)
    image(T['image_ref'],M+14,164,82,82)
    para(T['sample_id'],M+111,163,CW-125,12,17,WHITE,'UIB')
    para(f"Current: {CLASSES[T['observed_label']]} / Suggestion: {CLASSES[T['suggested_label']]}<br/>Counterpart: {T['counterpart']}<br/>Both occurrences share the same prepared pixels.",M+111,192,CW-125,10.5,15,WHITE)
    texts=[('01 / Pranav','Stable identity + current label Automobile. Appended occurrence references source image 23,052.'),
           ('02 / Sanskar',f"Exact group size {T['group_size']}; OOF label quality {T['label_quality']:.4f}. Suggested Truck is independent evidence, not truth."),
           ('03 / Abhishek',f"L={T['components']['L']:.4f}; A={T['components']['A']:.4f}; D={T['components']['D']:.0f}; Q={T['components']['Q']:.4f}. Priority {T['priority']:.2f}; remove redundant copy."),
           ('04 / Krushnmegh','v1 retains the counterpart and excludes this occurrence. CNN comparison evaluates the version as a whole; no individual causal gain is measured.')]
    for i,(title,body) in enumerate(texts):
        y=279+i*91
        card(M,y,CW,78,title,body,[TEAL,VIOLET,CYAN,TEAL][i],body_size=10.8)
        if i<3: arrow(M+CW/2,y+79,M+CW/2,y+90)
    callout(662,'EVALUATOR-ONLY REVEAL','The reference label is Automobile. This sample is blurred and a copy, not a label flip. The Truck suggestion is wrong; the exclusion is justified by redundancy.',WARN,AMBER,h=82)
    source('Join sample_id across samples, evidence, scores, v1 decisions/selected/excluded. Reveal comes separately from data/evaluator_only/midsem_v1_truth.parquet.')

    # 13 CNN + training curves
    start('Evaluation setup','Does the dataset change affect learning?','The same compact CNN recipe is evaluated on original, corrupted and selected training data.')
    layers=[('32 x 32 RGB','input'),('Conv 3 to 32','ReLU + MaxPool'),('Conv 32 to 64','ReLU + MaxPool'),('Conv 64 to 128','ReLU'),('Pool + Dense','2 x 2 pool; 512 to 128'),('10 classes','128 to 10 logits')]
    for i,(title,body) in enumerate(layers):
        x=M+(i%3)*(mw+10);y=153+(i//3)*79
        card(x,y,mw,67,f'{i+1:02d} / '+title,body,body_size=9.6)
        if i%3<2: arrow(x+mw+2,y+33,x+mw+8,y+33)
    para(f"<b>{next(iter(F['checkpoints'].values()))['parameters']:,} trainable parameters</b> / Adam / lr={CFG['training']['learning_rate']} / CrossEntropyLoss / {CFG['training']['epochs']} epochs / batch {CFG['training']['batch_size']} / seed {CFG['training']['seeds'][0]}",M,328,CW,11,16)
    para('From scratch, CPU. CIFAR normalization; no augmentation, early stopping or test-based checkpoint selection. The final epoch is evaluated.',M,384,CW,10.5,14)
    chart_curve('validation_accuracy',M,445,CW/2-7,224)
    chart_curve('training_loss',M+CW/2+7,445,CW/2-7,224)
    para('Five real logged epochs per condition. Validation curves are not test accuracy and do not establish statistical significance.',M,683,CW,10.2,14)
    para('Fixed epochs give 200 optimizer steps for original/selected versus 210 for corrupted (40 versus 42 batches per epoch). Exact update-matched comparisons remain planned.',M,718,CW,10.2,14)
    source('evaluation/cnn.py + train.py; three *_seed42.pt checkpoints; logs/*_seed42_training_log.csv. Curves use exactly the saved CSV points; no retraining.')

    # 14 measured results
    start('Results','The actual measured result','Conservative deduplication did not improve accuracy in this preliminary experiment.','MEASURED')
    rows=[['Condition','Accuracy','Macro P','Macro R','Macro F1']]
    for key,label in zip(['original','corrupted','cleaned'],['Original-reference','Test-Issue Dataset','DataGuard v1']):
        r=MET[key];rows.append([label,f"{r['accuracy']:.2%}",f"{r['macro_precision']:.4f}",f"{r['macro_recall']:.4f}",f"{r['macro_f1']:.4f}"])
    table(rows,M,153,[175,85,85,85,CW-430],10)
    accuracy_chart(M,302,CW,152)
    confusion(M,478,253,225)
    para('WHY DID CLEANING NOT HELP?',M+275,480,CW-275,9,12,AMBER,'UIB')
    para('v1 mainly removes exact-copy occurrences. Changed labels and blur remain. It applies no reviewed relabeling.',M+275,505,CW-275,10.7,15)
    para('One seed, five epochs and unequal update counts limit interpretation. Weighting, order and optimization are possible mechanisms, not proven causes.',M+275,577,CW-275,10.7,15)
    para(f"Selected is {(MET['corrupted']['accuracy']-MET['cleaned']['accuracy'])*100:.2f} percentage points below corrupted.",M+275,660,CW-275,11,15,AMBER,'UIB')
    para('A preliminary negative result: this run does not establish downstream benefit. Accuracy counts correct classes; macro metrics average classwise performance equally.',M,718,CW,10.2,14)
    source('Frozen metrics/comparison.json; all three prediction tables independently recomputed. Confusion IDs: 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck.')

    # 15 technology stack
    start('Viva reference','The libraries and what they actually do','Declared dependencies are not the same as algorithms used in the current system.')
    stack=[('Python + NumPy','Control flow, seeded sampling, arrays and numerics.'),('PyTorch','Frozen inference, tensors, SmallCNN, Adam and cross entropy.'),('Torchvision','CIFAR-10; official ResNet weights and transforms.'),
           ('scikit-learn','PCA, forest, clustering, folds, scaler, logistic regression, metrics.'),('Cleanlab','OOF self-confidence and possible label issues.'),('pandas + PyArrow','ID-keyed tables, joins and Parquet IO; Arrow via pandas.'),
           ('Pillow + OpenCV','Images, Gaussian blur, grayscale and Laplacian checks.'),('Joblib + PyYAML','Fitted-model serialization and configuration loading.'),('Streamlit + Plotly','Artifact-driven product UI and interactive plots.'),
           ('matplotlib + tqdm','Static figures and feature-extraction progress.'),('pytest + AppTest','Integrity, integration and UI assertions.'),('Standard library','hashlib, JSON, paths, logging, seeds and timestamps.')]
    for i,(title,body) in enumerate(stack):
        x=M+(i%3)*(mw+10);y=153+(i//3)*119
        card(x,y,mw,107,title,body,[TEAL,VIOLET,CYAN][i%3],body_size=10.1)
    para('Data → arrays/tables → evidence models → decisions → CNN → UI',M,651,CW,12,17,TEAL,'UIB')
    callout(674,'DEPENDENCY BOUNDARY','Pydantic is declared but unused by the application. No paid LLM API, database or vector database is required for the core workflow.',h=72)
    source('AST inspection of project imports; requirements.txt + requirements-lock.txt. Reportlab is used only for this handbook, outside the ML pipeline.')

    # 16 responsibility map
    start('Team','Four connected module responsibilities','Review ownership is mapped to real modules; it is not proof of individual historical authorship.')
    members=[(NAMES[0],'DATA FOUNDATION','CIFAR-10 + config → observable samples + hidden truth','Data loading, subset, IDs, validation/test integrity, corruption and truth isolation.','data/corrupt.py; build_subset.py; splits.py; contracts/'),
             (NAMES[1],'EVIDENCE ENGINE','Observable samples → ID-keyed evidence','Features, exact groups, cosine neighbors, PCA/forest, clustering, OOF/Cleanlab and quality consolidation.','features/embeddings.py; detection/; evidence/build_evidence.py'),
             (NAMES[2],'DECISION ENGINE','Evidence → scores + selected version','Priority/index, routing, reasons, class retention, safe exclusions and immutable version artifacts.','scoring/; repair/policy.py; preview.py; export_version.py'),
             (NAMES[3],'EVALUATION & APPLICATION','Version + splits → predictions + metrics + UI','SmallCNN, recipes, metric recomputation, confusion matrices, pipeline integration and six Streamlit pages.','evaluation/; pipeline.py; app/components/dashboard.py')]
    for i,(name,role,io,body,files) in enumerate(members):
        x=M+(i%2)*(CW/2+7);y=153+(i//2)*258;ww=CW/2-7
        rect(x,y,ww,243,WHITE,LINE)
        txt(role,x+13,y+11,8.4,'UIB',[TEAL,VIOLET,CYAN,TEAL][i])
        para(name,x+13,y+34,ww-26,14.2,18,NAVY,'UIB')
        para(io.replace('→','to'),x+13,y+69,ww-26,10.3,14,TEAL,'UIB')
        para(body,x+13,y+124,ww-26,10.5,14.5)
        para('PROOF / '+files,x+13,y+190,ww-26,9.1,12,GRAY)
    para('Handoff by sample_id: identity → evidence → decision → evaluation. Every member should explain the input received, the output produced and one limitation.',M,687,CW,11,15)
    source('README team mapping + repository team/viva guide, adjusted to current modules. Module paths under src/dataguard unless app/ is specified. Git does not establish each student\'s authorship.')

    # 17 timeline + test provenance
    start('Timeline','Academic progress is not pipeline runtime','Separate the project-development story from recorded execution evidence.')
    phases=[('Understand','Problem + dataset-quality research'),('Design','Architecture + benchmark protocol'),('Build','Data, evidence and cautious decisions'),('Integrate','Current working review milestone'),('Extend','Stronger repair + fairer evaluation')]
    for i,(title,body) in enumerate(phases):
        y=153+i*54
        c.setFillColor(rgb(TEAL if i<4 else AMBER));c.circle(M+8,H-y-16,5,fill=1,stroke=0)
        if i<4: line(M+8,y+22,M+8,y+54,LINE,2)
        para(title,M+27,y,110,11.5,15,NAVY,'UIB')
        para(body,M+145,y,CW-145,10.5,14)
    para('Academic Project Phase / schematic sequence, not verified coding duration.',M,431,CW,10,14,GRAY)
    card(M,468,251,115,'ACTUAL EXECUTION EVIDENCE','The frozen run records created/completed timestamps and per-model runtime fields. A reliable full-pipeline elapsed duration is absent. No 18-19 minute claim is made.',AMBER,body_size=10.2)
    screenshot('06_versions_details.png',M+271,468,CW-271,125)
    callout(603,'REPRODUCIBILITY & TESTING','30 tests passed for the current build. Tests protect implementation integrity and reproducibility; they do not prove scientific superiority.',h=70)
    para('Checks cover neutral IDs, deterministic corruption, disjoint validation, forbidden truth fields, ID joins, exact-group OOF, valid probabilities, score recomputation, safe version exports, saved checksums, prediction metrics, UI consistency and required review reasons.',M,692,CW,10.4,14.3)
    source('Run manifest; BUILD_STATUS stage timestamps; latest pytest: 30 passed in 32.64s. Python 3.12.14, PyTorch 2.14.0+cpu; recorded commit/tag, not duration of human development.')

    # 18 boundaries future
    start('Next phase','What remains and how to test it','The next phase must strengthen repair and evidence of benefit, not simply enlarge the interface.','PLANNED')
    limits=[('Data coverage','One synthetic CIFAR-10 subset; ImageNet mismatch. An unreadable image can fail embedding before the quality policy.'),('Repair depth','Deduplication now; no committed relabel, defer/restore or full rollback.'),('Evidence of benefit','One seed and five epochs; no matched random-removal/Cleanlab-only baselines or ablations.'),('Product boundary','No custom upload, persistent multi-user review log or CIFAR-10N integration.')]
    plans=[('DATA / Pranav + Sanskar','CIFAR-10N and validated custom import; robust decode handling.'),('REVIEW / Abhishek + Krushnmegh','Reviewed relabels, persistent events, defer/restore and complete version graph.'),('EVALUATION / all','Matched budgets, paired seeds, random-removal and Cleanlab-only baselines, ablations, review-budget curves.'),('RESEARCH / all','Human pilot, failure analysis, final report/paper and prior-art/patentability study.')]
    para('CURRENT LIMITATION',M,154,245,9,12,AMBER,'UIB')
    para('PLANNED RESPONSE',M+271,154,CW-271,9,12,TEAL,'UIB')
    for i,((title,body),(nexttitle,nextbody)) in enumerate(zip(limits,plans)):
        y=180+i*130
        card(M,y,245,115,title,body,AMBER,body_size=10.7)
        card(M+271,y,CW-271,115,nexttitle,nextbody,TEAL,body_size=10.3)
        arrow(M+250,y+56,M+266,y+56)
    callout(696,'SAFE CLOSING','Stronger repair and fairer evaluation are the next step.',h=55)
    source('docs/LIMITATIONS.md; current code; team/viva guide. Patentability is a future study, not a patent or novelty claim. Existing tools already solve parts of auditing.')

    # 19 +20 viva, two members each
    viva=[
      {'name':NAMES[0],'role':'Data foundation','io':'Official CIFAR-10 + seed/config → samples, splits and separate truth',
       'files':'src/dataguard/data/; contracts/; manifests/*.parquet','libs':'NumPy, pandas, Torchvision, Pillow; seeded stratified sampling',
       'line':'I preserve stable identities and isolate the benchmark answers.',
       'qa':[('Why introduce corruption?','Known injected issues let us measure detection after analysis; synthetic errors do not cover every real error.'),
             ('Why 5,250 rows but 5,000 files?','250 distinct copy occurrences share existing image references; training counts rows, not unique files.'),
             ('Why 525 flips rather than 500?','500 base flips plus 25 copied flips. Blur similarly grows from 250 base images to 266 occurrences.'),
             ('Where is validation?','1,000 clean images from remaining official training data, disjoint from the 5,000-image audit pool.'),
             ('How are answers protected?','Separate truth schema/file; forbidden columns, ID contracts and detector source tests. The boundary is not an OS sandbox.')]},
      {'name':NAMES[1],'role':'Evidence engine','io':'Observable samples → features and one joined evidence row per sample',
       'files':'features/embeddings.py; detection/; evidence/build_evidence.py','libs':'PyTorch, sklearn, Cleanlab, OpenCV; ResNet, OOF logistic regression',
       'line':'I create evidence; I do not declare every suspicious example wrong.',
       'qa':[('Did you train ResNet?','No: official ImageNet weights are frozen; the head is removed to get 512 image features.'),
             ('Why group-aware OOF?','Each sample and its exact copies are absent from the classifier training on its held-out fold.'),
             ('What does Cleanlab do?','It uses OOF class probabilities and observed labels for self-confidence and possible label-issue flags.'),
             ('Why hashes plus cosine?','Equal decoded pixel hashes establish exact content; cosine only measures alignment of feature vectors.'),
             ('Are anomalies bad data?','No. PCA/Isolation Forest score unusualness relative to this pool. Rare valid examples may be valuable.')]},
      {'name':NAMES[2],'role':'Decision engine','io':'Evidence → priorities, decisions and selected/excluded version tables',
       'files':'scoring/; repair/policy.py; preview.py; export_version.py','libs':'NumPy, pandas; weighted heuristic, routing and class-retention guard',
       'line':'I turn evidence into cautious, traceable selection decisions.',
       'qa':[('Is 70.12 a safety percentage?','No: it is 100 minus mean heuristic priority. It is not calibrated probability.'),
             ('Why these weights?','They are configurable engineering choices. Sensitivity analysis and ablations are still required.'),
             ('Why retain REVIEW?','Label flags have false positives. Retention preserves useful examples until a reviewer can judge them.'),
             ('What permits deduplication?','An identical same-label retained representative, no conflict, and a safe class-retention preview.'),
             ('Is full rollback complete?','No. Source data and membership decisions are preserved; history/restore workflows and label repair are planned.')]},
      {'name':NAMES[3],'role':'Evaluation & application','io':'Versions + shared evaluation splits → checkpoints, predictions, metrics and UI',
       'files':'evaluation/; pipeline.py; app/components/dashboard.py','libs':'PyTorch, sklearn metrics, Streamlit, Plotly, AppTest; SmallCNN + Adam',
       'line':'I compare saved downstream outcomes and make their evidence inspectable.',
       'qa':[('Did cleaning improve accuracy?','No. It fell from 39.79% to 38.30% in this preliminary run; no gain is claimed.'),
             ('Why might it be lower?','Flips and blur remain. Weighting/order and unequal update counts are plausible effects, not proven causes.'),
             ('Are budgets fully matched?','Architecture, seed, epochs and splits match. Fixed epochs give 200 versus 210 updates because sizes differ.'),
             ('How do you verify metrics?','Recompute them from 10,000 saved test predictions per condition, including macro scores and confusion matrices.'),
             ('Does the app train or use an LLM?','It reads saved results; no paid LLM API is used. Review export persists a new version, which needs separate evaluation.')]}
    ]
    for part in range(2):
        start('Viva companion',f'Faculty viva / {"data & evidence" if part==0 else "decisions & evaluation"}','Module responsibility, concrete proof and five concise answers for each member.')
        for index,member in enumerate(viva[part*2:part*2+2]):
            y=153+index*291
            rect(M,y,CW,279,WHITE,LINE)
            txt(member['name'],M+13,y+11,15,'UIB',NAVY)
            txt(member['role'].upper(),M+13,y+35,8.5,'UIB',TEAL)
            para(escape(member['io'].replace('→','to')),M+13,y+52,CW-26,9.5,12.5,TEAL,'UIB')
            para('<b>Proof:</b> '+escape(member['files'])+'<br/><b>Tools:</b> '+escape(member['libs']),M+13,y+86,CW-26,9,12,GRAY)
            yy=y+130
            for number,(question,answer) in enumerate(member['qa'],1):
                txt(f'{number}',M+13,yy,9.2,'UIB',TEAL)
                end=para(f'<b>{escape(question)}</b> {escape(answer)}',M+29,yy,CW-42,9.3,12.1,maxh=28)
                yy=end+4
            if yy>y+273: raise ValueError(f'Viva overflow: {member["name"]}')
        para('WHAT TO SAY / '+viva[part*2]['line']+' '+viva[part*2+1]['line'],M,745,CW,8.4,10.5,TEAL,'UIB',maxh=30)
        # Source moved to normal footer text to avoid a collision with the closing lines.
        txt('Proof paths relative to src/dataguard unless app/ or manifests/ is shown.',M,779,7.6,color=GRAY)

    c.save()
    reader=PdfReader(PDF)
    assert len(reader.pages)==20
    assert all(abs(float(p.mediabox.width)-W)<1 and abs(float(p.mediabox.height)-H)<1 for p in reader.pages)
    text='\n'.join(page.extract_text() for page in reader.pages)
    for claim in NAMES+['Group A2','40.95%','39.79%','38.30%','75.90','70.12','160,202','30 tests']:
        assert claim in text,claim
    assert len(text)>25000
    (SRC/'layout_map.json').write_text(json.dumps(LAYOUT,indent=2))
    (SRC/'page_plan.json').write_text(json.dumps(PAGES,indent=2))
    (SRC/'extracted_pdf_text.txt').write_text(text,encoding='utf-8')
    shutil.copy2(__file__,SRC/'build_faculty_guide.py')
    (SRC/'README.md').write_text('''# Editable faculty-review handbook sources

The generator is `tools/report_generation/build_faculty_guide.py`; a snapshot is retained here.
Run the generator from its tools location with the bundled Python runtime (Reportlab, Pillow and pypdf).
Run `verify_review_claims.py` with the prepared ML environment to refresh read-only numerical evidence.
No generator trains models or writes scientific artifacts. Text, layout and vector diagrams are editable in the builder.

`verified_claims.json` holds claim-to-source provenance and inspected-file records.
`narrative_source.md` preserves the repository team/viva guide used for narrative context.
The separately named `DataGuard_ML_MIDSEM_TEAM_CONTRIBUTION_AND_VIVA_GUIDE_FINAL.md` was not present.
Current code overrides older UI/test descriptions in the narrative source.
`protected_baseline.json` records checksums before report generation.
`page_plan.json`, `layout_map.json` and `extracted_pdf_text.txt` support QA.
Original-image examples were read from local CIFAR bytes; observed-image references remain unchanged.
Screenshots are real current-app captures, taken in a separate browser tab at its native 1280 x 720 viewport.
Training curves and the confusion matrix are vector plots using the same verified saved values.

Typography: embedded Segoe UI regular/bold/italic; A4 portrait; 40-point margins.
Body text is typically 10.5-12 pt; viva quick-reference answers are 9.3 pt.
Academic phase is schematic. Total automated runtime and individual student authorship are unverified.
''',encoding='utf-8')
    print(f'Created {PDF}\n20 A4 pages; {len(text):,} searchable text characters; {len(LAYOUT)} layout objects.')

if __name__=='__main__': build()


