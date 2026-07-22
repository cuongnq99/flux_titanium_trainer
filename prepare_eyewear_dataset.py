#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path
from PIL import Image

IMAGE_EXTS={'.jpg','.jpeg','.png','.webp'}
DEFAULT_CATEGORIES=('front','angle_45','side','macro','wearing')

def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def args():
    p=argparse.ArgumentParser(description='Chuẩn bị dataset Product LoRA cho gọng kính Despoints')
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trigger',required=True)
    p.add_argument('--product-class',default='titanium eyeglasses')
    p.add_argument('--identity-description',default='',help='Mô tả cố định đặc điểm nhận dạng sản phẩm để nối vào caption')
    p.add_argument('--categories',nargs='+',default=list(DEFAULT_CATEGORIES))
    p.add_argument('--exclude-synthetic',action='store_true')
    p.add_argument('--max-synthetic-ratio',type=float,default=.15)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--normalize-jpeg',action='store_true',help='Chuyển ảnh sang RGB JPEG, giữ nguyên tỷ lệ')
    return p.parse_args()

def main():
    a=args(); src=a.source.resolve(); out=a.output.resolve(); images=out/'images'
    if not src.exists(): raise SystemExit(f'Không thấy dataset: {src}')
    if out.exists() and a.overwrite: shutil.rmtree(out)
    images.mkdir(parents=True,exist_ok=True)
    rows=[]; seen={}; stats={c:0 for c in a.categories}; synthetic=0
    skipped={'duplicate':[],'missing_caption':[],'invalid':[],'synthetic':[]}
    index=0
    for category in a.categories:
        folder=src/category
        if not folder.exists():
            print(f'[WARN] thiếu thư mục {category}: {folder}'); continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS: continue
            is_syn='SYN' in p.stem.upper() or 'SYNTH' in p.stem.upper()
            if is_syn and a.exclude_synthetic:
                skipped['synthetic'].append(str(p)); continue
            cp=p.with_suffix('.txt')
            if not cp.exists(): cp=src/'captions'/f'{p.stem}.txt'
            if not cp.exists() or not cp.read_text(encoding='utf-8').strip():
                skipped['missing_caption'].append(str(p)); continue
            caption=cp.read_text(encoding='utf-8').strip()
            identity=a.identity_description.strip()
            if a.trigger.lower() not in caption.lower():
                caption=f'{a.trigger} {a.product_class}, {caption}'
            if identity and identity.lower() not in caption.lower():
                caption=f'{caption}, {identity}'
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w,h=im.size
            except Exception as e:
                skipped['invalid'].append(f'{p}: {e}'); continue
            d=digest(p)
            if d in seen:
                skipped['duplicate'].append([str(p),seen[d]]); continue
            seen[d]=str(p); index+=1
            ext='.jpg' if a.normalize_jpeg else p.suffix.lower()
            name=f'{index:04d}_{category}_{p.stem}{ext}'
            dst=images/name
            if a.normalize_jpeg:
                with Image.open(p) as im:
                    im.convert('RGB').save(dst,quality=95,subsampling=0)
            else: shutil.copy2(p,dst)
            rows.append({'file_name':f'images/{name}','text':caption,'category':category,'synthetic':is_syn,'width':w,'height':h})
            stats[category]+=1; synthetic+=int(is_syn)
    with (out/'metadata.jsonl').open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps({'file_name':r['file_name'],'text':r['text']},ensure_ascii=False)+'\n')
    ratio=synthetic/max(1,len(rows))
    report={'trigger':a.trigger,'product_class':a.product_class,'image_count':len(rows),'category_counts':stats,
            'synthetic_count':synthetic,'synthetic_ratio':round(ratio,4),'synthetic_ratio_warning':ratio>a.max_synthetic_ratio,
            'skipped_counts':{k:len(v) for k,v in skipped.items()},'records':rows}
    (out/'dataset_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'skipped_report.json').write_text(json.dumps(skipped,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False,indent=2))
    if len(rows)<30: print('[WARN] Dataset dưới 30 ảnh: nguy cơ underfit hoặc overfit cao.')
    if stats.get('side',0)<8: print('[WARN] Side profile dưới 8 ảnh.')
    if ratio>a.max_synthetic_ratio: print('[WARN] Tỷ lệ ảnh synthetic vượt ngưỡng cấu hình.')
if __name__=='__main__': main()
