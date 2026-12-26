"""Prepare local eye strips with MediaPipe pseudo-labels from AI Hub 71785."""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from geometry import W, H, check_points, image_crop, transform


def entries(path, suffix):
    if path.is_dir():
        for p in path.rglob('*'):
            if p.suffix.lower() == suffix:
                yield p.stem, p.read_bytes
    else:
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                p = Path(member.filename)
                if p.suffix.lower() == suffix:
                    yield p.stem, lambda m=member: archive.read(m)


def read_ages(path):
    result = {}
    if path:
        for stem, read in entries(path,'.json'):
            obj = json.loads(read())
            age = str(obj.get('age','unknown')).lower()
            subject = stem.split('_')[0]
            if result.setdefault(subject,age) != age:
                raise ValueError('Inconsistent age group: '+subject)
    return result


def seed_for(stem):
    return int.from_bytes(hashlib.sha256(stem.encode()).digest()[:4],'little')


def detect(detector, mp, rgb):
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=np.ascontiguousarray(rgb)))
    if len(result.face_landmarks) != 1:
        return None
    return np.array([(p.x*rgb.shape[1],p.y*rgb.shape[0]) for p in result.face_landmarks[0]],np.float32)


def extract(detector, mp, image, stem):
    # Landscape images in this download are typically stored on their side.
    rotations = (1,0,3,2) if image.shape[1]>image.shape[0] else (0,1,3,2)
    for rotation in rotations:
        rgb = np.ascontiguousarray(np.rot90(image,rotation)[:,:,::-1])
        lm = detect(detector,mp,rgb)
        if lm is None or len(lm)<478:
            continue
        dx,dy = lm[263]-lm[33]
        if dx>60 and abs(dy)<.32*dx and lm[152,1]>lm[1,1]:
            break
    else:
        return 'face_or_pose'
    # Second pass on a face window for an independent scale-consistency check.
    h,w=rgb.shape[:2]
    center = (lm[33]+lm[263])/2
    x,y = np.maximum(0,np.floor(center-[1.25*dx,1.05*dx])).astype(int)
    x2,y2 = np.minimum([w,h],np.ceil(center+[1.25*dx,1.45*dx])).astype(int)
    if x2<=x or y2<=y:
        return 'face_window'
    refined=detect(detector,mp,rgb[y:y2,x:x2])
    if refined is None or len(refined)<478:
        return 'second_pass'
    refined += np.array([x,y],dtype=np.float32)
    ix=[33,133,362,263,468,473]
    if np.max(np.linalg.norm(refined[ix]-lm[ix],axis=1))>.055*dx:
        return 'unstable'
    lm=refined
    widths=np.linalg.norm(lm[[33,362]]-lm[[133,263]],axis=1)
    openness=np.linalg.norm(lm[[159,386]]-lm[[145,374]],axis=1)/np.maximum(widths,1)
    if openness.min()<.14:
        return 'low_aperture'
    # Image-left canthus, two horizontal extrema of fitted iris, image-right canthus.
    points=[]
    for start,end,ring in [(33,133,469),(362,263,474)]:
        iris=lm[ring:ring+4]
        points.extend([lm[start],iris[iris[:,0].argmin()],iris[iris[:,0].argmax()],lm[end]])
    pts=np.array(points,dtype=np.float32)
    reason=check_points(pts)
    if reason:
        return reason
    # Vary the crop, including on held-out data. A centered crop would leak position.
    rng=np.random.default_rng(seed_for(stem))
    span=pts[-1,0]-pts[0,0]
    width=span/rng.uniform(.53,.76)
    center=(pts[0]+pts[-1])/2 + width*rng.uniform([-.065,-.063],[.065,.063])
    patch,m=image_crop(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),center,width)
    xy=transform(pts,m)
    if np.any(xy<2) or np.any(xy>[W-3,H-3]):
        return 'crop_bounds'
    return patch,xy,rotation,m,float(openness.min())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,required=True,help='AI Hub PNG directory or ZIP')
    ap.add_argument('--labels',type=Path,help='Optional matching JSON directory/ZIP for age')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--task',type=Path,default=Path(__file__).resolve().parents[1]/'face_landmarker.task')
    ap.add_argument('--per-person',type=int,default=0,help='0 uses all images')
    ap.add_argument('--source',choices=['training','validation','sample'],required=True)
    ap.add_argument('--resume',action='store_true',help='Resume a stopped pass with the same source and settings')
    args=ap.parse_args()
    if (args.out/'manifest.json').exists() or (args.out.exists() and any(args.out.iterdir()) and not args.resume):
        ap.error('Choose an empty output folder to avoid mixing data.')
    if args.images.name.upper().startswith('VS.') and args.source!='validation':
        ap.error('VS.zip is validation data.')
    import mediapipe as mp
    cv2.setNumThreads(1)
    ages=read_ages(args.labels)
    names=defaultdict(list)
    for stem,_ in entries(args.images,'.png'):
        if re.fullmatch(r'[FM]\d+_\d+_\d+_[HML]',stem,re.I):
            names[stem.split('_')[0]].append(stem)
    if not names:
        ap.error('No AI Hub 71785 face PNGs found')
    if args.labels and not (set(ages)&set(names)):
        ap.error('No matching JSON subjects')
    chosen=set()
    for person,files in names.items():
        if len(files)!=len(set(files)):
            ap.error('Duplicate filenames for '+person)
        chosen.update(sorted(files,key=seed_for)[:args.per_person or None])
    print(f'{len(names)} subjects, {len(chosen)} selected frames',flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    task=args.task.read_bytes()
    opt=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=task),
                                              num_faces=1)
    reasons=Counter()
    accepted=Counter()
    buf=[]
    total=0
    done=set()
    audit=args.out/'audit.csv'
    previous=[]
    if args.resume:
        for part in sorted(args.out.glob('part_*.npz')):
            with np.load(part,allow_pickle=False) as shard:
                done.update(shard['stem'].tolist())
        if done and (not done.issubset(chosen) or len(done)%512):
            raise ValueError('Mismatched or incomplete shards')
        committed=len(done)
        with audit.open(encoding='utf-8',newline='') as f:
            for row in csv.reader(f):
                if len(row)!=5 or row[0]=='stem' or row[0] not in chosen:
                    continue
                if row[3]=='ok':
                    if row[0] not in done:
                        continue
                    accepted[row[1]]+=1
                    total+=1
                previous.append(row)
                reasons[row[3]]+=1
                done.add(row[0])
        if total!=committed or len(done)!=len(previous):
            raise ValueError('Inconsistent saved points')
        print('Reusing',total,'frames',flush=True)
    def save_chunk(number):
        dest=args.out/f'part_{number:04d}.npz'
        tmp=args.out/'writing.npz'
        np.savez(tmp,
                 image=np.stack([x[0] for x in buf]),points=np.stack([x[1] for x in buf]),
                 stem=np.array([x[2] for x in buf]),rotation=np.array([x[3] for x in buf]),
                 affine=np.stack([x[4] for x in buf]))
        tmp.replace(dest)
        buf.clear()
    with mp.tasks.vision.FaceLandmarker.create_from_options(opt) as detector, \
            audit.open('w',newline='',encoding='utf-8') as f:
        log=csv.writer(f)
        log.writerow(['stem','subject','age','qc','min_aperture'])
        log.writerows(previous)
        f.flush()
        for stem,read in entries(args.images,'.png'):
            if stem not in chosen or stem in done:
                continue
            img=cv2.imdecode(np.frombuffer(read(),np.uint8),cv2.IMREAD_COLOR)
            result=extract(detector,mp,img,stem) if img is not None else 'decode'
            person=stem.split('_')[0]
            aperture=''
            if isinstance(result,str):
                reason=result
            else:
                patch,pts,angle,m,aperture=result
                buf.append((patch,pts,stem,angle,m))
                accepted[person]+=1
                total+=1
                reason='ok'
            reasons[reason]+=1
            log.writerow([stem,person,ages.get(person,'unknown'),reason,aperture])
            if len(buf)==512:
                f.flush()
                save_chunk(total//512-1)
            if sum(reasons.values())%250==0:
                print(sum(reasons.values()),dict(reasons),flush=True)
    if buf:
        save_chunk(total//512)
    summary=dict(source=args.source, teacher='MediaPipe FaceLandmarker, pseudo-labels',
                 teacher_sha256=hashlib.sha256(task).hexdigest(), people=len(names),
                 usable_people=len(accepted), selected=len(chosen), counts=dict(reasons),
                 age_by_subject={p:ages.get(p,'unknown') for p in sorted(names)})
    if not total:
        raise ValueError(str(reasons))
    (args.out/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('QC',dict(reasons),'subjects retained',len(accepted),flush=True)


if __name__=='__main__':
    main()
