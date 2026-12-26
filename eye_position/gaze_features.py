"""Full-face pose and two eye measurements for the camera-fixation task.

Neither face orientation nor iris position supplies the fixation label.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TASK=ROOT/'face_landmarker.task'
POSE=[f'pose_{i}{j}' for i in range(3) for j in range(3)]
FACE=POSE+['eyes_x','eyes_y','outer_span','nose_x','nose_y']
EYE=['iris_u','iris_v','opening','iris_diameter','corner_slope','width_ratio']
FEATURES=FACE+[s+'_'+k for s in ('left','right') for k in EYE]
TARGETS=['left_on_target','right_on_target']


def detector(task):
    import mediapipe as mp
    options=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=task.read_bytes()),
        num_faces=2,output_facial_transformation_matrixes=True)
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def measurements(xy,pose,w,h):
    """Viewer-left, viewer-right. Both axes use inter-canthus width units."""
    if xy.shape!=(478,2) or pose.shape!=(4,4) or not np.isfinite(xy).all() or not np.isfinite(pose).all():
        return 'invalid_mesh',{}
    a,b=xy[33],xy[263]
    span=np.linalg.norm(b-a)
    if span<60 or b[0]<=a[0] or xy[152,1]<=xy[1,1]:
        return 'face_geometry',{}
    if np.any(xy[[10,152,1,33,263,133,362,468,473]]<0) or np.any(
            xy[[10,152,1,33,263,133,362,468,473]]>=[w,h]):
        return 'partial_face',{}
    axis=(b-a)/span
    basis=np.array([axis,[-axis[1],axis[0]]])
    mid=(a+b)/2
    values=[*pose[:3,:3].ravel(),*(mid/[w,h]),span/w,*(basis@(xy[1]-mid)/span)]
    for i,j,upper,lower,iris in [(33,133,159,145,468),(362,263,386,374,473)]:
        corners=basis@(xy[j]-xy[i])
        width=corners[0]
        if width<15:
            return 'eye_resolution',{}
        center=basis@(xy[iris]-(xy[i]+xy[j])/2)/width
        aperture=(basis@(xy[lower]-xy[upper]))[1]/width
        diameter=np.ptp((xy[iris+1:iris+5]-xy[iris])@axis)/width
        if aperture<.14 or not 0<.5+center[0]<1 or not .12<diameter<.9:
            return 'eye_visibility',{}
        values.extend([.5+center[0],center[1],aperture,diameter,corners[1]/width,width/span])
    return 'ok',dict(zip(FEATURES,map(float,values)))


def extract(model,raw,rotation=0):
    import mediapipe as mp
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        return 'decode',{}
    image=np.ascontiguousarray(np.rot90(image,rotation)[:,:,::-1])
    result=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=image))
    if len(result.face_landmarks)!=1 or len(result.facial_transformation_matrixes)!=1:
        return 'need_one_full_face',{}
    h,w=image.shape[:2]
    xy=np.array([[v.x*w,v.y*h] for v in result.face_landmarks[0]])
    return measurements(xy,np.asarray(result.facial_transformation_matrixes[0]),w,h)


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def aihub(archive):
    # Reuse age metadata, subject split and stored upright rotation, never the cropped image.
    ages={row['subject']:row['age'] for row in read_rows(ROOT/'runs/neutral_scale/neutral_audit.csv')}
    split=read_rows(ROOT/'runs/pilot/split.csv')
    selected={r['stem']:r for r in split if ages[r['subject']] in ('adult','elder')}
    turns={}
    for part in (ROOT/'runs/vs').glob('part_*.npz'):
        with np.load(part,allow_pickle=False) as z:
            turns.update(zip(z['stem'].tolist(),z['rotation'].tolist()))
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            path=Path(entry.filename)
            if path.suffix.lower()!='.png' or path.stem not in selected:
                continue
            meta=selected.pop(path.stem)
            meta.update(age=ages[meta['subject']],left_on_target='',right_on_target='')
            yield meta,z.read(entry),turns[path.stem]
    if selected:
        raise ValueError('Missing original full-face images')


def labelled(manifest):
    seen=set()
    groups={}
    for row in read_rows(manifest):
        file=(manifest.parent/row['file']).resolve()
        if file in seen or not row['subject'] or row['split'] not in ('train','val','test'):
            raise ValueError('Expected unique files and a subject and split per row')
        seen.add(file)
        if groups.setdefault(row['subject'],row['split'])!=row['split']:
            raise ValueError('Subject occurs in multiple splits')
        meta=dict(stem=row['file'],subject=row['subject'],age=row.get('age',''),split=row['split'])
        meta.update({k:row.get(k,'') for k in TARGETS})
        yield meta,file.read_bytes(),0


def prepare(source,out,task):
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose a new output directory')
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    by_group={}
    with detector(task) as model,(out/'features.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['stem','subject','age','split','status',*FEATURES,*TARGETS])
        writer.writeheader()
        for i,(row,raw,rotation) in enumerate(source,1):
            status,features=extract(model,raw,rotation)
            writer.writerow(dict(**row,status=status,**features))
            counts[status]+=1
            if status=='ok':
                key=row['age']+'_'+row['split']
                group=by_group.setdefault(key,dict(ids=set(),images=0,paired_targets=0))
                group['ids'].add(row['subject'])
                group['images']+=1
                group['paired_targets']+=int(all(row[k] in ('0','1') for k in TARGETS))
            if i%400==0:
                print(i,dict(counts),flush=True)
    for group in by_group.values():
        group['people']=len(group.pop('ids'))
    report=dict(status=dict(counts),accepted=by_group,task_sha256=hashlib.sha256(task.read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--aihub-zip',type=Path)
    source.add_argument('--manifest',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    prepare(aihub(args.aihub_zip) if args.aihub_zip else labelled(args.manifest),args.out,TASK)
