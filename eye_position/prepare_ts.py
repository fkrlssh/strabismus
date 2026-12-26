"""AI Hub TS full-face and two-eye crops. Uses no EED images or gaze labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import threading

import cv2
import numpy as np

from gaze_features import FEATURES, ROOT, TASK, detector, measurements, read_rows
from ts_archive import TSArchive


def crop(gray,center,width,shape):
    # Sampling depends on the corners only, never on the target iris center.
    scale=shape[0]/width
    m=np.array([[scale,0,(shape[0]-1)/2-center[0]*scale],
                [0,scale,(shape[1]-1)/2-center[1]*scale]],np.float32)
    return cv2.warpAffine(gray,m,shape,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def extract_frame(model,raw,geometry=None):
    import mediapipe as mp
    if not raw:
        return 'decode',None
    try:
        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    except cv2.error:
        return 'decode',None
    if bgr is None:
        return 'decode',None
    for k in ((1,3,0,2) if bgr.shape[1]>bgr.shape[0] else (0,2,1,3)):
        rgb=np.ascontiguousarray(np.rot90(bgr,k)[:,:,::-1])
        h,w=rgb.shape[:2]
        res=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
        if geometry is not None and len(res.face_landmarks)>1:
            return 'no_single_face',None
        if len(res.face_landmarks)!=1 or len(res.facial_transformation_matrixes)!=1:
            continue
        xy=np.array([[p.x*w,p.y*h] for p in res.face_landmarks[0]])
        status,feat=measurements(xy,np.asarray(res.facial_transformation_matrixes[0]),w,h)
        if status=='face_geometry':
            continue
        if status!='ok':
            return status,None
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        span=np.linalg.norm(xy[263]-xy[33])
        midpoint=(xy[263]+xy[33])/2
        face=crop(gray,midpoint+[0,.19*span],2.15*span,(96,96))
        eyes=[]
        for a,b in ((33,133),(362,263)):
            eyes.append(crop(gray,(xy[a]+xy[b])/2,1.65*np.linalg.norm(xy[b]-xy[a]),(64,40)))
        if geometry is not None:
            geometry.update(corners=xy[[33,133,362,263]],width=w,height=h,rotation=k)
        return 'ok',(face,np.stack(eyes),np.array([feat[n] for n in FEATURES],np.float32),k)
    return 'no_single_face',None


def inventory(archive):
    members={}
    for item in archive.members:
        p=Path(item.name)
        if p.suffix.lower()!='.png':
            continue
        if not re.fullmatch(r'[FM]\d+_0[1-7]_1_[HML]',p.stem) or p.stem in members:
            raise ValueError('Unexpected TS frame or duplicate key')
        members[p.stem]=item
    counts=Counter(n.split('_')[0] for n in members)
    if not counts or set(counts.values())!={21}:
        raise ValueError('Expected 21 different photos per subject')
    return members,sorted(counts)


def prepare(archive,out,codes,workers):
    import mediapipe
    cv2.setNumThreads(1)
    store=TSArchive(archive)
    members,people=inventory(store)
    val={r['subject'] for r in read_rows(ROOT/'runs/neutral_scale/neutral_audit.csv')}
    if set(people)&val:
        raise ValueError('Subject overlap with VS')
    # Group IDs only. The source has no age or fixation fields.
    order=np.random.default_rng(117).permutation(people)
    n=round(.1*len(order))
    split={p:('test' if i<n else 'val' if i<2*n else 'train') for i,p in enumerate(order)}
    selection=[name for name in members if name.split('_')[1] in codes]
    manifest=dict(source='TS',codes=codes,subjects=len(people),frames=len(members),selected=len(selection),
                  split_counts=dict(Counter(split.values())),vs_overlap=0,teacher_sha256=hashlib.sha256(
                  TASK.read_bytes()).hexdigest(),features=FEATURES,age='unknown',gaze_labels=0,
                  index_sha256=hashlib.sha256(repr(list(members.values())).encode()).hexdigest())
    out.mkdir(parents=True,exist_ok=True)
    record=out/'index.json'
    if record.exists():
        if json.loads(record.read_bytes())!=manifest:
            raise ValueError('Changed source or settings. Use another output folder')
    else:
        if any(out.iterdir()):
            raise ValueError('Choose an empty output folder')
        record.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    local=threading.local()
    readers=[]
    def process(key):
        if not hasattr(local,'model'):
            import copy
            local.model=detector(TASK)
            local.reader=copy.copy(store).__enter__()
            readers.append((local.reader,local.model))
        return extract_frame(local.model,local.reader.read(members[key]))
    counts=Counter()
    print('TS',len(members),'subjects',len(people),'selected',len(selection),flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0,len(selection),128):
                names=selection[start:start+128]
                file=out/f'part_{start//128:04d}.npz'
                if file.exists():
                    with np.load(file,allow_pickle=False) as z:
                        if z['stem'].tolist()!=names:
                            raise ValueError('Shard inventory mismatch')
                        counts.update(z['status'].tolist())
                    continue
                rows=list(pool.map(process,names))
                status=[s for s,_ in rows]
                valid=[v for s,v in rows if s=='ok']
                if not valid:
                    raise ValueError('No usable photos in this shard')
                face,eyes,features,turns=map(np.stack,zip(*valid))
                temp=file.with_suffix('.partial.npz')
                np.savez(temp,stem=np.array(names),status=np.array(status),
                         split=np.array([split[k.split('_')[0]] for k in names]),
                         face=face,eyes=eyes,features=features,rotation=turns)
                temp.replace(file)
                counts.update(status)
                if start%512==0 or start+128>=len(selection):
                    print(sum(counts.values()),dict(counts),flush=True)
    finally:
        for reader,model in readers:
            reader.__exit__(None,None,None)
            model.close()
    manifest['status']=dict(counts)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ts',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--codes',nargs='+',choices=[f'{k:02d}' for k in range(1,8)],default=['02'])
    args=ap.parse_args()
    prepare(args.ts,args.out,sorted(set(args.codes)),args.workers)
