"""Adult binocular landmarks from matched TS photographs and TL metadata."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import threading
import zipfile

import cv2
import numpy as np
from gaze_features import ROOT, TASK, detector, read_rows
from prepare import extract
from prepare_ts import inventory
from ts_archive import TSArchive


def adult_inventory(archive,tl,rows):
    members,people=inventory(archive)
    split={}
    names=set()
    for r in rows:
        pid=r['subject']
        if split.setdefault(pid,r['split'])!=r['split'] or r['stem'] in names:
            raise ValueError('Inconsistent TS split')
        names.add(r['stem'])
    if names!={k for k in members if k.split('_')[1]=='02'} or set(split)!=set(people):
        raise ValueError('Unexpected TS subset')
    ages={}
    with zipfile.ZipFile(tl) as z:
        labels={Path(m.filename).stem:m for m in z.infolist() if m.filename.lower().endswith('.json')}
        if labels.keys()!=members.keys() or len(labels)!=sum(m.filename.lower().endswith('.json') for m in z.infolist()):
            raise ValueError('TS/TL key mismatch')
        for name,entry in labels.items():
            if name not in names:
                continue
            rec=json.loads(z.read(entry))
            pid=name.split('_')[0]
            if (rec['filename']!=pid or rec['expression'].casefold()!='neutral'
                    or ages.setdefault(pid,rec['age'])!=rec['age']):
                raise ValueError('Inconsistent TL metadata')
    selected=[k for k in members if k in names and ages[k.split('_')[0]]=='adult']
    adults={p for p in people if ages[p]=='adult'}
    print('TS/TL pairs',len(labels),'neutral subjects',dict(Counter(ages.values())),
          'adult photos',len(selected),flush=True)
    return members,selected,{p:split[p] for p in sorted(adults)},dict(Counter(ages.values()))


def main(a):
    import mediapipe as mp
    cv2.setNumThreads(1)
    archive=TSArchive(a.ts)
    members,selected,split,ages=adult_inventory(archive,a.tl,read_rows(a.source))
    info=dict(source='training',teacher='MediaPipe FaceLandmarker, pseudo-labels',
              teacher_sha256=hashlib.sha256(TASK.read_bytes()).hexdigest(),people=len(split),
              selected=len(selected),age_by_subject=dict.fromkeys(split,'adult'),
              split_by_subject=split,age_counts=ages,expression='Neutral',
              archive_index=hashlib.sha256(repr(list(members.values())).encode()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True)
    record=a.out/'index.json'
    if record.exists():
        if json.loads(record.read_bytes())!=info:
            raise ValueError('Input changed, choose a new output folder')
    else:
        if any(a.out.iterdir()):
            raise ValueError('Expected an empty folder')
        record.write_text(json.dumps(info),encoding='utf8')
    local=threading.local()
    workers=[]
    def process(key):
        if not hasattr(local,'reader'):
            local.reader=copy.copy(archive).__enter__()
            local.model=detector(TASK)
            workers.append((local.reader,local.model))
        raw=local.reader.read(members[key])
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        return extract(local.model,mp,im,key) if im is not None else 'decode'
    counts=Counter()
    retained=set()
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for i in range(0,len(selected),128):
                keys=selected[i:i+128]
                part=a.out/f'part_{i//128:04d}.npz'
                if not part.exists():
                    rows=list(pool.map(process,keys))
                    good=[(k,r) for k,r in zip(keys,rows) if not isinstance(r,str)]
                    tmp=part.with_suffix('.partial.npz')
                    np.savez(tmp,all_keys=keys,status=[r if isinstance(r,str) else 'ok' for r in rows],
                             stem=[k for k,r in good],image=np.stack([r[0] for k,r in good]),
                             points=np.stack([r[1] for k,r in good]))
                    tmp.replace(part)
                with np.load(part,allow_pickle=False) as f:
                    if f['all_keys'].tolist()!=keys:
                        raise ValueError('Unexpected TS shard')
                    counts.update(f['status'].tolist())
                    retained.update(k.split('_')[0] for k in f['stem'])
                if i%512==0 or i+128>=len(selected):
                    print(sum(counts.values()),dict(counts),flush=True)
    finally:
        for reader,model in workers:
            reader.__exit__(None,None,None)
            model.close()
    info.update(usable_people=len(retained),counts=dict(counts))
    (a.out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ts',type=Path,required=True)
    p.add_argument('--tl',type=Path,required=True)
    p.add_argument('--source',type=Path,default=ROOT/'runs/ts_neutral/features.csv')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args())
