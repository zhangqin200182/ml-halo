#!/usr/bin/env python3
"""Validate a manually reviewed Tracker acceptance table against a frozen split.

This checks evidence completeness, NOT physical success automatically.
"""
import argparse
import csv
import json
from pathlib import Path
from data import sha, write_new

def review(manifest,labels,checkpoint,split):
    m=json.loads(Path(manifest).read_text());expected={r['file']:r for r in m['splits'][split]}
    with Path(labels).open() as f: rows=list(csv.DictReader(f))
    names=[r['motion_file'] for r in rows]
    if len(set(names))!=len(names) or set(names)!=set(expected):
        raise ValueError('labels must cover the frozen split exactly once')
    checkpoint_hash=sha(checkpoint);counts={'stable_sit':0,'seat_but_not_unloaded':0,'early_failure':0,'unverified':0}
    records=[]
    for r in rows:
        if r['motion_sha256']!=expected[r['motion_file']]['sha256']: raise ValueError('motion hash mismatch')
        if r['checkpoint_sha256']!=checkpoint_hash: raise ValueError('mixed checkpoint')
        status=r['status']
        if status not in counts: raise ValueError(f'unknown status {status}')
        if not r.get('protocol_id') or not r.get('reviewer'): raise ValueError('protocol_id and reviewer required')
        if r.get('start_frame')!='0': raise ValueError('full-task evaluation must start at frame zero')
        if status!='unverified':
            for field in ('video_path','trace_path'):
                p=Path(r[field])
                if not p.is_absolute(): p=Path(labels).resolve().parent/p
                if not p.is_file() or p.stat().st_size==0: raise ValueError(f'missing {field}: {p}')
        counts[status]+=1;records.append(r)
    if len({r['protocol_id'] for r in rows})!=1: raise ValueError('mixed protocols')
    return {'source':'manual_labels_with_artifact_checks','physics_automatically_verified':False,
            'checkpoint_sha256':checkpoint_hash,'manifest_sha256':sha(manifest),'split':split,'counts':counts,
            'total':len(rows),'stable_sit_fraction':None if counts['unverified'] else counts['stable_sit']/len(rows),
            'rows':records}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','labels','checkpoint','out'): p.add_argument('--'+name,required=True)
    p.add_argument('--split',choices=['dev','test'],default='dev');a=p.parse_args()
    result=review(a.manifest,a.labels,a.checkpoint,a.split);write_new(a.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
