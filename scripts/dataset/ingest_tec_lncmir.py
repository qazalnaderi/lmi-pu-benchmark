"""Convert the published TEC-LncMir 3-column pair table and its FASTA files
into an identifier-keyed, POSITIVE-ONLY interaction table plus 65D sequence
features. No original SPMLMI matrix, old Test, or val_report is ever read.

Sources (pinned to GitHub commit, not a primary experimental-data release):
  https://github.com/tingpeng17/TEC-LncMir
The repo's train.py reads pairs as [lnc_id, miRNA_id, label].
Only label==1 is a recorded positive. label==0 is *not* a verified negative.

Run --self-test before using real files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

KMER_NAMES = [''.join(t) for t in itertools.product('ACGU', repeat=3)]
KMER_INDEX = {s:i for i,s in enumerate(KMER_NAMES)}
PINNED_REPO = 'https://github.com/tingpeng17/TEC-LncMir'
PINNED_SHA = '3dd822137bee075184fcd4d61c92ade23a6b2d57'


def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def open_fasta(p:Path):
    """Read FASTA .fa/.fasta or zipped FASTA without extracting the full archive."""
    if p.suffix.lower() == '.zip':
        with zipfile.ZipFile(p) as z:
            files=[n for n in z.namelist() if not n.endswith('/') and re.search(r'\.(fa|fasta|fna)$',n,re.I)]
            if len(files)!=1:
                raise ValueError(f'Expected exactly one FASTA in {p}; found {files[:8]}')
            with z.open(files[0]) as binary:
                with io.TextIOWrapper(binary,encoding='utf-8-sig') as f:
                    yield f
    else:
        with p.open('r',encoding='utf-8-sig') as f:
            yield f


def parse_fasta(path:Path,needed=None):
    """Stream source FASTA; retain only explicitly requested partner identifiers."""
    seqs={}; invalid={}; duplicates=0
    with open_fasta(path) as f:
        name=None; parts=[]
        def process():
            nonlocal duplicates
            if name is None or (needed is not None and name not in needed):return
            seq=''.join(parts).upper().replace('T','U')
            if len(seq)<3 or set(seq)-set('ACGU'):
                invalid[name]='short_or_non_ACGU'
                return
            if name in seqs:
                duplicates += 1
                if seqs[name]!=seq: raise ValueError(f'Conflicting FASTA sequences for id {name!r}')
            else:seqs[name]=seq
        for line in f:
            line=line.strip()
            if not line:continue
            if line.startswith('>'):
                process()
                name=line[1:].split()[0].split('|')[0].strip()
                if not name:raise ValueError('Empty FASTA identifier')
                parts=[]
            elif name is None:
                raise ValueError('Sequence before FASTA header')
            else:parts.append(line)
        process()
    return seqs,invalid,duplicates


def kmer65(s:str):
    counts=[0]*64
    for j in range(len(s)-2):counts[KMER_INDEX[s[j:j+3]]]+=1
    n=len(s)-2
    return [a/n for a in counts]+[math.log1p(len(s))]


def parse_pairs(path:Path):
    """TEC-LncMir uses headerless TAB separated lnc_id, miRNA_id, binary label."""
    positives=set(); negatives=set(); rows=0; npos=0; nzero=0
    with path.open(encoding='utf-8-sig',newline='') as f:
        for line_no,row in enumerate(csv.reader(f,delimiter='\t'),1):
            if not row or (len(row)==1 and not row[0].strip()):continue
            if len(row)!=3:
                raise ValueError(f'{path}:{line_no}: expected 3 TSV columns, found {len(row)}')
            lnc,mir,label=(v.strip() for v in row)
            if not lnc or not mir:raise ValueError(f'{path}:{line_no}: empty RNA ID')
            if label not in ('0','1'):
                raise ValueError(f'{path}:{line_no}: unexpected label {label!r}; do not guess semantics')
            rows+=1
            if label=='1':positives.add((mir,lnc));npos+=1
            else:negatives.add((mir,lnc));nzero+=1
    conflict=positives & negatives
    if conflict:
        raise ValueError(f'{len(conflict)} pairs have both 0 and 1 labels; source requires manual reconciliation')
    if not positives:raise ValueError('No positive pairs in input')
    return positives,{'source_rows':rows,'positive_source_rows':npos,'zero_labeled_source_rows_ignored':nzero,
                      'unique_positive_pairs':len(positives),'duplicate_positive_rows':npos-len(positives)}


def write_csv(path,columns,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(rows)


def build(pairs_path,mi_fasta,lnc_fasta,outdir,repo_sha=PINNED_SHA):
    inputs=[Path(x) for x in (pairs_path,mi_fasta,lnc_fasta)]
    for p in inputs:
        if not p.is_file():raise FileNotFoundError(p)
        if re.search(r'(^|[\\/_.-])(val_report|test_fold|test_labels)([\\/_.-]|$)',str(p),re.I):
            raise PermissionError(f'Refusing existing test/report file: {p}')
    pos,report=parse_pairs(inputs[0])
    mir_used={m for m,l in pos};lnc_used={l for m,l in pos}
    mir,invalid_mir,dmi=parse_fasta(inputs[1],mir_used)
    lnc,invalid_lnc,dlnc=parse_fasta(inputs[2],lnc_used)
    # Validate exact identity within the two published FASTA namespaces.
    absent_mir=sorted(mir_used-set(mir))
    absent_lnc=sorted(lnc_used-set(lnc))
    kept=sorted((m,l) for m,l in pos if m in mir and l in lnc)
    if not kept:raise ValueError('No matched positive pair; verify FASTA and pair-table conventions')
    # Restrict feature universe to RNA IDs with usable sequences from the same
    # published dataset; no guessed joins to SPMLMI identifiers.
    feature_rows=[]
    for rtype,seqs in (('miRNA',mir),('lncRNA',lnc)):
        for rna_id,seq in sorted(seqs.items()):
            feature_rows.append([rtype,rna_id,len(seq),hashlib.sha256(seq.encode()).hexdigest(),*kmer65(seq)])
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    names=['published_positive_pairs.csv','sequence_3mer_features.csv','unmapped_positive_ids.csv','dataset_manifest.json']
    existing=[name for name in names if (outdir/name).exists()]
    if existing:
        raise FileExistsError(f'Refusing to overwrite existing output files: {existing}; choose a new --out-dir')
    out_pairs=outdir/'published_positive_pairs.csv'
    write_csv(out_pairs,['mirna_id','lncrna_id','label_status','source_database','source_repo_sha'],
              [[m,l,'recorded_positive','TEC-LncMir / lncRNASNP2-derived',repo_sha] for m,l in kept])
    out_feat=outdir/'sequence_3mer_features.csv'
    write_csv(out_feat,['rna_type','rna_id','length','sequence_sha256',
                        *['kmer_'+s for s in KMER_NAMES],'log1p_length'],feature_rows)
    out_missing=outdir/'unmapped_positive_ids.csv'
    write_csv(out_missing,['rna_type','rna_id','reason'],
              [['miRNA',x,invalid_mir.get(x,'missing_from_fasta')] for x in absent_mir]+
              [['lncRNA',x,invalid_lnc.get(x,'missing_from_fasta')] for x in absent_lnc])
    report.update({'matched_unique_positive_pairs':len(kept),'unique_mirna_ids_in_positives':len(mir_used),
                   'unique_lncrna_ids_in_positives':len(lnc_used),
                   'positive_mirna_ids_missing_sequence':len(absent_mir),
                   'positive_lncrna_ids_missing_sequence':len(absent_lnc),
                   'positive_pair_coverage_with_sequences':len(kept)/len(pos),
                   'feature_rows_mirna':len(mir),'feature_rows_lncrna':len(lnc),
                   'invalid_sequence_ids_mirna':len(invalid_mir),'invalid_sequence_ids_lncrna':len(invalid_lnc),
                   'duplicate_fasta_ids_mirna':dmi,'duplicate_fasta_ids_lncrna':dlnc,
                   'input_sha256':{p.name:digest(p) for p in inputs},
                   'source_repo':PINNED_REPO,'source_repo_sha_declared':repo_sha,
                   'source_repo_sha_is_locally_verified':False,
                   'source_lineage':'Published TEC-LncMir dataset derived from lncRNASNP2; not a fresh independent validation resource',
                   'label_definition':'Source label 1 = recorded positive. Source label 0 discarded; NOT a verified biological negative.',
                   'original_spmlmi_matrix_alignment':'NOT INVOLVED; unrelated published ID-labeled dataset',
                   'evaluation_warning':'Define NEW cold splits; never reuse source paper train/test splits as unseen confirmation',
                   'generated_utc':datetime.now(timezone.utc).isoformat()})
    (outdir/'dataset_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def selftest():
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        (d/'pairs.txt').write_text('L1\tM1\t1\nL1\tM1\t1\nL2\tM1\t0\nL2\tM2\t1\n',encoding='utf-8')
        (d/'mir.fa').write_text('>M1|desc\nAAAC\n>M2\nACGT\n',encoding='utf-8')
        with zipfile.ZipFile(d/'lnc.zip','w') as z:z.writestr('outLncRNA.fa','>L1 desc\nAUUU\n>L2\nAAAAC\n')
        r=build(d/'pairs.txt',d/'mir.fa',d/'lnc.zip',d/'out')
        assert r['source_rows']==4 and r['positive_source_rows']==3
        assert r['unique_positive_pairs']==2 and r['duplicate_positive_rows']==1
        assert r['zero_labeled_source_rows_ignored']==1 and r['matched_unique_positive_pairs']==2
        with (d/'out'/'sequence_3mer_features.csv').open() as f:
            data=list(csv.DictReader(f))
        assert len(data)==4 and len(data[0])==69  # metadata 4 + 65 features
        assert abs(sum(float(data[0]['kmer_'+k]) for k in KMER_NAMES)-1.0)<1e-10
        assert (d/'out'/'published_positive_pairs.csv').exists()
        assert sorted(parse_fasta(d/'mir.fa')[0].items())==[('M1','AAAC'),('M2','ACGU')]
        assert len(parse_fasta(d/'mir.fa',{'M1'})[0])==1
        (d/'bad.txt').write_text('L1\tM1\t1\nL1\tM1\t0\n')
        try:parse_pairs(d/'bad.txt');raise AssertionError('conflict not detected')
        except ValueError:pass
        (d/'bad.txt').write_text('L1\tM1\tunknown\n')
        try:parse_pairs(d/'bad.txt');raise AssertionError('unknown label not detected')
        except ValueError:pass
        (d/'bad.txt').write_text('L1\tM1\t1\tfoo\n')
        try:parse_pairs(d/'bad.txt');raise AssertionError('extra columns not detected')
        except ValueError:pass
    print('PASS: 8 adapter checks (schema, positive-only, duplicate, zip FASTA, 65D, normalization, conflicts, invalid labels)')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--pairs',type=Path)
    p.add_argument('--mirna-fasta',type=Path)
    p.add_argument('--lncrna-fasta',type=Path,help='FASTA .fa or original outLncRNA.zip')
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--repo-sha',default=PINNED_SHA)
    args=p.parse_args()
    if args.self_test:
        selftest();return
    if any(v is None for v in (args.pairs,args.mirna_fasta,args.lncrna_fasta,args.out_dir)):
        p.error('Provide --pairs --mirna-fasta --lncrna-fasta --out-dir')
    print(json.dumps(build(args.pairs,args.mirna_fasta,args.lncrna_fasta,args.out_dir,args.repo_sha),indent=2))


if __name__=='__main__': main()
