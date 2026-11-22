"""Fresh entity-cold PU *validation pilot* on explicit-ID TEC-LncMir pairs.

This script never reads the historical SPMLMI ML, LS, MS or old Test files.
It reserves an entity-disjoint NEW cold test group, but never scores it.
Only the NEW cold validation entities are scored, using annotation proxies.

Inputs are the outputs of ingest_tec_lncmir.py. All source zeros were discarded
by the importer. The complement of the recorded positives is U, NOT a verified
negative set.  Shared NumPy MLP (132->64->64->1) / predeclared training budget.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pu_cold"))
from pu_cold_features import align_features_to_ids, load_sequence_features
from pu_cold_losses import make_objective
from pu_cold_model import TrainBudget, PairMLP, make_schedule, train, prepare_training, cold_store

ARMS = ("rn_balanced", "weighted_rho", "weighted_pi", "corrected_pi")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def check_data(paths, manifest):
    paths = {k: Path(v) for k,v in paths.items()}
    if not all(p.is_file() for p in paths.values()):
        raise FileNotFoundError(str(paths))
    mani = json.loads(Path(manifest).read_text(encoding='utf-8'))
    if mani.get('matched_unique_positive_pairs', 0) <= 0 or mani.get('positive_pair_coverage_with_sequences') != 1.0:
        raise ValueError('Dataset manifest has incomplete sequence coverage')
    if 'Source label 0 discarded' not in mani.get('label_definition', ''):
        raise ValueError('Label provenance in manifest is not as expected')
    return mani


def load_tec(data_dir):
    d = Path(data_dir)
    m = check_data({'pairs':d/'published_positive_pairs.csv', 'features':d/'sequence_3mer_features.csv'},d/'dataset_manifest.json')
    frame = pd.read_csv(d/'published_positive_pairs.csv', dtype={'mirna_id':str,'lncrna_id':str})
    required = {'mirna_id','lncrna_id','label_status'}
    if not required <= set(frame):
        raise ValueError('Unexpected pair columns')
    if len(frame) != m['matched_unique_positive_pairs']:
        raise ValueError('Pair count differs from manifest')
    if not frame['label_status'].eq('recorded_positive').all():
        raise ValueError('Input contains non-positive or unknown labels')
    if frame[['mirna_id','lncrna_id']].duplicated().any():
        raise ValueError('Duplicate positive pairs')
    features = pd.read_csv(d/'sequence_3mer_features.csv')
    if not {'rna_type','rna_id'} <= set(features):
        raise ValueError('Missing feature metadata')
    if features['rna_id'].duplicated().any():
        raise ValueError('Ambiguous RNA IDs in features')
    mi = sorted(features.loc[features.rna_type.eq('miRNA'),'rna_id'].astype(str))
    ln = sorted(features.loc[features.rna_type.eq('lncRNA'),'rna_id'].astype(str))
    if len(mi) != m['feature_rows_mirna'] or len(ln) != m['feature_rows_lncrna']:
        raise ValueError('Feature inventory count differs from manifest')
    if not set(frame.mirna_id).issubset(mi) or not set(frame.lncrna_id).issubset(ln):
        raise ValueError('Positive partner missing from sequence feature table')
    seq = load_sequence_features(d/'sequence_3mer_features.csv', id_col='rna_id')
    Xm, miss_m = align_features_to_ids(seq, mi)
    Xl, miss_l = align_features_to_ids(seq, ln)
    if miss_m.any() or miss_l.any():
        raise ValueError('Real dataset includes missing or invalid sequences')
    im = {v:i for i,v in enumerate(mi)}
    il = {v:i for i,v in enumerate(ln)}
    row=np.array([im[v] for v in frame.mirna_id],dtype=int)
    col=np.array([il[v] for v in frame.lncrna_id],dtype=int)
    return {'mir_ids':mi,'lnc_ids':ln,'Xm':Xm,'Xl':Xl,'positive_mir':row,'positive_lnc':col,
            'manifest':m,'file_sha256':{p.name:sha256_file(p) for p in (d/'published_positive_pairs.csv',d/'sequence_3mer_features.csv')}}


def make_entity_split(n, seed, axis, val_fraction=0.15, test_fraction=0.15):
    """Split IDs only, WITHOUT looking at positive pair labels or degree."""
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction+test_fraction < 0.5):
        raise ValueError('Entity split fractions invalid')
    perm = np.random.default_rng(seed + (0 if axis=='miRNA' else 131071)).permutation(n)
    nv, nt = max(2,int(round(val_fraction*n))),max(2,int(round(test_fraction*n)))
    if n-nv-nt < 10:
        raise ValueError('Too few training RNA entities')
    train=np.sort(perm[nv+nt:])
    val=np.sort(perm[:nv])
    test=np.sort(perm[nv:nv+nt])
    assert len(np.unique(np.concatenate([train,val,test])))==n
    return train,val,test


def tie_aware_recall_at(scores, labels, k):
    if not (len(scores)==len(labels)):
        raise ValueError('Mismatched arrays')
    positive=int(labels.sum())
    if positive==0:return float('nan')
    k=min(int(k),len(scores))
    order=np.argsort(-scores,kind='mergesort')
    s=scores[order]; y=labels[order]
    if k==len(s):return 1.0
    cut=s[k-1]
    above=s>cut
    tied=s==cut
    retained=float(y[above].sum())
    remaining=k-int(above.sum())
    retained+=remaining*float(y[tied].mean())
    return retained/positive


def within_warm_auc(score2d, labels2d):
    """Comparison-weighted mean AUC within each fixed known-side target.
    A group with only one class is excluded, and all tied pairs count half.
    """
    numerator=0.; denominator=0; mixed=0; varying=0
    for j in range(score2d.shape[1]):
        labels=labels2d[:,j]
        if not (np.any(labels) and np.any(~labels)):
            continue
        mixed+=1
        scores=score2d[:,j]
        if np.ptp(scores)>0: varying+=1
        pairs=int(labels.sum())*int((~labels).sum())
        numerator+=roc_auc_score(labels,scores)*pairs
        denominator+=pairs
    return (numerator/denominator if denominator else float('nan'),mixed,varying)


def report_metrics(score, label2d):
    score=np.asarray(score, float)
    if score.shape != label2d.shape or not np.isfinite(score).all():
        raise ValueError('Bad evaluation score shape or non-finite values')
    y=label2d.ravel().astype(bool); s=score.ravel()
    if y.sum()==0 or (~y).sum()==0:
        raise ValueError('Val population must include P and U')
    ww,mixed,varying=within_warm_auc(score,label2d)
    return {'proxy_ap':float(average_precision_score(y,s)),'proxy_auroc':float(roc_auc_score(y,s)),
            'within_warm_auc':float(ww),'mixed_warm_groups':mixed,'varying_warm_groups':varying,
            'recall_at_100':tie_aware_recall_at(s,y,100),'recall_at_500':tie_aware_recall_at(s,y,500),
            'prevalence':float(y.mean()),'positive_pairs':int(y.sum()),'unlabeled_pairs':int((~y).sum())}


def experiment(data, seed, axis='miRNA', steps=200, pi_multiplier=1.20, k=10, folds=5):
    if axis not in ('miRNA','lncRNA'):
        raise ValueError('axis must be miRNA or lncRNA')
    # Orient query = cold axis, target = known side.
    if axis=='miRNA':
        ids_q, ids_t = data['mir_ids'],data['lnc_ids']
        Xq,Xt=data['Xm'],data['Xl']
        r,c=data['positive_mir'],data['positive_lnc']
    else:
        ids_q, ids_t = data['lnc_ids'],data['mir_ids']
        Xq,Xt=data['Xl'],data['Xm']
        r,c=data['positive_lnc'],data['positive_mir']
    nq,nt=len(ids_q),len(ids_t)
    train_idx,val_idx,test_idx=make_entity_split(nq,seed,axis)
    # Training-only adjacency; no validation or test positive is copied into A.
    trainflag=np.zeros(nq,bool);trainflag[train_idx]=True
    A=np.zeros((nq,nt),np.uint8)
    mask=trainflag[r]
    A[r[mask],c[mask]]=1
    assert A[val_idx].sum()==0 and A[test_idx].sum()==0
    allowed=np.zeros((nq,nt),bool);allowed[train_idx]=True
    qvalid=np.isfinite(Xq).all(1);tvalid=np.isfinite(Xt).all(1)
    if not qvalid.all() or not tvalid.all():
        raise ValueError('All source partner sequences must be valid')
    # ONLY cold-validation entities are labeled for scoring. Reserved test is not scored.
    val_labels=np.zeros((len(val_idx),nt),dtype=bool)
    pos_in_val=np.isin(r,val_idx)
    inv=np.full(nq,-1,int); inv[val_idx]=np.arange(len(val_idx))
    val_labels[inv[r[pos_in_val]],c[pos_in_val]]=True
    prep=prepare_training(A,Xq,Xt,qvalid,tvalid,train_idx,allowed,
                          n_folds=folds,k=k,seed=seed)
    cold=cold_store(prep,A,qvalid,train_idx,val_idx)
    tr=prep['pool']; rho=tr.annotation_rate
    pi=rho*pi_multiplier
    if not (rho <= pi < 1):raise ValueError('Invalid assumed pi; change predeclared multiplier')
    budget=TrainBudget(steps=int(steps), seed=int(seed), hidden=64, n_pos_batch=32, rho_batch=4)
    sched=make_schedule(tr,budget)
    qv,tv=np.meshgrid(val_idx,np.arange(nt), indexing='ij')
    qv=qv.ravel();tv=tv.ravel()
    def eval_model(m):
        # All validation logits in chunks; never aggregate test scores.
        s=np.empty(len(qv))
        for start in range(0,len(qv),8192):
            e=min(len(qv),start+8192)
            s[start:e]=m.forward(cold.gather(qv[start:e],tv[start:e]))
        return s.reshape(len(val_idx),nt)
    pop=cold.POP[val_idx]
    sim=cold.ST[val_idx]
    rows=[]
    for name,s in [('degree',pop),('sequence_transfer',sim),('fixed_half_fusion',0.5*pop+0.5*sim)]:
        rows.append({'arm':name,**report_metrics(s,val_labels)})
    initial=None
    for arm in ARMS:
        model=PairMLP(prep['store'].dim,hidden=budget.hidden,seed=budget.seed)
        if initial is None:initial=model.fingerprint()
        elif model.fingerprint()!=initial:raise AssertionError('Initial weights not matched')
        loss=make_objective(arm,rho,pi)
        result=train(model,loss,prep['store'],tr,sched,budget)
        rows.append({'arm':arm,**report_metrics(eval_model(model),val_labels),
                     'clipped_steps':result['clipped_steps']})
    meta={'seed':seed,'axis':axis,'train_nodes':len(train_idx),'validation_nodes':len(val_idx),
          'reserved_test_nodes':len(test_idx),'train_positives':tr.n_pos,'train_unlabeled':tr.n_unl,
          'rho_train':rho,'assumed_pi':pi,'pi_multiplier':pi_multiplier,
          'steps_per_arm':budget.steps,'k':k,'folds':folds,
          'init_fingerprint':initial,'schedule_fingerprint':sched.sha(),
          'test_scores_computed':False,'historical_spmlmi_test_used':False,
          'claim':'Exploratory annotation recovery on a NEW entity-cold validation split; U is NOT verified negative.'}
    return rows,meta


def synthetic_self_test():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        mi=[f'M{i:03d}' for i in range(32)]
        ln=[f'L{i:03d}' for i in range(28)]
        rng=np.random.default_rng(1321)
        xs=[]
        for typ,ids in [('miRNA',mi),('lncRNA',ln)]:
            for rna_id in ids:
                x=rng.dirichlet(np.ones(64))
                xs.append([typ,rna_id,100,'synthetic',*x, np.log1p(100)])
        hdr=['rna_type','rna_id','length','sequence_sha256']+['kmer_'+''.join(k) for k in __import__('itertools').product('ACGU',repeat=3)]+['log1p_length']
        with (d/'sequence_3mer_features.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(hdr);w.writerows(xs)
        pos=[]
        for m in mi:
            for l in ln:
                if rng.random()<.11:pos.append([m,l,'recorded_positive','synthetic','synthetic'])
        with (d/'published_positive_pairs.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['mirna_id','lncrna_id','label_status','source_database','source_repo_sha']);w.writerows(pos)
        (d/'dataset_manifest.json').write_text(json.dumps({'matched_unique_positive_pairs':len(pos),
          'positive_pair_coverage_with_sequences':1.0,'label_definition':'Source label 1 = recorded positive. Source label 0 discarded; NOT a verified biological negative.',
          'feature_rows_mirna':len(mi),'feature_rows_lncrna':len(ln)}))
        data=load_tec(d)
        for axis in ('miRNA','lncRNA'):
            rows,meta=experiment(data,42,axis,steps=3,k=3,folds=3)
            assert len(rows)==7 and meta['test_scores_computed'] is False
            assert meta['train_positives']>0 and meta['train_unlabeled']>0
            assert all(np.isfinite(row['proxy_ap']) for row in rows)
            assert rows[0]['within_warm_auc'] == .5
            assert rows[0]['arm']=='degree' and rows[-1]['arm']=='corrected_pi'
            assert meta['init_fingerprint'] and meta['schedule_fingerprint']
            print('PASS synthetic',axis, 'P',meta['train_positives'], 'valP',rows[0]['positive_pairs'])
        # Perturb ALL reserved-test positive partner assignments; validation and
        # training must be bitwise unaffected because test entities are isolated.
        base_rows,_=experiment(data,42,'miRNA',steps=3,k=3,folds=3)
        copy_data=dict(data)
        r=data['positive_mir'].copy(); c=data['positive_lnc'].copy()
        _, _, te_m=make_entity_split(len(mi),42,'miRNA')
        held=np.isin(r,te_m)
        assert held.any()
        c[held]=(c[held]+7)%len(ln)
        copy_data['positive_lnc']=c
        changed_rows,_=experiment(copy_data,42,'miRNA',steps=3,k=3,folds=3)
        for old,new in zip(base_rows,changed_rows):
            for key in ('proxy_ap','proxy_auroc','within_warm_auc'):
                assert old[key]==new[key],f'reserved test label leakage in {key}'
        print('PASS reserved-test positive label scrambling leaves validation scores unchanged')
        tr,va,te=make_entity_split(50,42,'miRNA')
        assert not np.intersect1d(tr,va).size and not np.intersect1d(tr,te).size and not np.intersect1d(va,te).size
        # Tie-aware recall: 1 positive and 1 U tied, top-1 expected recovery .5.
        assert abs(tie_aware_recall_at(np.array([0.,0.]),np.array([1,0]),1)-0.5)<1e-10
    print('PASS: fresh cold entity split, isolation, source schema, matched training, baselines, metrics')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',default='results/tec_lncmir_positive_only')
    p.add_argument('--axis',choices=('miRNA','lncRNA','both'),default='miRNA')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--pi-multiplier',type=float,default=1.20)
    p.add_argument('--out-dir',default='results/tec_pu_cold_pilot')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        synthetic_self_test();return
    if args.steps <1:raise ValueError('--steps must be positive')
    data=load_tec(args.data_dir)
    output=Path(args.out_dir)
    if output.exists():
        raise FileExistsError(f'Output directory already exists: {output}. Use a NEW --out-dir to avoid overwriting frozen validation.')
    results=[];summary=[]
    for axis in (('miRNA','lncRNA') if args.axis=='both' else (args.axis,)):
        rows,meta=experiment(data,args.seed,axis,args.steps,args.pi_multiplier)
        summary.append(meta)
        for row in rows:
            results.append({'seed':args.seed,'axis':axis,**row})
            print(f'{axis:7s} {row["arm"]:18s} AP={row["proxy_ap"]:.5f} '
                  f'AUROC={row["proxy_auroc"]:.5f} WithinWarm={row["within_warm_auc"]:.5f}')
    output.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(results).to_csv(output/'validation_metrics.csv',index=False)
    (output/'protocol.json').write_text(json.dumps({'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'source_feature_sha256':data['file_sha256'], 'per_axis':summary,
        'note':'NEW validation only, RESERVED NEW TEST not scored. No source-published artificial negatives used.'},indent=2),encoding='utf8')
    print('Saved:',output.resolve())

if __name__=='__main__':
    main()
