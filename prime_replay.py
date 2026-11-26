"""Independent full-corpus STaRK-Prime replay. Run with --data and --out.
The calibration split is split again by query ID before any model fitting.
"""
import argparse, ast, csv, hashlib, json, math, platform, re, sqlite3, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P = ('reuse','fusion','graph_first','adaptive')
C = (0,32,64,128)
PRICE = (0, .0025, .005, .01, .02, .04)
K = 10
now = time.perf_counter_ns

def strings(x):
    if isinstance(x,str): yield x
    elif isinstance(x,dict):
        for k,v in x.items():
            if k not in ('source','_id','id'): yield from strings(v)
    elif isinstance(x,list):
        for v in x: yield from strings(v)

def prepare(path,out):
    graph=path/'corpus'/'prime'
    records=(json.loads(line) for f in sorted((graph/'nodes').glob('*.jsonl')) for line in f.open(encoding='utf-8'))
    docs=['']*129375
    seen=set()
    for r in records:
        i=r['node_id']; assert r['is_candidate'] and i not in seen
        seen.add(i); docs[i]=' '.join(strings(r['attributes']))
    assert len(seen)==len(docs)
    vec=CountVectorizer(dtype=np.float32,stop_words='english', token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b')
    counts=vec.fit_transform(docs).tocsr(); n=counts.shape[0]
    lengths=np.ravel(counts.sum(axis=1)); mean_dl=lengths.mean()
    freq=np.bincount(counts.indices,minlength=counts.shape[1])
    idf=np.log1p((n-freq+.5)/(freq+.5))
    norm=np.repeat(1.2*(.25+.75*lengths/mean_dl),np.diff(counts.indptr))
    counts.data=(idf[counts.indices]*2.2*counts.data/(counts.data+norm)).astype(np.float32)
    index=counts.tocsc()
    a=[];b=[]
    for f in sorted((graph/'edges').glob('*.tsv')):
        edge=pd.read_csv(f,sep='\t',dtype=np.int32)
        a.append(edge.source_id.values); b.append(edge.target_id.values)
    u,v=np.concatenate(a),np.concatenate(b); assert len(u)==8100498
    adj=coo_matrix((np.ones(2*len(u),dtype=np.bool_),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
    db=sqlite3.connect(out/'prime-neighbors.sqlite')
    db.execute('DROP TABLE IF EXISTS adj')
    db.execute('CREATE TABLE adj(id INTEGER PRIMARY KEY, neighbors BLOB NOT NULL)')
    db.executemany('INSERT INTO adj VALUES (?,?)',((i,adj.indices[adj.indptr[i]:adj.indptr[i+1]].astype('<i4').tobytes()) for i in range(n)))
    db.commit()
    return vec,index,np.diff(adj.indptr),db

def probe(q,vec,index):
    ts=vec.transform([q]).indices
    score=np.zeros(index.shape[0],dtype=np.float32)
    for t in ts:
        l,r=index.indptr[t:t+2];score[index.indices[l:r]]+=index.data[l:r]
    nz=np.flatnonzero(score>0)
    if len(nz)>50:
        threshold=np.partition(score[nz],-50)[-50]
        nz=nz[score[nz]>=threshold]
    rank=nz[np.lexsort((nz,-score[nz]))][:50]
    return score,rank

def features(rank,score,degree):
    if not len(rank):return [0.]*5
    a=score[rank]; top=float(a[0]); s=rank[:4]
    return [math.log1p(top),float((top-a[min(len(a)-1,1)])/(top+1e-9)),float(a[:10].mean()/(top+1e-9)),math.log1p(float(degree[s].mean())), math.log1p(float(degree[s].max()))]

def expand(db,score,seeds,p):
    if p==0:return Counter(),0
    counts=Counter(); visited=set(); frontier=list(seeds); edges=0
    for hop in range(2 if p==3 else 1):
        for i in frontier:
            if i in visited:continue
            visited.add(i)
            cap=min((0,8,16,16)[p],C[p]-edges)
            if not cap:break
            blob=db.execute('SELECT substr(neighbors,1,?) FROM adj WHERE id=?',(4*cap,int(i))).fetchone()[0]
            ns=np.frombuffer(blob,dtype='<i4')
            counts.update(map(int,ns));edges+=len(ns)
        if p==3 and hop==0:
            candidates=[j for j in counts if j not in visited and score[j]>0]
            frontier=sorted(candidates,key=lambda j:(-score[j],j))[:4]
            if not frontier:break
    return counts,edges

def merge(rank,score,hits,p):
    if p==0 or not hits:return list(map(int,rank[:10]))
    g=sorted(hits,key=lambda j:(-hits[j],-score[j],j))
    if p==2:
        candidates=sorted(hits,key=lambda j:(-score[j],-hits[j],j))
        return (candidates+[int(j) for j in rank if j not in hits])[:10]
    mixed=Counter({int(j):1/(60+r) for r,j in enumerate(rank,1)})
    for r,j in enumerate(g,1):mixed[j]+=1/(60+r)
    return sorted(mixed,key=lambda j:(-mixed[j],j))[:10]

def metrics(pred,truth):
    positions=[i for i,x in enumerate(pred,1) if x in truth]
    dcg=sum(1/math.log2(i+1) for i in positions)
    idcg=sum(1/math.log2(i+1) for i in range(1,min(10,len(truth))+1))
    return [1/positions[0] if positions else 0,dcg/idcg,float(bool(positions)),len(positions)/len(truth)]

def observe(qs,labels,ids,backend):
    vec,index,degree,db=backend; xs=[];ys=[];work=[]
    for i in ids:
        score,rank=probe(qs[i],vec,index);xs.append(features(rank,score,degree));m=[];e=[]
        for p in range(4):
            hits,edges=expand(db,score,rank[:4],p)
            m.append(metrics(merge(rank,score,hits,p),labels[i]));e.append(edges)
        ys.append(m);work.append(e)
    return np.array(xs),np.array(ys),np.array(work)

def pick(pred,edges,lam,allowed=(0,1,2,3)):
    allowed=np.array(allowed);return allowed[np.argmax((pred-lam*edges/100)[:,allowed],axis=1)]

def run(data,out):
    out.mkdir(parents=True,exist_ok=True)
    backend=prepare(data,out);vec,index,degree,db=backend
    qa=pd.read_csv(data/'prime_qa.csv')
    qs=dict(zip(qa.id,qa['query'])); labels={int(i):set(ast.literal_eval(a)) for i,a in zip(qa.id,qa.answer_ids)}
    load=lambda split: np.array([int(i) for i in (data/f'prime_{split}.index').read_text().split()])
    val,test=load('val'),load('test');assert not set(val)&set(test)
    # Fixed hash parity produces independent coefficient-fit and price-selection folds.
    fit=np.array([int(hashlib.sha256(str(i).encode()).hexdigest(),16)%2==0 for i in val])
    print('Index ready. Calibration:',len(val),'test:',len(test),flush=True)
    x,y,e=observe(qs,labels,val,backend)
    model=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(x[fit],y[fit,:,0])
    edge_model=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(x[fit],e[fit])
    vp=model.predict(x[~fit]); ve=np.clip(edge_model.predict(x[~fit]),0,C); iy=np.arange(len(vp))
    sweep=[]
    for lam in PRICE:
        chosen=pick(vp,ve,lam)
        mrr=y[~fit][iy,chosen,0].mean(); ed=e[~fit][iy,chosen].mean()
        sweep.append(dict(weight=lam,mrr10=mrr,edges=ed,objective=mrr-.01*ed/100))
    pd.DataFrame(sweep).to_csv(out/'validation_sweep.csv',index=False)
    lam=max(sweep,key=lambda row:row['objective'])['weight']
    np.savez(out/'calibration.npz',mean=model[0].mean_,scale=model[0].scale_,utility_coef=model[1].coef_,utility_intercept=model[1].intercept_,edge_coef=edge_model[1].coef_,edge_intercept=edge_model[1].intercept_)
    print('Chosen price',lam,flush=True)
    x,y,e=observe(qs,labels,test,backend); pred=model.predict(x); eh=np.clip(edge_model.predict(x),0,C);idx=np.arange(len(test))
    policy={p:np.full(len(test),k) for k,p in enumerate(P)}
    policy['two']=pick(pred,eh,lam,(0,1))
    for p in range(1,4):policy['omit_'+P[p]]=pick(pred,eh,lam,tuple(j for j in range(4) if j!=p))
    policy['four']=pick(pred,eh,lam)
    policy['oracle']=pick(y[:,:,0],e,.01)
    rows=[]
    with (out/'per_query.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['qid','policy','selected','rr10','ndcg10','hit10','recall10','edges'])
        for name,plans in policy.items():
            selected=y[idx,plans]; edges=e[idx,plans]
            for j,i in enumerate(test):writer.writerow([i,name,P[plans[j]],*selected[j],edges[j]])
            rows.append([name,*selected.mean(axis=0),edges.mean(),*np.bincount(plans,minlength=4)])
    pd.DataFrame(rows,columns=['policy','mrr10','ndcg10','hit10','recall10','edges',*P]).to_csv(out/'test_summary.csv',index=False)
    # Repeat actual selected-plan execution, with all stage clocks around the timed work.
    # Use an explicitly fixed official subset to distinguish profiling from test rankings.
    prof=load('test-0.1'); assert set(prof)<=set(test)
    timed=[];predicted={int(i):int(p) for i,p in zip(test,policy['four'])}
    for repeat in range(3):
        for i in np.random.default_rng(400+repeat).permutation(prof):
            t0=now();score,rank=probe(qs[i],vec,index);t1=now()
            seeds=list(rank[:4]);t2=now();f=features(rank,score,degree);t3=now()
            v=model.predict([f]);ee=np.clip(edge_model.predict([f]),0,C);p=int(pick(v,ee,lam)[0]);t4=now()
            hits,edge=expand(db,score,seeds,p);t5=now();merged=merge(rank,score,hits,p);t6=now()
            result=tuple(map(int,merged));t7=now();assert p==predicted[int(i)] and edge<=C[p]
            timed.append([i,repeat,P[p],edge,*((np.diff([t0,t1,t2,t3,t4,t5,t6,t7]))/1e6),(t7-t0)/1e6])
    tcols=['probe','seed','features','scoring','graph','merge','assemble','total']
    timings=pd.DataFrame(timed,columns=['qid','repeat','plan','edges',*tcols]);timings.to_csv(out/'timings.csv',index=False)
    timings.groupby('repeat')[tcols].mean().to_csv(out/'timing_means.csv')
    rng=np.random.default_rng(20261125); tests=[]
    for name in ('reuse','fusion','two'):
        j=policy[name];k=policy['four']
        for m,metric in enumerate(['rr10','ndcg10','hit10','recall10']):
            diff=y[idx,k,m]-y[idx,j,m]; observed=diff.mean()
            boot=[];extreme=0
            for _ in range(40):
                boot.extend(diff[rng.integers(len(test),size=(250,len(test)))].mean(axis=1))
                null=(diff*(rng.integers(2,size=(250,len(test)),dtype=np.int8)*2-1)).mean(axis=1)
                extreme+=np.count_nonzero(np.abs(null)>=abs(observed)-1e-12)
            lo,hi=np.quantile(boot,[.025,.975]);tests.append(dict(baseline=name,metric=metric,delta=observed,lo=lo,hi=hi,p=(extreme+1)/10001))
    prev=0
    for order,row in enumerate(sorted(tests,key=lambda r:r['p'])):
        prev=max(prev,min(1,(len(tests)-order)*row['p']));row['holm_p']=prev
    pd.DataFrame(tests).to_csv(out/'paired_tests.csv',index=False)
    meta=dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=np.__version__,scipy=scipy.__version__,cpu=platform.processor(),platform=platform.platform(),validation=len(val),fit=int(fit.sum()),tune=int((~fit).sum()),test=len(test),profile=len(prof),price=lam,hardware_timing='warm, sequential, three passes')
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args();run(opts.data,opts.out)
