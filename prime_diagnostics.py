"""Audit fitted plan scores and the matched four-plan oracle; export counterfactual rankings."""
import argparse,ast,csv,gzip,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from prime_replay import prepare,probe,features,expand,merge,pick,P,C
import hashlib

def run(data,out,cache):
    cache.mkdir(parents=True,exist_ok=True);v,index,deg,db=prepare(data,cache)
    cal=np.load(out/'calibration.npz'); lam=json.loads((out/'run.json').read_text())['price']
    qa=pd.read_csv(data/'prime_qa.csv'); qs=dict(zip(qa.id,qa['query'])); ys={i:set(ast.literal_eval(a)) for i,a in zip(qa.id,qa.answer_ids)}
    allrows=[];summary={};gates=[];pre={}
    with gzip.open(out/'counterfactual_rankings.csv.gz','wt',newline='',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['split','qid','plan','ranked_ids','rr10','edges','predicted_rr10','predicted_edges'])
        for split in ['val','test']:
            ids=list(map(int,(data/f'prime_{split}.index').read_text().split()))
            features_all=[];actual=[];costs=[]
            for i in ids:
                s,r=probe(qs[i],v,index);z=(features(r,s,deg)-cal['mean'])/cal['scale'];features_all.append(z)
                u=cal['utility_coef']@z+cal['utility_intercept'];e=np.clip(cal['edge_coef']@z+cal['edge_intercept'],0,C)
                ret=[];counts=[]
                for p in range(4):
                    h,work=expand(db,s,r[:4],p);rank=merge(r,s,h,p);rr=next((1/j for j,x in enumerate(rank,1) if x in ys[i]),0.)
                    ret.append(rr);counts.append(work);wr.writerow([split,i,P[p],' '.join(map(str,rank)),rr,work,u[p],e[p]])
                actual.append(ret);costs.append(counts)
            z=np.array(features_all);y=np.array(actual);cost=np.array(costs)
            u=z@cal['utility_coef'].T+cal['utility_intercept'];e=np.clip(z@cal['edge_coef'].T+cal['edge_intercept'],0,C)
            target=y-lam*cost/100;scores=u-lam*e/100; j=scores.argmax(axis=1);k=target.argmax(axis=1);idx=np.arange(len(ids))
            eps=np.abs(target-scores).max(axis=1);reg=target[idx,k]-target[idx,j]
            assert (reg<=2*eps+1e-10).all()
            summary[split]=dict(evaluator_price=lam,mean_rr_mae=float(np.abs(y-u).mean()),mean_score_mae=float(np.abs(target-scores).mean()),max_empirical_score_error=float(eps.max()),mean_query_max_error=float(eps.mean()),mean_regret=float(reg.mean()),oracle_mrr10=float(y[idx,k].mean()),oracle_edges=float(cost[idx,k].mean()),edge_cap_violations=int((cost>np.asarray(C)).sum()),n_counterfactuals=len(ids)*4)
            if split=='val':
                fit=np.array([int(hashlib.sha256(str(i).encode()).hexdigest(),16)%2==0 for i in ids])
                for p in range(1,4):
                    model=LogisticRegression(C=1,max_iter=500).fit(z[fit],(target[fit,p]>target[fit,0]).astype(int));gates.append(model)
                probabilities=np.column_stack([np.zeros(len(ids))]+[m.predict_proba(z)[:,1]-.5 for m in gates])
                candidates=[0,.01,.03,.1]; vals=[]
                for beta in candidates:
                    a=(scores+beta*probabilities).argmax(axis=1)
                    vals.append((y[idx,a]-.01*cost[idx,a]/100)[~fit].mean())
                strength=candidates[int(np.argmax(vals))];pre=dict(validation_weights=candidates,validation_objectives=vals,selected_logit_weight=strength,coefs=[m.coef_.tolist() for m in gates],intercepts=[m.intercept_.tolist() for m in gates])
            probabilities=np.column_stack([np.zeros(len(ids))]+[m.predict_proba(z)[:,1]-.5 for m in gates])
            a=(scores+strength*probabilities).argmax(axis=1)
            pre[split+'_hybrid_mrr10']=y[idx,a].mean();pre[split+'_hybrid_edges']=cost[idx,a].mean()
            if split=='test':
                for i,pi,oi,ri,ei in zip(ids,j,k,reg,eps):allrows.append([i,P[pi],P[oi],ri,ei])
    summary['logistic_extension']=pre
    (out/'diagnostics.json').write_text(json.dumps(summary,indent=2))
    pd.DataFrame(allrows,columns=['qid','chosen','matched_oracle','score_regret','observed_max_score_error']).to_csv(out/'regret.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['data','out','cache']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.data,a.out,a.cache)
