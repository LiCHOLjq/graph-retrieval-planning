"""Replay the fitted four-plan selector on a persistent Kuzu property graph.
Usage: python prime_graph_backend.py --data INPUT --out RESULTS --cache CACHE.
The graph is the undirected simple adjacency used by the reference replay.
"""
import argparse,csv,json,os
from pathlib import Path
import kuzu
import numpy as np
import pandas as pd
from prime_replay import prepare,features,probe,expand,merge,pick,P,C,now

class Neighborhood:
    def __init__(self,c):
        self.c=c
    def execute(self,sql,args):
        byte_limit,i=args
        res=self.c.execute('MATCH (a:Entity {id:$id})-[:LINK]->(b:Entity) RETURN b.id ORDER BY b.id LIMIT $lim',{'id':i,'lim':byte_limit//4})
        nbr=[row[0] for row in res]
        self.data=np.array(nbr,dtype='<i4').tobytes()
        return self
    def fetchone(self):return (self.data,)

def run(data,out,cache):
    cache.mkdir(parents=True,exist_ok=True)
    vec,index,degree,sqlite=prepare(data,cache)
    db=kuzu.Database(str(cache/'kuzu.db'),buffer_pool_size=512*1024**2,max_num_threads=1)
    con=kuzu.Connection(db)
    if not con.execute('CALL show_tables() RETURN name').has_next():
        con.execute('CREATE NODE TABLE Entity(id INT64, PRIMARY KEY(id))')
        con.execute('CREATE REL TABLE LINK(FROM Entity TO Entity)')
        nodes=cache/'nodes.csv';edge=cache/'links.csv'
        with nodes.open('w') as f:
            for i in range(len(degree)):print(i,file=f)
        with edge.open('w',newline='') as f:
            writer=csv.writer(f)
            for i,blob in sqlite.execute('SELECT id,neighbors FROM adj ORDER BY id'):
                writer.writerows((i,int(j)) for j in np.frombuffer(blob,dtype='<i4'))
        con.execute(f"COPY Entity FROM '{nodes.as_posix()}' (HEADER=false)")
        con.execute(f"COPY LINK FROM '{edge.as_posix()}' (HEADER=false)")
    graph=Neighborhood(con)
    qa=pd.read_csv(data/'prime_qa.csv');qs=dict(zip(qa.id,qa['query']))
    cal=np.load(out/'calibration.npz');lam=json.loads((out/'run.json').read_text())['price']
    test=list(map(int,(data/'prime_test.index').read_text().split()))
    prof=list(map(int,(data/'prime_test-0.1.index').read_text().split()))
    checked=[];timed=[]
    def one(i,check):
        t0=now();s,r=probe(qs[i],vec,index);t1=now();seeds=list(r[:4]);t2=now()
        x=features(r,s,degree);t3=now();z=(x-cal['mean'])/cal['scale']
        u=cal['utility_coef']@z+cal['utility_intercept'];e=np.clip(cal['edge_coef']@z+cal['edge_intercept'],0,C)
        p=int(pick(u[None,:],e[None,:],lam)[0]);t4=now();hits,edges=expand(graph,s,seeds,p);t5=now()
        ranked=merge(r,s,hits,p);t6=now();ids=tuple(map(int,ranked));t7=now()
        if check:
            h0,e0=expand(sqlite,s,seeds,p)
            assert (h0,e0)==(hits,edges) and tuple(merge(r,s,h0,p))==ids
            checked.append([i,P[p],edges,' '.join(map(str,ids))])
        return [i,P[p],edges,*(np.diff([t0,t1,t2,t3,t4,t5,t6,t7])/1e6),(t7-t0)/1e6]
    for i in test:one(i,True)
    verified=pd.DataFrame(checked,columns=['qid','plan','edges','ranked_ids'])
    primary=pd.read_csv(out/'per_query.csv'); lookup=primary[primary.policy=='four'].set_index('qid')
    assert list(lookup.loc[verified.qid,'selected'])==list(verified.plan)
    verified.to_csv(out/'kuzu_test_rankings.csv',index=False)
    for repeat in range(3):
        for i in np.random.default_rng(400+repeat).permutation(prof): timed.append([repeat,*one(int(i),False)])
    stages=['probe','seed','features','scoring','graph','merge','assemble','total']
    timings=pd.DataFrame(timed,columns=['repeat','qid','plan','edges',*stages])
    timings.to_csv(out/'kuzu_timings.csv',index=False);timings.groupby('repeat')[stages].mean().to_csv(out/'kuzu_timing_means.csv')
    print('Agreed',len(checked),'queries.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','out','cache']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.data,a.out,a.cache)
