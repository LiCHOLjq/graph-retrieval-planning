"""Download pinned inputs; compare their SHA-256 digests with input_sha256.json."""
import argparse,concurrent.futures,hashlib,json,urllib.request
from pathlib import Path
GRAPH='50adc42e7b92e791d333998b86ad9be2beadf771'
QA='88269e23e90587f99476c5dd74e235a0877e69be'
def urls(base):
    items={}
    for d in ['mag','amazon','prime']:
        for name,suffix in [(f'{d}_qa.csv','stark_qa/stark_qa.csv'),(f'{d}_test.index','split/test.index')]:
            items[name]=f'{base}/datasets/snap-stanford/stark/resolve/{QA}/qa/{d}/{suffix}'
    for d in ['val','test-0.1']:
        items['prime_'+d+'.index']=f'{base}/datasets/snap-stanford/stark/resolve/{QA}/qa/prime/split/{d}.index'
    fs=['DATA_FORMAT.txt','candidate_ids.txt','schema.json']+[f'nodes/{i:04}.jsonl' for i in range(13)]+[f'edges/{i:02}.tsv' for i in range(18)]
    for f in fs:
        key='corpus/prime/'+f
        items[key]=f'{base}/datasets/yuyangbai/DKGI-STaRK-Graphs/resolve/{GRAPH}/{key}'
    return items
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--base',default='https://huggingface.co');a=p.parse_args()
    manifest=json.loads(Path(__file__).with_name('input_sha256.json').read_text())
    def download(item):
        name,url=item;path=a.data/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==manifest[name]:return
        with urllib.request.urlopen(url+'?download=true',timeout=120) as stream:raw=stream.read()
        if hashlib.sha256(raw).hexdigest()!=manifest[name]:raise RuntimeError('Hash mismatch: '+name)
        path.write_bytes(raw)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(download,urls(a.base.rstrip('/')).items()))
if __name__=='__main__':main()
