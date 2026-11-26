"""Dense-backbone sensitivity analysis on the official Prime validation and test queries.

Run after prime_replay.py. Its SQLite adjacency is the identical frozen graph.
Shared passage attributes, fixed 32-token documents, 64-token queries, mean-pooled
MiniLM embeddings and exact cosine search give the four plans one common probe.
"""
import argparse
import ast
import csv
import gzip
import hashlib
import json
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import tokenizers
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prime_replay import C, P, PRICE, expand, features, merge, metrics, pick, strings

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "model_quint8_avx2.onnx": ("onnx/model_quint8_avx2.onnx", "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}

def acquire_model(directory, base):
    directory.mkdir(exist_ok=True, parents=True)
    for name, (remote, digest) in MODEL_FILES.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            url = f"{base.rstrip('/')}/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}/{remote}"
            with urllib.request.urlopen(url, timeout=240) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected bytes for {name}")
            path.write_bytes(content)

def encode(texts, session, tokenizer, max_tokens):
    tokenizer.enable_truncation(max_length=max_tokens)
    output = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(texts), 96):
        batch = tokenizer.encode_batch(texts[start:start + 96])
        ids = np.array([item.ids for item in batch], dtype=np.int64)
        masks = np.array([item.attention_mask for item in batch], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": masks, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, {v.name: feed[v.name] for v in session.get_inputs()})[0]
        pooled = (hidden * masks[:, :, None]).sum(axis=1) / masks.sum(axis=1)[:, None]
        output[start:start + len(batch)] = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        if start % 9600 == 0:
            print("Encoded", start, "of", len(texts), flush=True)
    return output

def run(args):
    acquire_model(args.model_dir, args.base)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model_dir / "model_quint8_avx2.onnx"), options, providers=["CPUExecutionProvider"])
    tokenizer = tokenizers.Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    nodes = [""] * 129375
    for shard in sorted((args.data / "corpus" / "prime" / "nodes").glob("*.jsonl")):
        with shard.open(encoding="utf-8") as stream:
            for line in stream:
                node = json.loads(line)
                nodes[node["node_id"]] = " ".join(strings(node["attributes"]))[:4096]
    assert all(nodes)
    documents = encode(nodes, session, tokenizer, 32)
    qa = pd.read_csv(args.data / "prime_qa.csv").set_index("id")
    splits = {name: [int(i) for i in (args.data / f"prime_{name}.index").read_text().split()] for name in ["val", "test"]}
    ids = splits["val"] + splits["test"]
    assert len(set(ids)) == len(ids)
    queries = encode(qa.loc[ids, "query"].tolist(), session, tokenizer, 64)

    if not args.adjacency.is_file():
        raise FileNotFoundError("Run prime_replay.py and pass its prime-neighbors.sqlite")
    db = sqlite3.connect(args.adjacency)
    degree = np.array([row[0] for row in db.execute("SELECT length(neighbors)/4 FROM adj ORDER BY id")])
    assert len(degree) == len(documents)
    args.out.mkdir(parents=True, exist_ok=True)
    x, observed, work = [], [], []
    with gzip.open(args.out / "dense_rankings.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["qid", "split", "plan", "ranked_ids", "edges", "rr10", "ndcg10", "hit10", "recall10"])
        for start in range(0, len(ids), 32):
            cosine = queries[start:start + 32] @ documents.T
            for offset, score in enumerate(cosine):
                pos = start + offset
                qid = ids[pos]
                truth = set(ast.literal_eval(qa.at[qid, "answer_ids"]))
                threshold = np.partition(score, -50)[-50]
                eligible = np.flatnonzero((score >= threshold) & (score > 0))
                rank = eligible[np.lexsort((eligible, -score[eligible]))][:50]
                x.append(features(rank, score, degree))
                outcomes, counts = [], []
                for plan in range(4):
                    hits, edges = expand(db, score, rank[:4], plan)
                    ranking = merge(rank, score, hits, plan)
                    vals = metrics(ranking, truth)
                    outcomes.append(vals)
                    counts.append(edges)
                    writer.writerow([qid, "val" if pos < len(splits["val"]) else "test", P[plan], " ".join(map(str, ranking)), edges, *vals])
                observed.append(outcomes)
                work.append(counts)
    db.close()
    x, observed, work = np.array(x), np.array(observed), np.array(work)
    nv = len(splits["val"])
    fit = np.array([int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 2 == 0 for i in splits["val"]])
    train, tune = np.flatnonzero(fit), np.flatnonzero(~fit)
    test = np.arange(nv, len(ids))
    utility = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(x[train], observed[train, :, 0])
    edge_model = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(x[train], work[train])
    pred = utility.predict(x)
    edge_pred = np.clip(edge_model.predict(x), 0, C)
    sweep = []
    for lam in PRICE:
        chosen = pick(pred[tune], edge_pred[tune], lam)
        quality = observed[tune, chosen, 0].mean()
        edges = work[tune, chosen].mean()
        sweep.append({"weight": lam, "mrr10": quality, "edges": edges, "objective": quality - .01 * edges / 100})
    lam = max(sweep, key=lambda r: r["objective"])["weight"]
    policies = {name: np.full(len(test), p) for p, name in enumerate(P)}
    policies["two"] = pick(pred[test], edge_pred[test], lam, (0,1))
    policies["four"] = pick(pred[test], edge_pred[test], lam)
    results = {}
    for policy, chosen in policies.items():
        avg = observed[test, chosen].mean(axis=0)
        results[policy] = dict(zip(["mrr10", "ndcg10", "hit10", "recall10"], avg))
        results[policy].update(edges=work[test, chosen].mean(), choices=np.bincount(chosen, minlength=4).tolist())
    comparison = {}
    for baseline in ["reuse", "two"]:
        delta = observed[test, policies["four"], 0] - observed[test, policies[baseline], 0]
        rng = np.random.default_rng(20261125)
        boot = np.concatenate([delta[rng.integers(len(test), size=(250, len(test)))].mean(axis=1) for _ in range(40)])
        comparison[baseline] = {"delta_mrr10": float(delta.mean()), "percentile_95": np.quantile(boot, [.025, .975]).tolist()}
    meta = dict(model_revision=REVISION, onnxruntime=ort.__version__, tokenizers=tokenizers.__version__, corpus=len(nodes),
                test=len(test), fit=len(train), tune=len(tune), selected=lam, sweep=sweep, policies=results,
                paired_exploratory_rr10=comparison, pooling="mask-weighted mean, L2 normalization", limits={"document_tokens":32,"query_tokens":64,"document_characters":4096},
                normalization_mean=utility[0].mean_.tolist(), normalization_scale=utility[0].scale_.tolist(),
                utility_coefficients=utility[1].coef_.tolist(), utility_intercepts=utility[1].intercept_.tolist(),
                edge_coefficients=edge_model[1].coef_.tolist(), edge_intercepts=edge_model[1].intercept_.tolist())
    (args.out / "dense_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(results), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "out", "adjacency", "model-dir"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--base", default="https://huggingface.co")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
