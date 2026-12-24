import argparse, json
from .chunking import chunk_corpus
from .retrieve import Retriever
from .answer import answer
from .evaluate import evaluate

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def main():
    p = argparse.ArgumentParser(prog="raglab")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query"); q.add_argument("query")
    q.add_argument("--corpus", default="examples/corpus.jsonl"); q.add_argument("-k", type=int, default=5)
    e = sub.add_parser("eval")
    e.add_argument("--corpus", default="examples/corpus.jsonl")
    e.add_argument("--queries", default="examples/queries.jsonl")
    a = p.parse_args()
    chunks = chunk_corpus(load(a.corpus))
    r = Retriever(chunks)
    if a.cmd == "query":
        results = r.search(a.query, k=a.k)
        for res in results:
            print(res["score"], res["chunk"].chunk_id, res["features"])
        print(json.dumps(answer(a.query, results), indent=2))
    else:
        print(json.dumps(evaluate(r, load(a.queries)), indent=2))

if __name__ == "__main__":
    main()
