#!/usr/bin/env python
"""Cache SigLIP-2 text embeddings of every instruction and subgoal text (the goal space).

  python -m rlfinetune.data.text --stores <root>/sim/libero_* --labels data/labels \
      --model google/siglip2-so400m-patch16-256 --cache <root>/siglip_cache/text_cache.npz

Texts: each store's instructions.json and, with --labels, the subgoal texts of the label files
(instruction, subgoal text, done_when). Each distinct text (stripped, case kept) is embedded once by
the frozen SigLIP-2 text tower (pooled output, not normalised, fp16). Incremental: texts already
in the cache are kept.
Cache layout (np.load, no pickle): emb (N, 1152) fp16, text_utf8 (B,) uint8, text_off (N+1,) int64.
"""

import argparse
import glob
import json
import os

import numpy as np

MAX_LEN = 64  # tokens


def load_cache(path: str) -> tuple[list[str], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    b, off = z["text_utf8"].tobytes(), z["text_off"]
    return [b[off[i]:off[i + 1]].decode() for i in range(len(off) - 1)], z["emb"]


def save_cache(path: str, texts: list[str], emb: np.ndarray, model: str) -> None:
    enc = [t.encode() for t in texts]
    off = np.zeros(len(enc) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in enc])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, emb=emb.astype(np.float16), text_utf8=np.frombuffer(b"".join(enc), np.uint8),
             text_off=off, model=np.array(model))
    os.replace(tmp, path)


def collect(stores: list[str], labels: str) -> list[str]:
    texts: set[str] = set()
    for s in stores:
        p = os.path.join(s, "instructions.json")
        if os.path.exists(p):
            with open(p) as f:
                texts |= {str(t).strip() for t in json.load(f)}
    for p in sorted(glob.glob(os.path.join(labels, "*.jsonl"))) if labels else []:
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                texts.add(str(r.get("instruction") or "").strip())
                for sg in r.get("subgoals") or []:
                    if isinstance(sg, dict):
                        texts.add(str(sg.get("text") or "").strip())
                        texts.add(str(sg.get("done_when") or "").strip())
    texts.discard("")
    return sorted(texts)


def embed(texts: list[str], cache: str, model: str, batch: int = 256) -> None:
    import torch
    from transformers import AutoModel, AutoProcessor
    have, emb = load_cache(cache) if os.path.exists(cache) else ([], np.zeros((0, 1152), np.float16))
    todo = [t for t in texts if t not in set(have)]
    print(f"{len(texts)} texts, {len(have)} cached, {len(todo)} to embed", flush=True)
    if not todo:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = AutoModel.from_pretrained(model, dtype=torch.float16 if dev.type == "cuda"
                                  else torch.float32).to(dev).eval()
    proc = AutoProcessor.from_pretrained(model)
    new = np.zeros((len(todo), 1152), np.float16)
    with torch.no_grad():
        for b in range(0, len(todo), batch):
            t = proc(text=todo[b:b + batch], padding="max_length", max_length=MAX_LEN,
                     truncation=True, return_tensors="pt").to(dev)
            z = m.get_text_features(**t)
            z = z if hasattr(z, "float") else z.pooler_output
            new[b:b + batch] = z.float().cpu().numpy()
    assert np.isfinite(new).all(), "non-finite text embedding"
    save_cache(cache, have + todo, np.concatenate([emb, new]), os.path.basename(os.path.normpath(model)))
    print(f"{len(have) + len(todo)} texts in {cache}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--labels", default="", help="directory of <group>__<store>.jsonl subgoal labels")
    ap.add_argument("--model", required=True, help="SigLIP-2 so400m-patch16-256 (hub id or local dir)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    embed(collect(a.stores, a.labels), a.cache, a.model, a.batch)


if __name__ == "__main__":
    main()
