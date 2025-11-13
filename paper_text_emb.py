
import json
import re
import numpy as np

PAPER_JSON_PATH = "./raw/Aminer-Paper.json"
OUT_IDS_PATH = "paper_ids.npy"
OUT_TXT_EMB_PATH = "paper_text_emb.npy"

TEXT_DIM = 128  # 保持和作者最后用的维度一致，这样好融合

def simple_tokenize(text: str):
    # 跟之前作者那段思路一样，简单切词
    return re.findall(r"[A-Za-z0-9]+", text.lower())

def hash_vectorize(tokens, dim=128):
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokens:
        # 简单hash就行，跟作者那段一脉相承
        h = hash(tok) % dim
        vec[h] += 1.0
    # 可以顺手做一下归一化
    if vec.sum() > 0:
        vec = vec / np.linalg.norm(vec)
    return vec

def main():
    paper_ids = []
    paper_embs = []

    with open(PAPER_JSON_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue

            pid = j.get("id") or j.get("paper_id") or j.get("index")
            if pid is None:
                continue
            pid = str(pid)

            title = j.get("title") or j.get("Title") or ""
            abstract = j.get("abstract") or j.get("Abstract") or ""
            text = (title + " " + abstract).strip()
            tokens = simple_tokenize(text)
            emb = hash_vectorize(tokens, dim=TEXT_DIM)

            paper_ids.append(pid)
            paper_embs.append(emb)

    paper_embs = np.stack(paper_embs, axis=0)
    np.save(OUT_IDS_PATH, np.array(paper_ids, dtype=object))
    np.save(OUT_TXT_EMB_PATH, paper_embs)
    print("saved", OUT_IDS_PATH, OUT_TXT_EMB_PATH, paper_embs.shape)

if __name__ == "__main__":
    main()
