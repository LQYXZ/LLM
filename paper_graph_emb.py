
import os
import json
import numpy as np
from collections import defaultdict

# 路径你按自己的项目来
BASE_DIR = "."
AUTHOR2PAPER_PATH = os.path.join(BASE_DIR, "raw", "AMiner-Author2Paper.txt")
PAPER_JSON_PATH = os.path.join(BASE_DIR, "raw", "Aminer-Paper.json")
AUTHOR_IDS_PATH = os.path.join(BASE_DIR, "author_ids_filtered.npy")
AUTHOR_EMB_PATH = os.path.join(BASE_DIR, "author_graph_emb_filtered.npy") 

OUT_PAPER_IDS = "paper_ids.npy"
OUT_PAPER_GRAPH_EMB = "paper_graph_emb.npy"


def load_author_graph_emb(author_ids_path, author_emb_path):
    author_ids = np.load(author_ids_path, allow_pickle=True)
    author_emb = np.load(author_emb_path)
    # 建一个 author_id -> idx 的映射，方便后面查
    id2idx = {str(aid): i for i, aid in enumerate(author_ids)}
    return id2idx, author_emb


def load_paper_author_map(a2p_path):
    """
    你的 AMiner-Author2Paper.txt 样子大概是：
    1   381617  1       1
    2   630546  3       1
    ...
    也就是：第2列是 paper_id，第3列是 author_id，其它列不用。
    我们就按这个来解析。
    """
    paper2authors = defaultdict(list)
    with open(a2p_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            paper_id = parts[1]
            author_id = parts[2]
            paper2authors[paper_id].append(author_id)
    return paper2authors


def load_all_paper_ids_from_json(json_path):
    """
    读 Aminer-Paper.json，把所有出现过的论文 id 拉出来。
    这样即使有些论文在 Author2Paper 里暂时没作者，我们也能给它占位。
    """
    paper_ids = []
    with open(json_path, "r", encoding="utf-8") as f:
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
            paper_ids.append(str(pid))
    return paper_ids


def main():
    # 1) 读作者图向量
    id2idx, author_emb = load_author_graph_emb(AUTHOR_IDS_PATH, AUTHOR_EMB_PATH)
    emb_dim = author_emb.shape[1]
    print(f"loaded author graph emb: {author_emb.shape}")

    # 2) 读论文-作者对应关系
    paper2authors = load_paper_author_map(AUTHOR2PAPER_PATH)
    print(f"loaded paper->authors pairs: {len(paper2authors)} papers")

    # 3) 读所有论文 id（从 json 里）
    all_paper_ids = load_all_paper_ids_from_json(PAPER_JSON_PATH)
    print(f"loaded paper ids from json: {len(all_paper_ids)}")

    paper_graph_embs = []
    final_paper_ids = []

    for pid in all_paper_ids:
        authors = paper2authors.get(pid, [])
        if not authors:
            # 没有作者，就给个零向量（或者你可以选择跳过）
            vec = np.zeros((emb_dim,), dtype=np.float32)
        else:
            vecs = []
            for aid in authors:
                aid = str(aid)
                if aid in id2idx:
                    vecs.append(author_emb[id2idx[aid]])
            if vecs:
                vec = np.mean(vecs, axis=0).astype(np.float32)
            else:
                # 有作者，但这些作者都不在你的 author_emb 里，那也只能零向量
                vec = np.zeros((emb_dim,), dtype=np.float32)
        final_paper_ids.append(pid)
        paper_graph_embs.append(vec)

    paper_graph_embs = np.stack(paper_graph_embs, axis=0)
    np.save(OUT_PAPER_IDS, np.array(final_paper_ids, dtype=object))
    np.save(OUT_PAPER_GRAPH_EMB, paper_graph_embs)

    print("saved:", OUT_PAPER_IDS, OUT_PAPER_GRAPH_EMB, paper_graph_embs.shape)


if __name__ == "__main__":
    main()
