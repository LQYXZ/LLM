# eval_author_paper.py (fast-hnsw-logged)
import os
import time
import numpy as np
from collections import defaultdict

BASE_DIR = "."
AUTHOR2PAPER_PATH = os.path.join(BASE_DIR, "raw", "AMiner-Author2Paper.txt")

AUTHOR_IDS_PATH = os.path.join(BASE_DIR, "author_ids_filtered.npy")
AUTHOR_EMB_PATH = os.path.join(BASE_DIR, "author_fused_emb.npy")

PAPER_IDS_PATH = os.path.join(BASE_DIR, "paper_ids.npy")
PAPER_EMB_PATH = os.path.join(BASE_DIR, "paper_fused_emb.npy")

TOPK = 10
MAX_EVAL = None          # 先小跑 2 万个作者；确认速度后改 None 跑全量
BATCH_AUTHORS = 256
CANDIDATE_SCOPE = "test_only"   # 只用测试集论文做候选（强烈建议）
USE_FAISS = True
FAISS_BACKEND = "hnsw"          # 统一用 HNSW（无需训练），建索引更稳
USE_GPU = False                 # HNSW 建议走 CPU
HNSW_M = 32
HNSW_EFSEARCH = 128

def log(msg):
    print(msg, flush=True)

def load_author2papers(path):
    a2p = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            paper_id = parts[1]
            author_id = parts[2]
            a2p[str(author_id)].append(str(paper_id))
    return a2p

def leave_one_out_split(a2p):
    train_pairs, test_pairs = [], []
    for aid, papers in a2p.items():
        if len(papers) < 2:
            for p in papers:
                train_pairs.append((aid, p))
        else:
            test_pairs.append((aid, papers[-1]))
            for p in papers[:-1]:
                train_pairs.append((aid, p))
    return train_pairs, test_pairs

def l2norm_inplace(x, eps=1e-8):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    x /= n
    return x

def build_faiss_index_hnsw(P, d, M=32, efSearch=128):
    import faiss
    log(f"   [FAISS] 构建 HNSW 索引: d={d}, M={M}, efSearch={efSearch}")
    t0 = time.time()
    index = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = efSearch
    # 为了能看到进度，分块 add
    bs = 200000
    n = P.shape[0]
    for s in range(0, n, bs):
        e = min(s + bs, n)
        index.add(P[s:e])
        log(f"     已加入候选向量: {e}/{n}")
    log(f"   [FAISS] HNSW 索引完成，用时 {time.time()-t0:.1f}s")
    def _search(A, k):
        return index.search(A, k)
    return index, _search

def main():
    log("=== eval_author_paper.py / fast-hnsw-logged ===")
    # 1) 关系
    log("1) 读取作者-论文关系 ...")
    if not os.path.exists(AUTHOR2PAPER_PATH):
        raise FileNotFoundError(AUTHOR2PAPER_PATH)
    a2p = load_author2papers(AUTHOR2PAPER_PATH)
    train_pairs, test_pairs = leave_one_out_split(a2p)
    log(f"   train pairs: {len(train_pairs)}, test pairs: {len(test_pairs)}")
    if len(test_pairs) == 0:
        log("   没有测试样本，结束。"); return

    # 2) 论文向量
    log("2) 读取论文融合向量 ...")
    if not (os.path.exists(PAPER_IDS_PATH) and os.path.exists(PAPER_EMB_PATH)):
        raise FileNotFoundError("缺少 paper_ids.npy 或 paper_fused_emb.npy")
    paper_ids = np.load(PAPER_IDS_PATH, allow_pickle=True)
    paper_embs = np.load(PAPER_EMB_PATH).astype(np.float32)
    log(f"   论文数: {len(paper_ids)}, 论文向量形状: {paper_embs.shape}")
    d = paper_embs.shape[1]
    pid2idx_all = {str(pid): i for i, pid in enumerate(paper_ids)}

    # 候选集
    if CANDIDATE_SCOPE == "test_only":
        test_pids = {p for _, p in test_pairs}
        cand_idxs = [pid2idx_all[p] for p in test_pids if p in pid2idx_all]
        cand_idxs = np.array(cand_idxs, dtype=np.int64)
        if len(cand_idxs) == 0:
            log("   测试集论文在 paper_ids 中一个都没匹配到。"); return
        P = paper_embs[cand_idxs].copy()
        cand_pid_list = [str(paper_ids[i]) for i in cand_idxs]
        log(f"   候选论文数(仅测试集): {len(cand_pid_list)}")
    else:
        P = paper_embs.copy()
        cand_pid_list = [str(pid) for pid in paper_ids]
        log(f"   候选论文数(全部): {len(cand_pid_list)}")

    # 论文向量一次性归一化
    t0 = time.time()
    l2norm_inplace(P)
    log(f"   候选论文向量 L2 归一化完成，用时 {time.time()-t0:.1f}s")

    # 3) 作者向量
    log("3) 读取作者融合向量 ...")
    if not (os.path.exists(AUTHOR_IDS_PATH) and os.path.exists(AUTHOR_EMB_PATH)):
        raise FileNotFoundError("缺少 author_ids_filtered.npy 或 author_fused_emb.npy")
    author_ids = np.load(AUTHOR_IDS_PATH, allow_pickle=True)
    author_embs = np.load(AUTHOR_EMB_PATH).astype(np.float32)
    log(f"   作者数: {len(author_ids)}, 作者向量形状: {author_embs.shape}")
    if author_embs.shape[1] != d:
        raise ValueError(f"维度不一致：作者 {author_embs.shape[1]} vs 论文 {d}")
    aid2idx = {str(a): i for i, a in enumerate(author_ids)}

    # 需要评估的作者
    eval_authors, eval_true_pids = [], []
    for aid, true_pid in test_pairs:
        if aid in aid2idx and true_pid in pid2idx_all:
            eval_authors.append(aid)
            eval_true_pids.append(true_pid)
            if MAX_EVAL is not None and len(eval_authors) >= MAX_EVAL:
                break
    if len(eval_authors) == 0:
        log("   没有可评估样本（作者或论文缺向量）。"); return
    log(f"   评估作者数：{len(eval_authors)}")

    # 4) 建索引 & 检索
    log("4) 计算 Hit@{} ...".format(TOPK))

    search_with_faiss = False
    faiss_search = None
    if USE_FAISS:
        try:
            import faiss  # noqa
            # 用 HNSW（无需训练）
            _, faiss_search = build_faiss_index_hnsw(P, d, M=HNSW_M, efSearch=HNSW_EFSEARCH)
            search_with_faiss = True
            log("   [FAISS] 已启用 HNSW 检索")
        except Exception as e:
            log(f"   [FAISS] 初始化失败，退回 NumPy。原因: {e}")

    hits = 0
    total = 0

    def fetch_author_batch(aids):
        A = author_embs[[aid2idx[a] for a in aids]].copy()
        l2norm_inplace(A)
        return A

    for start in range(0, len(eval_authors), BATCH_AUTHORS):
        end = min(start + BATCH_AUTHORS, len(eval_authors))
        batch_aids = eval_authors[start:end]
        batch_true = eval_true_pids[start:end]
        A = fetch_author_batch(batch_aids)  # [B, d]

        if search_with_faiss:
            D, I = faiss_search(A, TOPK)  # I: [B, K]
            topk_pid_batch = [[cand_pid_list[i] for i in row] for row in I]
        else:
            # NumPy 退路：A @ P^T + argpartition
            scores = A @ P.T
            part = np.argpartition(scores, -TOPK, axis=1)[:, -TOPK:]
            row = np.arange(scores.shape[0])[:, None]
            order = np.argsort(scores[row, part], axis=1)[:, ::-1]
            idxs = part[row, order]
            topk_pid_batch = [[cand_pid_list[i] for i in row_idx] for row_idx in idxs]

        for tp, pred in zip(batch_true, topk_pid_batch):
            if tp in pred:
                hits += 1
            total += 1

        if start == 0 or (start // BATCH_AUTHORS) % 20 == 0:
            log(f"   进度 {end}/{len(eval_authors)} ，当前命中 {hits}/{total} = {hits/total:.4f}")

    if total == 0:
        log("没有可以评估的样本。")
    else:
        log(f"Hit@{TOPK} = {hits/total:.4f} ({hits}/{total})")

if __name__ == "__main__":
    main()
