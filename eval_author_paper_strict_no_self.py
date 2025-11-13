# eval_author_paper_strict_no_self.py
# 严格评估（优化版）：FAISS Top-R 召回 + 去本人作者重排 + 指标(MRR / NDCG@1/5/10 / Hit@1/5/10)

import os, time
import numpy as np
from collections import defaultdict

# =================== 路径与超参 ===================
BASE_DIR = "."
AUTHOR2PAPER_PATH = os.path.join(BASE_DIR, "raw", "AMiner-Author2Paper.txt")

# 查询（作者融合向量）
AUTHOR_IDS_FUSED_PATH = os.path.join(BASE_DIR, "author_ids_filtered.npy")
AUTHOR_FUSED_EMB_PATH = os.path.join(BASE_DIR, "author_fused_emb.npy")

# 构造论文图向量之和/计数（作者图向量，仅图）
AUTHOR_IDS_GRAPH_PATH = os.path.join(BASE_DIR, "author_ids_filtered.npy")
AUTHOR_GRAPH_EMB_PATH = os.path.join(BASE_DIR, "author_graph_emb_filtered.npy")

# 论文ID全集
PAPER_IDS_PATH = os.path.join(BASE_DIR, "paper_ids.npy")

# 检索与评估
TOPK = 10                 # 评估的 K
RERANK_CANDIDATES = 200   # 每位作者先召回 R 个候选再重排（200~500 推荐）
MAX_EVAL = None          # 先小跑；全量改 None
BATCH_AUTHORS = 256       # 作者批大小（检索阶段）；重排阶段逐作者做
CANDIDATE_SCOPE = "test_only"  # "test_only" 或 "all"
USE_FAISS = True          # 有 faiss 时启用；失败自动退回 NumPy
FAISS_BACKEND = "flat"    # "flat" 精确足够快（在 61 万候选上）
INDEX_PATH = None         # 可选：保存/加载索引文件路径（仅 flat 有意义，如 "m_base_testonly_ip.faiss"）
LOG_EVERY_BATCH = 20
# ==================================================

def log(msg): print(msg, flush=True)

def load_author2papers(path):
    a2p, p2a = defaultdict(list), defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3: continue
            pid, aid = parts[1], parts[2]
            aid, pid = str(aid), str(pid)
            a2p[aid].append(pid)
            p2a[pid].append(aid)
    return a2p, p2a

def leave_one_out_split(a2p):
    train_pairs, test_pairs = [], []
    for aid, papers in a2p.items():
        if len(papers) < 2:
            for p in papers: train_pairs.append((aid, p))
        else:
            test_pairs.append((aid, papers[-1]))
            for p in papers[:-1]: train_pairs.append((aid, p))
    return train_pairs, test_pairs

def l2norm_rows(x, eps=1e-9):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

def build_faiss_index_flat(M_base, d):
    import faiss
    if INDEX_PATH and os.path.exists(INDEX_PATH):
        idx = faiss.read_index(INDEX_PATH)
        return idx
    idx = faiss.IndexFlatIP(d)
    idx.add(M_base.astype(np.float32))
    if INDEX_PATH:
        faiss.write_index(idx, INDEX_PATH)
    return idx

def recall_top_r_faiss(index, queries, R):
    D, I = index.search(queries.astype(np.float32), R)  # [B, R]
    return D, I

def recall_top_r_numpy(queries, M_base, R):
    scores = queries @ M_base.T       # [B, N_cand]
    part = np.argpartition(scores, -R, axis=1)[:, -R:]
    row = np.arange(scores.shape[0])[:, None]
    order = np.argsort(scores[row, part], axis=1)[:, ::-1]
    idxs = part[row, order]           # [B, R]
    vals = scores[row, idxs]          # [B, R]
    return vals, idxs

def main():
    log("=== eval_author_paper_strict_no_self.py (FAISS Top-R rerank, metrics) ===")

    # 1) 关系
    log("1) 读取作者-论文关系 ...")
    if not os.path.exists(AUTHOR2PAPER_PATH):
        raise FileNotFoundError(AUTHOR2PAPER_PATH)
    a2p, p2a = load_author2papers(AUTHOR2PAPER_PATH)
    train_pairs, test_pairs = leave_one_out_split(a2p)
    log(f"   train pairs: {len(train_pairs)}, test pairs: {len(test_pairs)}")
    if not test_pairs:
        log("   无测试样本，结束。"); return

    # 2) 论文ID全集
    if not os.path.exists(PAPER_IDS_PATH):
        raise FileNotFoundError(PAPER_IDS_PATH)
    paper_ids_all = np.load(PAPER_IDS_PATH, allow_pickle=True)
    pid2idx_all = {str(pid): i for i, pid in enumerate(paper_ids_all)}
    log(f"2) 载入 paper_ids: {len(paper_ids_all)}")

    # 3) 作者融合向量（查询）
    if not (os.path.exists(AUTHOR_IDS_FUSED_PATH) and os.path.exists(AUTHOR_FUSED_EMB_PATH)):
        raise FileNotFoundError("缺少作者融合向量文件")
    author_ids_fused = np.load(AUTHOR_IDS_FUSED_PATH, allow_pickle=True)
    author_fused = np.load(AUTHOR_FUSED_EMB_PATH).astype(np.float32)  # [N_author, d]
    d = author_fused.shape[1]
    aid2idx_fused = {str(a): i for i, a in enumerate(author_ids_fused)}
    log(f"3) 作者融合向量: {author_fused.shape}")

    # 4) 作者图向量（构造 S/C）
    if not (os.path.exists(AUTHOR_IDS_GRAPH_PATH) and os.path.exists(AUTHOR_GRAPH_EMB_PATH)):
        raise FileNotFoundError("缺少作者图向量文件")
    author_ids_graph = np.load(AUTHOR_IDS_GRAPH_PATH, allow_pickle=True)
    author_graph = np.load(AUTHOR_GRAPH_EMB_PATH).astype(np.float32)  # [N_author, d]
    if author_graph.shape[1] != d:
        raise ValueError(f"维度不一致：作者图 {author_graph.shape[1]} vs 作者融合 {d}")
    aid2idx_graph = {str(a): i for i, a in enumerate(author_ids_graph)}
    log(f"4) 作者图向量: {author_graph.shape}")

    # 5) 候选论文集合
    if CANDIDATE_SCOPE == "test_only":
        test_pids = {p for _, p in test_pairs}
        cand_pids = [p for p in test_pids if p in pid2idx_all]
        log(f"5) 候选论文数(仅测试集): {len(cand_pids)}")
    else:
        cand_pids = [str(pid) for pid in paper_ids_all]
        log(f"5) 候选论文数(全部): {len(cand_pids)}")
    if not cand_pids:
        log("   候选论文为空，结束。"); return
    N_cand = len(cand_pids)
    pid2candidx = {pid: i for i, pid in enumerate(cand_pids)}

    # 6) 预计算候选论文：图向量之和 S、作者数 C、基线均值 M_base（含本人）
    t0 = time.time()
    S = np.zeros((N_cand, d), dtype=np.float32)  # sum of authors' graph embedding
    C = np.zeros((N_cand,), dtype=np.int32)      # author count
    author_to_candidxs = defaultdict(list)       # aid -> list[candidx] 出现在哪些候选论文

    for pid in cand_pids:
        ci = pid2candidx[pid]
        for aid in p2a.get(pid, []):
            j = aid2idx_graph.get(aid)
            if j is None: 
                continue
            S[ci] += author_graph[j]
            C[ci] += 1
            author_to_candidxs[aid].append(ci)

    M_base = S.copy()
    valid = C > 0
    M_base[valid] /= C[valid, None]
    M_base = l2norm_rows(M_base)
    log(f"6) 预计算完成：S/C/M_base，用时 {time.time()-t0:.1f}s")

    # 7) 收集可评估作者
    eval_authors, eval_true = [], []
    for aid, true_pid in test_pairs:
        if aid in aid2idx_fused and true_pid in pid2candidx:
            eval_authors.append(aid)
            eval_true.append(true_pid)
            if MAX_EVAL is not None and len(eval_authors) >= MAX_EVAL:
                break
    if not eval_authors:
        log("   没有可评估样本。"); return
    log(f"7) 评估作者数：{len(eval_authors)}")

    # 8) 建 FAISS 索引（对 M_base）；或退回 NumPy
    use_faiss = False
    if USE_FAISS:
        try:
            import faiss  # noqa: F401
            idx = build_faiss_index_flat(M_base, d)
            use_faiss = True
            log("8) 使用 FAISS IndexFlatIP 进行 Top-R 召回")
        except Exception as e:
            log(f"8) FAISS 初始化失败，退回 NumPy 召回。原因: {e}")
    else:
        log("8) 未启用 FAISS，使用 NumPy 召回")

    # 9) 指标累加器
    hits1 = hits5 = hits10 = 0
    mrr_sum = 0.0
    ndcg1_sum = 0.0
    ndcg5_sum = 0.0
    ndcg10_sum = 0.0
    recall_r = 0
    total = 0

    # 10) 批量召回 + 个性化去本人重排
    for start in range(0, len(eval_authors), BATCH_AUTHORS):
        end = min(start + BATCH_AUTHORS, len(eval_authors))
        batch_aids = eval_authors[start:end]
        batch_true = eval_true[start:end]

        # 查询向量（融合）→ L2
        A = author_fused[[aid2idx_fused[a] for a in batch_aids]].astype(np.float32)  # [B, d]
        A = l2norm_rows(A)

        # Top-R 召回（在 M_base 上）
        if use_faiss:
            _, candI = recall_top_r_faiss(idx, A, RERANK_CANDIDATES)   # [B, R]
        else:
            _, candI = recall_top_r_numpy(A, M_base, RERANK_CANDIDATES)

        # 对每位作者：在 R 个候选内做“去本人作者”重排
        for i, aid in enumerate(batch_aids):
            rowI = candI[i]                           # [R] 候选列号
            base_vecs = M_base[rowI]                  # [R, d] 基线均值（含本人）
            # 初始分数 = A[i] · 基线
            row_scores = (A[i:i+1] @ base_vecs.T).ravel()   # [R]

            cand_idxs = author_to_candidxs.get(aid, None)   # 该作者出现过的候选列
            a_graph_idx = aid2idx_graph.get(aid)
            if cand_idxs and (a_graph_idx is not None):
                v_a = author_graph[a_graph_idx]             # [d]
                cand_set = set(cand_idxs)                   # 加速判断
                # 找出 rowI 中包含该作者的那些位置
                mask = np.array([ci in cand_set for ci in rowI], dtype=bool)
                if np.any(mask):
                    idxs = rowI[mask]                       # 全局候选列号
                    Cp = C[idxs]                            # [m]
                    ok = Cp > 1                             # C-1 > 0 才能去本人
                    if np.any(ok):
                        idxs2 = idxs[ok]                    # 真实可“去本人”的列
                        Sp = S[idxs2]                       # [m2, d]
                        adj = Sp - v_a[None, :]             # [m2, d]
                        denom = (Cp[ok] - 1).astype(np.float32)[:, None]
                        adj = adj / denom
                        adj = l2norm_rows(adj)
                        # 用去本人向量重算分数并覆盖
                        row_pos = np.where(mask)[0][ok]     # 在 rowI 中的位置
                        row_scores[row_pos] = (A[i:i+1] @ adj.T).ravel()

            # 在 R 个候选里取 Top-K 并统计
            part = np.argpartition(row_scores, -TOPK)[-TOPK:]
            order = np.argsort(row_scores[part])[::-1]
            topk_local = part[order]                 # 长度 K，位置均在 [0, R)
            topk_cols  = rowI[topk_local]            # 候选集中的列号
            topk_pids  = [cand_pids[j] for j in topk_cols]

            # 真值在 R 里的位置与排名
            true_col = pid2candidx[batch_true[i]]
            try:
                pos_in_R = int(np.where(rowI == true_col)[0][0])  # 0..R-1
                # 计算其在 R 内的排名（1-based）
                # 排名 = 1 + (#score > score_true)
                score_true = row_scores[pos_in_R]
                rank = 1 + int(np.count_nonzero(row_scores > score_true))
                recall_r += 1
            except IndexError:
                # 真值不在 Top-R；Hit/NDCG 均为 0；MRR 贡献 0
                rank = None

            # Hits
            if len(topk_pids) >= 1 and (batch_true[i] == topk_pids[0]):
                hits1 += 1
            if batch_true[i] in topk_pids[:5]:
                hits5 += 1
            if batch_true[i] in topk_pids[:10]:
                hits10 += 1

            # MRR / NDCG@1/5/10（理想 DCG = 1）
            if rank is not None:
                mrr_sum += 1.0 / rank
                if rank <= 1:
                    ndcg1_sum += 1.0 / np.log2(rank + 1.0)   # =1.0 当 rank==1
                if rank <= 5:
                    ndcg5_sum += 1.0 / np.log2(rank + 1.0)
                if rank <= 10:
                    ndcg10_sum += 1.0 / np.log2(rank + 1.0)

        total += len(batch_aids)

        if start == 0 or (start // BATCH_AUTHORS) % LOG_EVERY_BATCH == 0:
            cur = total if total > 0 else 1
            log(f"   进度 {end}/{len(eval_authors)} | "
                f"Hit@1={hits1/cur:.4f} Hit@5={hits5/cur:.4f} Hit@10={hits10/cur:.4f} | "
                f"MRR={mrr_sum/cur:.4f} NDCG@1={ndcg1_sum/cur:.4f} NDCG@5={ndcg5_sum/cur:.4f} NDCG@10={ndcg10_sum/cur:.4f}")

    if total == 0:
        log("没有可以评估的样本。")
    else:
        log("[严格(Top-R 去本人重排)] 最终指标：")
        log(f"  Hit@1   = {hits1/total:.4f}  ({hits1}/{total})")
        log(f"  Hit@5   = {hits5/total:.4f}  ({hits5}/{total})")
        log(f"  Hit@10  = {hits10/total:.4f} ({hits10}/{total})")
        log(f"  MRR     = {mrr_sum/total:.4f}")
        log(f"  NDCG@1  = {ndcg1_sum/total:.4f}")
        log(f"  NDCG@5  = {ndcg5_sum/total:.4f}")
        log(f"  NDCG@10 = {ndcg10_sum/total:.4f}")
        log(f"  Recall@{RERANK_CANDIDATES} = {recall_r/total:.4f}  ({recall_r}/{total})")

if __name__ == "__main__":
    main()
