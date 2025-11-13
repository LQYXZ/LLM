# eval_all_baselines.py
# 一键评估三套基线：Text-Only（严格无泄露）、Graph-Strict（去本人作者）、Fusion-Strict（alpha 融合）
# 统一输出：Hit@1/5/10, MRR, NDCG@5/10, Recall@R

import os, time
import numpy as np
from collections import defaultdict

# ---------------- 路径与超参 ----------------
BASE_DIR = "."
AUTHOR2PAPER_PATH = os.path.join(BASE_DIR, "raw", "AMiner-Author2Paper.txt")

# 论文文本向量
PAPER_IDS_PATH = os.path.join(BASE_DIR, "paper_ids.npy")
PAPER_TEXT_EMB_PATH = os.path.join(BASE_DIR, "paper_text_emb.npy")  # 由你之前生成

# 作者向量（融合/图）
AUTHOR_IDS_PATH = os.path.join(BASE_DIR, "author_ids_filtered.npy")
AUTHOR_FUSED_EMB_PATH = os.path.join(BASE_DIR, "author_fused_emb.npy")
AUTHOR_GRAPH_EMB_PATH = os.path.join(BASE_DIR, "author_graph_emb_filtered.npy")

# 统一评估配置
TOPK = 10
RERANK_CANDIDATES = 200     # 召回 R
MAX_EVAL = None            # 先小跑；全量改 None
BATCH_AUTHORS = 256         # 召回阶段批大小（Text & Graph 都用）
CANDIDATE_SCOPE = "test_only"  # "test_only" 或 "all"
USE_FAISS = True
FAISS_BACKEND = "flat"      # 用精确 Flat 索引已足够快
INDEX_TEXT_PATH = None      # 可选：保存/加载 text 候选索引
INDEX_GRAPH_BASE_PATH = None# 可选：保存/加载 graph 基线索引

# 融合权重（Graph-Strict 分数 与 Text-Only 分数）
FUSION_ALPHA = 0.6

LOG_EVERY_BATCH = 20
# -------------------------------------------

def log(msg): print(msg, flush=True)

def l2norm_rows(x, eps=1e-9):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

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

# ---------- FAISS / 退路 ----------
def build_faiss_flat(M, d, index_path=None):
    import faiss
    if index_path and os.path.exists(index_path):
        return faiss.read_index(index_path)
    idx = faiss.IndexFlatIP(d)
    idx.add(M.astype(np.float32))
    if index_path:
        faiss.write_index(idx, index_path)
    return idx

def recall_top_r_faiss(index, Q, R):
    D, I = index.search(Q.astype(np.float32), R)
    return D, I

def recall_top_r_numpy(Q, M, R):
    scores = Q @ M.T
    part = np.argpartition(scores, -R, axis=1)[:, -R:]
    row = np.arange(scores.shape[0])[:, None]
    order = np.argsort(scores[row, part], axis=1)[:, ::-1]
    idxs = part[row, order]
    vals = scores[row, idxs]
    return vals, idxs

# ---------- 指标累加 ----------
class Meter:
    def __init__(self, topk=10, R=200):
        self.k1 = 1; self.k5 = 5; self.k10 = topk
        self.R = R
        self.h1 = self.h5 = self.h10 = 0
        self.mrr = 0.0; self.ndcg5 = 0.0; self.ndcg10 = 0.0
        self.recR = 0
        self.total = 0
    def update_batch(self, ranks, inR_flags, topk_hits_tuple):
        # ranks: list[int or None]（None 表示没进 R）
        # inR_flags: list[bool]
        # topk_hits_tuple: (h1, h5, h10) counts in this batch
        h1, h5, h10 = topk_hits_tuple
        self.h1 += h1; self.h5 += h5; self.h10 += h10
        for r, inR in zip(ranks, inR_flags):
            if inR: self.recR += 1
            if r is not None:
                self.mrr += 1.0 / r
                if r <= 5: self.ndcg5 += 1.0 / np.log2(r + 1.0)
                if r <= 10: self.ndcg10 += 1.0 / np.log2(r + 1.0)
        self.total += len(ranks)
    def report(self, title):
        if self.total == 0:
            log(f"{title}: no samples."); return
        log(f"{title}:")
        log(f"  Hit@1  = {self.h1/self.total:.4f}  ({self.h1}/{self.total})")
        log(f"  Hit@5  = {self.h5/self.total:.4f}  ({self.h5}/{self.total})")
        log(f"  Hit@10 = {self.h10/self.total:.4f} ({self.h10}/{self.total})")
        log(f"  MRR    = {self.mrr/self.total:.4f}")
        log(f"  NDCG@5 = {self.ndcg5/self.total:.4f}")
        log(f"  NDCG@10= {self.ndcg10/self.total:.4f}")
        log(f"  Recall@{self.R} = {self.recR/self.total:.4f}  ({self.recR}/{self.total})")

# ---------- 主流程 ----------
def main():
    log("=== eval_all_baselines.py ===")

    # 关系与分割
    log("1) 读取作者-论文关系 ...")
    if not os.path.exists(AUTHOR2PAPER_PATH):
        raise FileNotFoundError(AUTHOR2PAPER_PATH)
    a2p, p2a = load_author2papers(AUTHOR2PAPER_PATH)
    train_pairs, test_pairs = leave_one_out_split(a2p)
    log(f"   train pairs: {len(train_pairs)}, test pairs: {len(test_pairs)}")
    if not test_pairs: return

    # 载入论文 ID & 文本向量
    if not os.path.exists(PAPER_IDS_PATH):
        raise FileNotFoundError(PAPER_IDS_PATH)
    paper_ids_all = np.load(PAPER_IDS_PATH, allow_pickle=True)
    pid2idx_all = {str(pid): i for i, pid in enumerate(paper_ids_all)}
    log(f"2) 载入 paper_ids: {len(paper_ids_all)}")

    if not os.path.exists(PAPER_TEXT_EMB_PATH):
        raise FileNotFoundError(PAPER_TEXT_EMB_PATH)
    paper_text = np.load(PAPER_TEXT_EMB_PATH).astype(np.float32)
    log(f"   论文文本向量: {paper_text.shape}")

    # 载入作者融合/图
    if not (os.path.exists(AUTHOR_IDS_PATH) and os.path.exists(AUTHOR_FUSED_EMB_PATH) and os.path.exists(AUTHOR_GRAPH_EMB_PATH)):
        raise FileNotFoundError("缺少作者向量文件")
    author_ids = np.load(AUTHOR_IDS_PATH, allow_pickle=True)
    author_fused = np.load(AUTHOR_FUSED_EMB_PATH).astype(np.float32)
    author_graph = np.load(AUTHOR_GRAPH_EMB_PATH).astype(np.float32)
    d = author_fused.shape[1]
    assert author_graph.shape[1] == d, "作者图/融合维度不一致"
    aid2idx = {str(a): i for i, a in enumerate(author_ids)}
    log(f"3) 作者融合/图向量: fused {author_fused.shape}, graph {author_graph.shape}")

    # 候选范围
    if CANDIDATE_SCOPE == "test_only":
        test_pids = {p for _, p in test_pairs}
        cand_pids = [p for p in test_pids if p in pid2idx_all]
        log(f"4) 候选论文数(仅测试集): {len(cand_pids)}")
    else:
        cand_pids = [str(pid) for pid in paper_ids_all]
        log(f"4) 候选论文数(全部): {len(cand_pids)}")
    if not cand_pids: return
    N_cand = len(cand_pids)
    pid2candidx = {pid: i for i, pid in enumerate(cand_pids)}

    # 预计算：S/C/M_base（graph 侧）
    t0 = time.time()
    S = np.zeros((N_cand, d), dtype=np.float32)
    C = np.zeros((N_cand,), dtype=np.int32)
    author_to_candidxs = defaultdict(list)
    for pid in cand_pids:
        ci = pid2candidx[pid]
        for aid in p2a.get(pid, []):
            j = aid2idx.get(aid)
            if j is None: continue
            S[ci] += author_graph[j]
            C[ci] += 1
            author_to_candidxs[aid].append(ci)
    M_base = S.copy()
    mask = C > 0
    M_base[mask] /= C[mask, None]
    M_base = l2norm_rows(M_base)
    log(f"5) Graph 候选基线向量（含本人）预计算完成，用时 {time.time()-t0:.1f}s")

    # 为 Text-Only 准备：作者文本向量（只用训练论文）
    log("6) 构建作者文本向量（仅训练论文） ...")
    # 建作者的训练论文列表
    train_set_by_author = defaultdict(list)
    for aid, pid in train_pairs:
        if pid in pid2candidx or CANDIDATE_SCOPE == "all":
            train_set_by_author[aid].append(pid)
    # 平均文本向量
    author_text = np.zeros_like(author_fused, dtype=np.float32)  # [N_author, d]
    has_text = np.zeros((author_text.shape[0],), dtype=bool)
    for aid, plist in train_set_by_author.items():
        ai = aid2idx.get(aid)
        if ai is None: continue
        vecs = []
        for p in plist:
            gidx = pid2idx_all.get(p)  # 全集索引
            if gidx is None: continue
            vecs.append(paper_text[gidx])
        if vecs:
            m = np.mean(np.stack(vecs, axis=0), axis=0)
            author_text[ai] = m
            has_text[ai] = True
    # 单位化
    author_text = l2norm_rows(author_text)

    # 收集可评估作者（都有必要向量且真值在候选中）
    eval_authors, eval_true = [], []
    for aid, true_pid in test_pairs:
        if (aid in aid2idx) and (true_pid in pid2candidx):
            eval_authors.append(aid)
            eval_true.append(true_pid)
            if MAX_EVAL is not None and len(eval_authors) >= MAX_EVAL:
                break
    if not eval_authors:
        log("   无可评估样本"); return
    log(f"7) 评估作者数：{len(eval_authors)}")

    # 召回索引（Text: paper_text；Graph: M_base）
    use_faiss_text = False; use_faiss_graph = False
    try:
        if USE_FAISS:
            import faiss  # noqa: F401
            # Text
            text_index = build_faiss_flat(paper_text[[pid2idx_all[p] for p in cand_pids]], d, INDEX_TEXT_PATH)
            use_faiss_text = True
            # Graph
            graph_index = build_faiss_flat(M_base, d, INDEX_GRAPH_BASE_PATH)
            use_faiss_graph = True
            log("8) 使用 FAISS (Flat-IP) 做 Top-R 召回")
    except Exception as e:
        log(f"8) FAISS 初始化失败，退回 NumPy。原因: {e}")

    # 三套 Meter
    meter_text = Meter(topk=TOPK, R=RERANK_CANDIDATES)
    meter_graph = Meter(topk=TOPK, R=RERANK_CANDIDATES)
    meter_fuse  = Meter(topk=TOPK, R=RERANK_CANDIDATES)

    # 批量评估
    for start in range(0, len(eval_authors), BATCH_AUTHORS):
        end = min(start + BATCH_AUTHORS, len(eval_authors))
        batch_aids = eval_authors[start:end]
        batch_true = eval_true[start:end]

        # ------ Text-Only：作者文本查询（若无文本则该作者跳过本基线） ------
        A_text = []
        keep_idx_text = []
        for i, aid in enumerate(batch_aids):
            ai = aid2idx[aid]
            if has_text[ai]:
                A_text.append(author_text[ai])
                keep_idx_text.append(i)
        if A_text:
            A_text = np.stack(A_text, axis=0).astype(np.float32)
            # 候选文本矩阵
            P_text = paper_text[[pid2idx_all[p] for p in cand_pids]].astype(np.float32)
            P_text = l2norm_rows(P_text)
            # 召回
            if use_faiss_text:
                _, I_text = recall_top_r_faiss(text_index, A_text, RERANK_CANDIDATES)
            else:
                _, I_text = recall_top_r_numpy(A_text, P_text, RERANK_CANDIDATES)
            # 直接在 R 内排名统计（Text 不需要去本人）
            ranks, inR, h1 = [], [], 0
            h5 = h10 = 0
            for j, rowI in enumerate(I_text):
                scores = A_text[j:j+1] @ P_text[rowI].T  # [1, R]
                scores = scores.ravel()
                part = np.argpartition(scores, -TOPK)[-TOPK:]
                order = np.argsort(scores[part])[::-1]
                topk_local = part[order]
                topk_cols = rowI[topk_local]
                topk_pids = [cand_pids[c] for c in topk_cols]
                true_pid = batch_true[keep_idx_text[j]]
                # rank / Recall@R
                try:
                    pos_in_R = int(np.where(rowI == pid2candidx[true_pid])[0][0])
                    s_true = scores[np.where(rowI == pid2candidx[true_pid])[0][0]]
                    rank = 1 + int(np.count_nonzero(scores > s_true))
                    inR.append(True)
                except IndexError:
                    rank = None
                    inR.append(False)
                ranks.append(rank)
                if len(topk_pids)>=1 and topk_pids[0]==true_pid: h1+=1
                if true_pid in topk_pids[:5]:  h5+=1
                if true_pid in topk_pids[:10]: h10+=1
            meter_text.update_batch(ranks, inR, (h1,h5,h10))

        # ------ Graph-Strict：author_fused 查询 + 去本人重排 ------
        A = l2norm_rows(author_fused[[aid2idx[a] for a in batch_aids]].astype(np.float32))
        if use_faiss_graph:
            _, I_graph = recall_top_r_faiss(graph_index, A, RERANK_CANDIDATES)
        else:
            _, I_graph = recall_top_r_numpy(A, M_base, RERANK_CANDIDATES)

        ranks_g, inR_g = [], []
        h1_g = h5_g = h10_g = 0

        for i, aid in enumerate(batch_aids):
            rowI = I_graph[i]
            base_vecs = M_base[rowI]                             # [R, d]
            scores = (A[i:i+1] @ base_vecs.T).ravel()            # 初始分数
            # 去本人：只针对包含该作者的候选
            cand_idxs = author_to_candidxs.get(aid, [])
            a_graph_idx = aid2idx.get(aid)
            if cand_idxs and (a_graph_idx is not None):
                v_a = author_graph[a_graph_idx]
                cand_set = set(cand_idxs)
                mask = np.array([ci in cand_set for ci in rowI], dtype=bool)
                if np.any(mask):
                    idxs = rowI[mask]
                    Cp = C[idxs]
                    ok = Cp > 1
                    if np.any(ok):
                        idxs2 = idxs[ok]
                        Sp = S[idxs2]
                        adj = Sp - v_a[None, :]
                        denom = (Cp[ok]-1).astype(np.float32)[:, None]
                        adj = l2norm_rows(adj / denom)
                        scores[np.where(mask)[0][ok]] = (A[i:i+1] @ adj.T).ravel()

            # Top-K
            part = np.argpartition(scores, -TOPK)[-TOPK:]
            order = np.argsort(scores[part])[::-1]
            topk_local = part[order]
            topk_cols = rowI[topk_local]
            topk_pids = [cand_pids[c] for c in topk_cols]
            true_pid = batch_true[i]
            # rank / Recall@R
            try:
                pos_in_R = int(np.where(rowI == pid2candidx[true_pid])[0][0])
                s_true = scores[pos_in_R]
                rank = 1 + int(np.count_nonzero(scores > s_true))
                inR_g.append(True)
            except IndexError:
                rank = None
                inR_g.append(False)
            ranks_g.append(rank)
            if len(topk_pids)>=1 and topk_pids[0]==true_pid: h1_g+=1
            if true_pid in topk_pids[:5]:  h5_g+=1
            if true_pid in topk_pids[:10]: h10_g+=1

        meter_graph.update_batch(ranks_g, inR_g, (h1_g,h5_g,h10_g))

        # ------ Fusion-Strict：alpha * GraphStrict + (1-alpha) * Text ------
        # 准备文本候选向量与作者文本查询（与 text-only 一致的构造）
        P_text = l2norm_rows(paper_text[[pid2idx_all[p] for p in cand_pids]].astype(np.float32))
        # 对齐：有作者文本向量才融合；没有文本的作者，退化为 GraphStrict
        ranks_f, inR_f = [], []
        h1_f = h5_f = h10_f = 0

        for i, aid in enumerate(batch_aids):
            # 召回集合沿用 Graph 的 rowI（也可取文本召回并求并集，这里取简化方案）
            rowI = I_graph[i]
            # GraphStrict 分数（上一步已算过 scores；为了清晰，这里重新计算一次）
            base_vecs = M_base[rowI]
            g_scores = (A[i:i+1] @ base_vecs.T).ravel()
            cand_idxs = author_to_candidxs.get(aid, [])
            a_graph_idx = aid2idx.get(aid)
            if cand_idxs and (a_graph_idx is not None):
                v_a = author_graph[a_graph_idx]
                cand_set = set(cand_idxs)
                mask = np.array([ci in cand_set for ci in rowI], dtype=bool)
                if np.any(mask):
                    idxs = rowI[mask]
                    Cp = C[idxs]; ok = Cp > 1
                    if np.any(ok):
                        idxs2 = idxs[ok]
                        Sp = S[idxs2]
                        adj = Sp - v_a[None, :]
                        denom = (Cp[ok]-1).astype(np.float32)[:, None]
                        adj = l2norm_rows(adj / denom)
                        g_scores[np.where(mask)[0][ok]] = (A[i:i+1] @ adj.T).ravel()

            # Text 分数：如果该作者没有文本向量，就用 0（纯 Graph）
            ai = aid2idx[aid]
            if np.linalg.norm(author_text[ai]) > 0:
                t_scores = (author_text[ai:ai+1] @ P_text[rowI].T).ravel()
            else:
                t_scores = np.zeros_like(g_scores)

            fused = FUSION_ALPHA * g_scores + (1 - FUSION_ALPHA) * t_scores

            part = np.argpartition(fused, -TOPK)[-TOPK:]
            order = np.argsort(fused[part])[::-1]
            topk_local = part[order]
            topk_cols = rowI[topk_local]
            topk_pids = [cand_pids[c] for c in topk_cols]
            true_pid = batch_true[i]
            # rank / Recall@R（基于融合分数的排名）
            try:
                pos_in_R = int(np.where(rowI == pid2candidx[true_pid])[0][0])
                s_true = fused[pos_in_R]
                rank = 1 + int(np.count_nonzero(fused > s_true))
                inR_f.append(True)
            except IndexError:
                rank = None
                inR_f.append(False)
            ranks_f.append(rank)
            if len(topk_pids)>=1 and topk_pids[0]==true_pid: h1_f+=1
            if true_pid in topk_pids[:5]:  h5_f+=1
            if true_pid in topk_pids[:10]: h10_f+=1

        meter_fuse.update_batch(ranks_f, inR_f, (h1_f,h5_f,h10_f))

        if start == 0 or (start // BATCH_AUTHORS) % LOG_EVERY_BATCH == 0:
            log(f"   进度 {end}/{len(eval_authors)} | "
                f"[Text]Hit@10={meter_text.h10/max(1,meter_text.total):.4f} "
                f"[Graph]Hit@10={meter_graph.h10/max(1,meter_graph.total):.4f} "
                f"[Fusion]Hit@10={meter_fuse.h10/max(1,meter_fuse.total):.4f}")

    # 汇总
    log("\n===== 最终结果（候选：%s, R=%d, K=%d, N_eval=%d） =====" %
        (CANDIDATE_SCOPE, RERANK_CANDIDATES, TOPK, len(eval_authors)))
    meter_text.report("[Text-Only  严格（作者文本=训练论文均值）]")
    meter_graph.report("[Graph-Strict 去本人作者]")
    log(f"  Fusion alpha = {FUSION_ALPHA}")
    meter_fuse.report("[Fusion-Strict 去本人作者 + 文本融合]")

if __name__ == "__main__":
    main()
