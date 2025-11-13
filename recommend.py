import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. 载入你之前保存的文件
author_ids = np.load("author_ids_filtered.npy", allow_pickle=True)   # [N]
author_emb = np.load("author_fused_emb.npy")                         # [N, 128]

# 2. 做一个查表：作者ID -> 行号
id2idx = {str(aid): i for i, aid in enumerate(author_ids)}

def recommend_similar_authors(target_author_id, topk=10):
    target_author_id = str(target_author_id)
    if target_author_id not in id2idx:
        raise ValueError(f"{target_author_id} 不在 author_ids_filtered.npy 里")

    idx = id2idx[target_author_id]
    vec = author_emb[idx:idx+1]      # [1, 128]

    # 3. 和所有人算余弦
    sims = cosine_similarity(vec, author_emb)[0]  # [N]

    # 4. 排序（自己除外）
    # argsort 默认从小到大，先反转；再去掉自己
    ranked = sims.argsort()[::-1]
    results = []
    for i in ranked:
        if i == idx:
            continue
        results.append((author_ids[i], float(sims[i])))
        if len(results) >= topk:
            break
    return results

if __name__ == "__main__":
    # 换成你想查的作者ID
    target = author_ids[123]   # 随便挑一个看看
    recs = recommend_similar_authors(target, topk=10)
    for aid, score in recs:
        print(aid, score)
