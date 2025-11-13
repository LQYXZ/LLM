import numpy as np
import torch
import torch.nn as nn


# ============ 配置 ============
GRAPH_EMB_PATH = "author_graph_emb_filtered.npy"   # 你 node2vec 那个
SEM_EMB_PATH   = "author_semantic_emb.npy"         # 上面脚本生成的
OUTPUT_PATH    = "author_fused_emb.npy"
# ============ 配置 ============


class GatedFusion(nn.Module):
    def __init__(self, graph_dim, text_dim):
        super().__init__()
        # 先把语义投到和图一样的维度
        self.proj_text = nn.Linear(text_dim, graph_dim)
        # 再做门控
        self.gate = nn.Linear(graph_dim * 2, graph_dim)

    def forward(self, h_g, h_t):
        # h_g: [N, d_g], h_t: [N, d_t]
        h_t = self.proj_text(h_t)  # -> [N, d_g]
        h_cat = torch.cat([h_g, h_t], dim=-1)
        gate = torch.sigmoid(self.gate(h_cat))
        # gate 越靠近 1 越相信图结构，越靠近 0 越相信语义
        return gate * h_g + (1.0 - gate) * h_t


def main():
    graph_emb = np.load(GRAPH_EMB_PATH)  # [N, d_g]
    sem_emb   = np.load(SEM_EMB_PATH)    # [N, d_s]

    assert graph_emb.shape[0] == sem_emb.shape[0], "行数（作者数）必须一致"

    g = torch.from_numpy(graph_emb).float()
    t = torch.from_numpy(sem_emb).float()

    model = GatedFusion(graph_dim=g.size(1), text_dim=t.size(1))
    fused = model(g, t).detach().numpy()

    np.save(OUTPUT_PATH, fused)
    print("fused saved:", fused.shape)


if __name__ == "__main__":
    main()
