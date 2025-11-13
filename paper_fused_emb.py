import numpy as np
import torch

from fusion import GatedSemanticGraphFusion

PAPER_IDS_PATH = "paper_ids.npy"
PAPER_TXT_EMB_PATH = "paper_text_emb.npy"
PAPER_GRAPH_EMB_PATH = "paper_graph_emb.npy" 
OUT_FUSED_PATH = "paper_fused_emb.npy"

def main():
    paper_ids = np.load(PAPER_IDS_PATH, allow_pickle=True)
    text_emb = np.load(PAPER_TXT_EMB_PATH)      # [N, d_t]

    try:
        graph_emb = np.load(PAPER_GRAPH_EMB_PATH)   # [N, d_g]
        use_graph = True
    except FileNotFoundError:
        print("⚠️ 没找到 paper_graph_emb.npy，先用全零图向量占位。")
        graph_emb = np.zeros((text_emb.shape[0], 128), dtype=np.float32)
        use_graph = False

    assert graph_emb.shape[0] == text_emb.shape[0] == len(paper_ids), "论文数量要对齐"

    fusion = GatedSemanticGraphFusion(
        graph_dim=graph_emb.shape[1],
        text_dim=text_emb.shape[1],
    )

    g_t = torch.from_numpy(graph_emb).float()
    t_t = torch.from_numpy(text_emb).float()

    fused = fusion(g_t, t_t).detach().numpy() 
    np.save(OUT_FUSED_PATH, fused)
    print("saved", OUT_FUSED_PATH, fused.shape, "use_graph =", use_graph)

if __name__ == "__main__":
    main()