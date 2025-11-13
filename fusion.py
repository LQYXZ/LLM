# fusion.py
import torch
import torch.nn as nn

class GatedSemanticGraphFusion(nn.Module):
    def __init__(self, graph_dim, text_dim):
        super().__init__()
        self.proj_text = nn.Linear(text_dim, graph_dim)
        self.gate = nn.Linear(graph_dim * 2, graph_dim)

    def forward(self, h_graph, h_text):
        # h_graph: [N, d_g]
        # h_text:  [N, d_t]
        h_text_proj = self.proj_text(h_text)              # -> [N, d_g]
        h_cat = torch.cat([h_graph, h_text_proj], dim=-1) # -> [N, 2*d_g]
        gate = torch.sigmoid(self.gate(h_cat))            # -> [N, d_g]
        h_fused = gate * h_graph + (1 - gate) * h_text_proj
        return h_fused
