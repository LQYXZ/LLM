import os
import networkx as nx
from node2vec import Node2Vec
import numpy as np

# 1. 读原始共著图
G = nx.Graph()
with open("./raw/AMiner-Coauthor.txt", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        a1, a2 = parts[0], parts[1]
        G.add_edge(a1, a2)

print("raw nodes:", G.number_of_nodes())
print("raw edges:", G.number_of_edges())

# 2. 过滤掉度数太小的点，比如 < 5 的
H = G.copy()
for n, deg in list(G.degree()):
    if deg < 5:
        H.remove_node(n)

print("filtered nodes:", H.number_of_nodes())
print("filtered edges:", H.number_of_edges())

# 3. 确保 tmp 目录存在
tmp_dir = "/tmp/node2vec"
os.makedirs(tmp_dir, exist_ok=True)

# 4. 在过滤后的图上跑 node2vec，参数再保守一点
node2vec = Node2Vec(
    H,
    dimensions=128,
    walk_length=20,   # 再短一点
    num_walks=2,      # 还是 2 次就行
    workers=1,
    temp_folder=tmp_dir,
    p=1, q=1
)

model = node2vec.fit(window=10, min_count=1, batch_words=4)

# 5. 导出
ids = list(H.nodes())
emb = np.vstack([model.wv[str(i)] for i in ids])
np.save("author_ids_filtered.npy", np.array(ids))
np.save("author_graph_emb_filtered.npy", emb)
print("done.")
