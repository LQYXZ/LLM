import os
import json
import numpy as np
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# ===================== 配置区 =====================

AUTHOR_IDS_PATH = "author_ids_filtered.npy" 
AUTHOR2PAPER_PATH = "./raw/AMiner-Author2Paper.txt"
PAPER_JSON_PATH   = "./raw/Aminer-Paper.json"

# 本地 Qwen 路径（你刚从 ModelScope 下好并传到服务器的那个目录）
QWEN_PATH = "/home/smallred/lqyxz/LLM/Qwen2.5-1.5B-Instruct"


# 本地 sentence-transformers 路径（你之前传上来的 all-MiniLM-L6-v2）
SBERT_PATH = "/home/smallred/lqyxz/LLM/all-MiniLM-L6-v2" 


# 要不要只跑前 N 个作者做测试；想全量就改成 None
MAX_AUTHORS = 20000   # 比如先写 2000，确认能跑再改回 None
TOPK_PAPERS = 5      # 给 LLM 看作者最近几篇论文

# 输出文件
OUTPUT_NPY = "author_semantic_emb.npy"

# ===================== 配置区 =====================

def load_author_ids(path):
    ids = np.load(path, allow_pickle=True).tolist()
    return [str(x) for x in ids]


def load_author2papers(path):
    a2p = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            sp = line.strip().split()
            if len(sp) < 2:
                continue
            aid, pid = sp[0], sp[1]
            a2p[aid].append(pid)
    return a2p


def load_paper_title(path):
    pid2title = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = str(j.get("id", "")).strip()
            if not pid:
                continue
            title = j.get("title", "") or j.get("Title", "")
            pid2title[pid] = title
    return pid2title


def build_llm():
    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_PATH,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_PATH,
        trust_remote_code=True,
        device_map="auto", 
        torch_dtype=torch.float16,
    )
    return tokenizer, model


def llm_generate_summary(tokenizer, model, titles, max_new_tokens=80):
    """
    titles: list[str]
    """
    if not titles:
        return "该作者论文信息较少，可能研究方向未收录。"

    paper_list = "\n".join(f"- {t}" for t in titles[:TOPK_PAPERS])
    prompt = (
        "你是一名学术助手。下面是某位学者的几篇论文题目，请用中文概括他最近几年的研究方向和主要技术路线，不超过80字：\n"
        f"{paper_list}\n"
        "回答："
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)

    # 有些模型会把 prompt 一起带回，截一下
    if "回答：" in text:
        text = text.split("回答：", 1)[1].strip()

    # 防御性收尾
    return text.strip()


def main():
    print("loading ids / mappings ...")
    author_ids = load_author_ids(AUTHOR_IDS_PATH)
    author2papers = load_author2papers(AUTHOR2PAPER_PATH)
    pid2title = load_paper_title(PAPER_JSON_PATH)

    if MAX_AUTHORS is not None:
        author_ids = author_ids[:MAX_AUTHORS]

    print(f"num authors to process: {len(author_ids)}")

    print("loading local Qwen ...")
    tokenizer, llm = build_llm()

    print("loading local sentence-transformers ...")
    sbert = SentenceTransformer(SBERT_PATH)

    # 先让 LLM 把每个作者生成一句简介，存到列表
    descriptions = []
    for i, aid in enumerate(author_ids):
        # 拿这个作者的几篇论文标题
        titles = [pid2title[p] for p in author2papers.get(aid, []) if p in pid2title]
        desc = llm_generate_summary(tokenizer, llm, titles)
        descriptions.append(desc)

        if (i + 1) % 100 == 0:
            print(f"LLM summarized {i+1}/{len(author_ids)}")

    # 再统一编码成向量
    print("encoding with sentence-transformers ...")
    sem_emb = sbert.encode(
        descriptions,
        batch_size=64,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    np.save(OUTPUT_NPY, sem_emb)
    print(f"saved {OUTPUT_NPY}", sem_emb.shape)


if __name__ == "__main__":
    main()