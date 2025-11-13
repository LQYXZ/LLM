# 文件名随便叫，比如 inspect_author2paper.py
import json
from pathlib import Path

path = Path("raw/AMiner-Author2Paper.txt")

print("== 前 50 行原样打印 ==")
with path.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.rstrip("\n")
        print(f"{i+1:02d}: {line}")
        if i >= 49:
            break

print("\n== 尝试三种常见格式统计 ==")
cnt_space = 0     # 123 456 / 123\t456
cnt_kv = 0        # author:123 paper:456 这种
cnt_json = 0      # {"author":..., "paper":...}

with path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        # 1) 空白分隔的两列
        parts = line.replace("\t", " ").split()
        if len(parts) == 2 and parts[0].isdigit():
            cnt_space += 1
            continue

        # 2) key:value 形式
        if ("author" in line or "Author" in line) and ("paper" in line or "Paper" in line):
            cnt_kv += 1
            continue

        # 3) json 形式
        try:
            j = json.loads(line)
            if isinstance(j, dict):
                cnt_json += 1
                continue
        except Exception:
            pass

print(f"空白两列格式行数: {cnt_space}")
print(f"key:value 格式行数: {cnt_kv}")
print(f"JSON 行数: {cnt_json}")
