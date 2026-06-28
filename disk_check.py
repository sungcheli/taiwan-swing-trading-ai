import os
from pathlib import Path

def get_size(path):
    total = 0
    try:
        if os.path.isfile(path):
            return os.path.getsize(path)
        for dirpath, dirnames, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                try:
                    total += os.path.getsize(fp)
                except:
                    pass
    except:
        pass
    return total

def fmt(size):
    if size > 1024**3:
        return f"{size/1024**3:.1f} GB"
    elif size > 1024**2:
        return f"{size/1024**2:.0f} MB"
    else:
        return f"{size/1024:.0f} KB"

print("=== C:\\ 根目錄各資料夾大小 ===")
root = Path("C:/")
items = []
for item in root.iterdir():
    try:
        size = get_size(str(item))
        items.append((size, str(item)))
    except:
        pass

items.sort(reverse=True)
total = 0
for size, path in items[:20]:
    print(f"  {fmt(size):>10}  {path}")
    total += size

print(f"\n  已掃描總計：{fmt(total)}")

print("\n=== taiwan_trader 專案資料夾 ===")
project = Path("C:/Omniverse/pycharm/taiwan_trader")
items2 = []
for item in project.iterdir():
    size = get_size(str(item))
    items2.append((size, item.name))
items2.sort(reverse=True)
for size, name in items2:
    print(f"  {fmt(size):>10}  {name}")