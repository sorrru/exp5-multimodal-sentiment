"""打包提交物：代码 + 报告 PDF + 测试集结果 -> 学号-姓名-实验五.zip（不含原始数据）。

用法：
    python package.py --id 学号 --name 姓名
"""
import argparse
import os
import shutil
import subprocess
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    pkg = f"{args.id}-{args.name}-实验五"
    stage = os.path.join(HERE, "output", pkg)
    if os.path.exists(stage):
        shutil.rmtree(stage)
    os.makedirs(stage)

    # 1) 代码：用 git 跟踪的文件（自动排除 data/ output/ 等）
    tracked = subprocess.check_output(["git", "ls-files"], cwd=HERE, text=True).split()
    for rel in tracked:
        src = os.path.join(HERE, rel)
        dst = os.path.join(stage, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    # 2) 报告 PDF（由 report/report.tex 按模板编译生成）
    pdf = os.path.join(HERE, "report", "report.pdf")
    if os.path.exists(pdf):
        shutil.copy2(pdf, os.path.join(stage, f"{args.id}-{args.name}-实验五报告.pdf"))
    else:
        print(f"[warn] 未找到报告 PDF: {pdf}")

    # 3) 测试集结果文件
    test_out = os.path.join(HERE, "output", "test_with_label.txt")
    if os.path.exists(test_out):
        shutil.copy2(test_out, os.path.join(stage, "test_with_label.txt"))
    else:
        print(f"[warn] 未找到测试结果: {test_out}")

    # 打包
    zip_path = os.path.join(HERE, "output", f"{pkg}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(stage):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, stage))
    print(f"[done] 提交包已生成 -> {zip_path}")
    print("  包含文件：")
    for rel in sorted(tracked) + [f"{args.id}-{args.name}-实验五报告.pdf" if os.path.exists(pdf) else "",
                                   "test_with_label.txt" if os.path.exists(test_out) else ""]:
        if rel:
            print(f"    {rel}")


if __name__ == "__main__":
    main()
