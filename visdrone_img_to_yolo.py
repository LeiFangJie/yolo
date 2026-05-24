import os
from pathlib import Path
from PIL import Image

# ==================== 配置 ====================
BASE_DIR = Path(r"D:\FAFU_work\yolo\datasets\Visdrone\img")  # ← 改成你的实际路径

VISDRONE_LABELS = BASE_DIR / "labels"      # 原始 VisDrone 标注（含 test/train/val 子目录）
IMAGES_DIR = BASE_DIR / "images"           # 对应图片（含 test/train/val 子目录）
YOLO_LABELS = BASE_DIR / "labels_yolo"     # 输出 YOLO 格式（同样含 test/train/val 子目录）

KEEP_OTHERS = False  # False=10类(去掉others)；True=11类(保留others)

# ==================== 转换 ====================
def convert():
    print(f"[*] 工作目录: {BASE_DIR}")
    
    if not VISDRONE_LABELS.exists():
        print(f"[X] 错误：标签目录不存在: {VISDRONE_LABELS}")
        return
    if not IMAGES_DIR.exists():
        print(f"[X] 错误：图片目录不存在: {IMAGES_DIR}")
        return

    # 递归查找所有 .txt 文件
    txt_files = sorted(VISDRONE_LABELS.rglob("*.txt"))
    print(f"[*] 找到 {len(txt_files)} 个 txt 文件")
    
    if len(txt_files) == 0:
        print("[!] labels 目录下（含子目录）没有 .txt 文件")
        return

    ok_count = 0
    empty_count = 0
    skip_count = 0

    for txt_path in txt_files:
        # 计算相对路径，保持目录结构
        rel_path = txt_path.relative_to(VISDRONE_LABELS)
        stem = txt_path.stem
        
        # 在 images 下按相同相对路径找图片
        # 例如 labels/train/00001.txt -> images/train/00001.jpg
        img_rel_dir = rel_path.parent
        img_dir = IMAGES_DIR / img_rel_dir
        
        # 尝试多种图片后缀
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG', '.bmp']:
            candidate = img_dir / (stem + ext)
            if candidate.exists():
                img_path = candidate
                break
        
        if img_path is None:
            # 再试试不区分大小写全遍历（兼容奇怪命名）
            if img_dir.exists():
                for f in img_dir.iterdir():
                    if f.stem.lower() == stem.lower() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        img_path = f
                        break
            
            if img_path is None:
                print(f"[!] 跳过 {rel_path}: 在 {img_dir} 中找不到对应图片")
                skip_count += 1
                continue

        # 读取图像尺寸
        try:
            img_w, img_h = Image.open(img_path).size
        except Exception as e:
            print(f"[!] 跳过 {rel_path}: 读图失败 ({e})")
            skip_count += 1
            continue

        dw, dh = 1.0 / img_w, 1.0 / img_h

        lines = []
        valid_boxes = 0
        ignored = 0
        others_skipped = 0

        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
        except Exception as e:
            print(f"[!] 跳过 {rel_path}: 读 txt 失败 ({e})")
            skip_count += 1
            continue

        for row in content.splitlines():
            row = row.strip()
            if not row:
                continue
            parts = row.split(',')
            if len(parts) < 6:
                continue

            try:
                x, y, w, h = map(int, parts[:4])
                score = int(parts[4])
                category = int(parts[5])
            except ValueError:
                continue

            # 1. 跳过 ignored regions（score=0）
            if score == 0:
                ignored += 1
                continue

            # 2. 类别过滤
            if category == 11 and not KEEP_OTHERS:
                others_skipped += 1
                continue
            if category < 1 or category > 11:
                continue

            cls = category - 1

            # 3. 坐标转换：左上角像素 -> 归一化中心点
            x_c = (x + w / 2.0) * dw
            y_c = (y + h / 2.0) * dh
            w_n = w * dw
            h_n = h * dh

            # 裁剪到 [0,1]
            x_c = max(0.0, min(1.0, x_c))
            y_c = max(0.0, min(1.0, y_c))
            w_n = max(0.0, min(1.0, w_n))
            h_n = max(0.0, min(1.0, h_n))

            lines.append(f"{cls} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n")
            valid_boxes += 1

        # 保持相同的子目录结构输出
        out_path = YOLO_LABELS / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)

        if valid_boxes > 0:
            ok_count += 1
        else:
            empty_count += 1
            if ignored > 0 or others_skipped > 0:
                print(f"[!] 警告 {rel_path}: 无有效框 (ignored={ignored}, others={others_skipped})")

    print("\n" + "="*50)
    print(f"[✓] 完成统计:")
    print(f"    - 成功写入有效标签: {ok_count} 个")
    print(f"    - 转换后为空文件:   {empty_count} 个")
    print(f"    - 跳过/失败:        {skip_count} 个")
    print(f"    - 输出目录:         {YOLO_LABELS}")
    print(f"    - 类别模式:         {'11类(含others)' if KEEP_OTHERS else '10类(去掉others)'}")

if __name__ == "__main__":
    convert()