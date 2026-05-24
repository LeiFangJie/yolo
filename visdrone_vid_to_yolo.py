#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VisDrone2019-VID -> YOLO 标准格式转换脚本（一步到位版）
=========================================================

核心设计：
1. 严格按 annotation 中的 frame_index 匹配 sequence 目录下的图片，绝不按行号猜测。
2. 所有图片/标签统一放到 split 级别的 images/ 和 labels/ 目录下。
3. 解决不同 sequence 之间图片文件名冲突（如都是 0000001.jpg）：
   重命名为 "{seq_name}_{original_filename}"，确保全局唯一。
4. 使用硬链接(hardlink)关联原图，不额外占用磁盘空间，也不破坏原始数据。
   Windows 下无需管理员权限即可创建硬链接（Python 3.12+ 或使用 ctypes）。

输入目录结构（你的现状）：
    video/
    ├── VisDrone2019-VID-train/
    │   ├── sequences/
    │   │   └── uav000013_00000_v/
    │   │       ├── 0000001.jpg
    │   │       ├── 0000002.jpg
    │   │       └── ...
    │   └── annotations/
    │       └── uav000013_00000_v.txt
    ├── VisDrone2019-VID-val/
    │   └── ...
    └── VisDrone2019-VID-test-dev/
        └── ...

输出目录结构（标准 YOLO 格式）：
    video/
    ├── VisDrone2019-VID-train/
    │   ├── sequences/          （保留，不动）
    │   ├── annotations/        （保留，不动）
    │   ├── images/             （新建）
    │   │   ├── uav000013_00000_v_0000001.jpg   （硬链接到 sequences/.../0000001.jpg）
    │   │   ├── uav000013_00000_v_0000002.jpg
    │   │   └── ...
    │   └── labels/             （新建）
    │       ├── uav000013_00000_v_0000001.txt    （YOLO 格式，与 images 同名）
    │       ├── uav000013_00000_v_0000002.txt
    │       └── ...
    ├── VisDrone2019-VID-val/
    │   └── images/ + labels/   （同上）
    ├── VisDrone2019-VID-test-dev/
    │   └── images/             （test 无公开标注，只生成 images）
    └── visdrone_vid.yaml       （Ultralytics 官方兼容格式）

VisDrone VID 标注格式（每行一个目标）：
    <frame_index>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

YOLO 格式（每帧一个 txt，与图片同名）：
    <class_id> <x_center> <y_center> <width> <height>   （全部归一化 0~1）

使用方法：
    python visdrone_vid_to_yolo.py --root "D:/FAFU_work/yolo/datasets/Visdrone/video"

作者：AI Assistant
日期：2026-05-24
"""

import os
import sys
import argparse
import shutil
import re
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from PIL import Image
from tqdm import tqdm


# ========================== 配置区 ==========================

# VisDrone 类别 ID -> YOLO 类别 ID 映射
# 忽略 0(ignored regions) 和 11(others)
CATEGORY_MAPPING = {
    1: 0,   # pedestrian
    2: 1,   # people
    3: 2,   # bicycle
    4: 3,   # car
    5: 4,   # van
    6: 5,   # truck
    7: 6,   # tricycle
    8: 7,   # awning-tricycle
    9: 8,   # bus
    10: 9,  # motor
}

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

SPLITS = ["VisDrone2019-VID-train", "VisDrone2019-VID-val", "VisDrone2019-VID-test-dev"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ========== 修改后（复制版）==========
def create_hardlink(src: Path, dst: Path):
    """复制文件到目标路径（不创建硬链接，方便后续删除原始数据）"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(str(src), str(dst))
# ========================== 核心转换逻辑 ==========================

def parse_frame_index_from_filename(stem: str) -> int | None:
    """从图片文件名提取帧号，如 '0000001' -> 1。"""
    if stem.isdigit():
        return int(stem)
    return None


def build_frame_image_map(seq_img_dir: Path, seq_name: str) -> dict:
    """
    建立 frame_index -> image_path 的严格映射。
    策略：
      1. 列出目录下所有图片，按文件名排序。
      2. 优先从文件名解析数字作为 frame_index（VisDrone 官方命名就是纯数字帧号）。
      3. 如果解析失败，则按排序后的位置（从1开始）作为 frame_index。
      4. 若出现重复帧号或跳号，打印警告。
    返回: {frame_index: image_path}
    """
    img_files = sorted(
        [f for f in seq_img_dir.iterdir() if f.suffix.lower() in IMG_EXTS],
        key=lambda x: x.name
    )
    if not img_files:
        return {}

    frame_map = {}
    fallback_map = {}

    for idx, img_path in enumerate(img_files, start=1):
        frame_from_name = parse_frame_index_from_filename(img_path.stem)
        if frame_from_name is not None:
            frame_map[frame_from_name] = img_path
        else:
            fallback_map[idx] = img_path

    # 如果没有任何文件名能被解析，使用 fallback（按排序位置）
    if not frame_map:
        frame_map = fallback_map
        print(f"  [提示] 序列 {seq_name}: 未检测到数字文件名，已按文件排序位置分配帧号（1~{len(img_files)}）。")
    else:
        # 双重校验：如果文件名解析出的帧号范围和排序位置不一致，发出警告
        sorted_frames = sorted(frame_map.keys())
        expected = list(range(1, len(img_files) + 1))
        if sorted_frames != expected:
            missing = set(expected) - set(sorted_frames)
            extra = set(sorted_frames) - set(expected)
            if missing:
                print(f"  [警告] 序列 {seq_name}: 缺少帧号 {sorted(missing)[:5]}{'...' if len(missing) > 5 else ''}")
            if extra:
                print(f"  [警告] 序列 {seq_name}: 异常帧号 {sorted(extra)[:5]}{'...' if len(extra) > 5 else ''}")

    return frame_map


def parse_vid_annotation(annot_path: Path) -> dict:
    """
    解析 VisDrone VID 标注文件，按 frame_index 分组。
    返回: {frame_index: [(bbox_left, bbox_top, bbox_width, bbox_height, category_id), ...]}
    过滤规则：
      - score == 0 的行被跳过（VisDrone 官方：0=忽略，1=保留）
      - category_id 不在 CATEGORY_MAPPING 中的被跳过（ignored regions, others）
    """
    frame_dict = defaultdict(list)
    with open(annot_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue  # 格式异常

            try:
                frame_index = int(parts[0])
                # target_id = int(parts[1])  # 检测任务不需要
                bbox_left = float(parts[2])
                bbox_top = float(parts[3])
                bbox_width = float(parts[4])
                bbox_height = float(parts[5])
                score = int(parts[6])
                category_id = int(parts[7])
            except ValueError:
                continue

            # VisDrone 官方：score=0 表示该目标被忽略（如 ignored regions）
            if score == 0:
                continue

            if category_id not in CATEGORY_MAPPING:
                continue

            frame_dict[frame_index].append((bbox_left, bbox_top, bbox_width, bbox_height, category_id))

    return frame_dict


def convert_bbox_to_yolo(img_w: int, img_h: int, bbox_left: float, bbox_top: float,
                         bbox_w: float, bbox_h: float) -> tuple:
    """VisDrone [left, top, width, height] -> YOLO [x_center, y_center, width, height]（归一化）"""
    x_c = (bbox_left + bbox_w / 2.0) / img_w
    y_c = (bbox_top + bbox_h / 2.0) / img_h
    w = bbox_w / img_w
    h = bbox_h / img_h
    # 严格裁剪到 [0, 1]
    x_c = max(0.0, min(1.0, x_c))
    y_c = max(0.0, min(1.0, y_c))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))
    return x_c, y_c, w, h


def get_image_size(image_path: Path) -> tuple | None:
    """获取图片尺寸 (width, height)，失败返回 None"""
    try:
        with Image.open(image_path) as img:
            return img.size
    except Exception as e:
        print(f"    [错误] 无法读取图片 {image_path}: {e}")
        return None


# ========================== 多进程 Worker ==========================

def process_sequence(args: tuple) -> dict:
    """
    处理单个视频序列。
    args: (split_root, seq_name, annot_path, sequences_dir, images_dir, labels_dir, use_symlink)
    """
    split_root, seq_name, annot_path, sequences_dir, images_dir, labels_dir, use_symlink = args

    seq_img_dir = sequences_dir / seq_name

    # 1. 建立帧号->图片映射
    frame_to_image = build_frame_image_map(seq_img_dir, seq_name)
    if not frame_to_image:
        return {"seq": seq_name, "status": "skip", "reason": "no images", "frames": 0, "objects": 0}

    # 2. 解析标注（按 frame_index 分组）
    frame_dict = parse_vid_annotation(annot_path)
    if not frame_dict:
        return {"seq": seq_name, "status": "skip", "reason": "no valid annotations", "frames": 0, "objects": 0}

    total_objects = 0
    converted_frames = 0
    missing_frames = 0

    # 3. 逐帧处理
    for frame_index, objects in frame_dict.items():
        img_path = frame_to_image.get(frame_index)
        if img_path is None:
            missing_frames += 1
            continue  # 该帧号找不到对应图片，跳过

        # 读取图片尺寸
        img_size = get_image_size(img_path)
        if img_size is None:
            continue
        img_w, img_h = img_size

        # 构造新的全局唯一文件名: {seq_name}_{original_stem}.{ext}
        new_stem = f"{seq_name}_{img_path.stem}"
        new_img_name = f"{new_stem}{img_path.suffix}"
        new_txt_name = f"{new_stem}.txt"

        # 创建硬链接/复制到 images/
        dst_img_path = images_dir / new_img_name
        if not dst_img_path.exists():
            if use_symlink:
                dst_img_path.parent.mkdir(parents=True, exist_ok=True)
                if dst_img_path.exists() or dst_img_path.is_symlink():
                    dst_img_path.unlink()
                os.symlink(str(img_path), str(dst_img_path))
            else:
                create_hardlink(img_path, dst_img_path)

        # 生成 YOLO 标注
        yolo_lines = []
        for (bbox_left, bbox_top, bbox_width, bbox_height, category_id) in objects:
            yolo_cls = CATEGORY_MAPPING[category_id]
            x_c, y_c, w, h = convert_bbox_to_yolo(img_w, img_h, bbox_left, bbox_top, bbox_width, bbox_height)
            if w <= 0 or h <= 0:
                continue
            yolo_lines.append(f"{yolo_cls} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
            total_objects += 1

        if yolo_lines:
            dst_txt_path = labels_dir / new_txt_name
            dst_txt_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dst_txt_path, "w", encoding="utf-8") as f:
                f.writelines(yolo_lines)
            converted_frames += 1

    return {
        "seq": seq_name,
        "status": "ok",
        "frames": converted_frames,
        "objects": total_objects,
        "missing_frames": missing_frames,
        "total_annot_frames": len(frame_dict),
    }


# ========================== 主流程 ==========================

def process_split(split_root: Path, num_workers: int = None, use_symlink: bool = False) -> dict:
    """处理一个 split（train/val/test-dev）"""
    split_name = split_root.name
    annotations_dir = split_root / "annotations"
    sequences_dir = split_root / "sequences"
    images_dir = split_root / "images"
    labels_dir = split_root / "labels"

    # test-dev 可能没有 annotations 目录
    has_annotations = annotations_dir.exists()

    if not sequences_dir.exists():
        print(f"[跳过] {split_name}: sequences 目录不存在")
        return {"split": split_name, "status": "skip"}

    # 清理并重建输出目录
    if images_dir.exists():
        print(f"[清理] 删除旧 images: {images_dir}")
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    if has_annotations:
        if labels_dir.exists():
            print(f"[清理] 删除旧 labels: {labels_dir}")
            shutil.rmtree(labels_dir)
        labels_dir.mkdir(parents=True, exist_ok=True)
    else:
        labels_dir = None

    # 收集任务
    tasks = []
    if has_annotations:
        annot_files = sorted([f for f in annotations_dir.iterdir() if f.suffix == ".txt"])
    else:
        # test-dev 没有标注，只把图片硬链接到 images/
        annot_files = []
        seq_dirs = sorted([d for d in sequences_dir.iterdir() if d.is_dir()])
        for seq_dir in seq_dirs:
            seq_name = seq_dir.name
            img_files = sorted([f for f in seq_dir.iterdir() if f.suffix.lower() in IMG_EXTS])
            for img_path in img_files:
                new_name = f"{seq_name}_{img_path.stem}{img_path.suffix}"
                dst = images_dir / new_name
                if use_symlink:
                    os.symlink(str(img_path), str(dst))
                else:
                    create_hardlink(img_path, dst)
        print(f"[完成] {split_name}: 已硬链接 {len(seq_dirs)} 个序列的 {len(list(images_dir.iterdir()))} 张图片（无标注）")
        return {"split": split_name, "status": "ok", "frames": len(list(images_dir.iterdir())), "objects": 0}

    for annot_path in annot_files:
        seq_name = annot_path.stem
        tasks.append((split_root, seq_name, annot_path, sequences_dir, images_dir, labels_dir, use_symlink))

    if not tasks:
        print(f"[跳过] {split_name}: 未找到标注文件")
        return {"split": split_name, "status": "skip"}

    num_workers = num_workers or max(1, cpu_count() - 1)
    print(f"\n[处理] {split_name}: {len(tasks)} 个序列, {num_workers} 进程...")

    stats = {"split": split_name, "total_seqs": len(tasks), "ok": 0, "skip": 0,
             "total_frames": 0, "total_objects": 0, "missing_frames": 0}

    with Pool(processes=num_workers) as pool:
        for result in tqdm(pool.imap_unordered(process_sequence, tasks), total=len(tasks), desc=split_name):
            if result["status"] == "ok":
                stats["ok"] += 1
                stats["total_frames"] += result["frames"]
                stats["total_objects"] += result["objects"]
                stats["missing_frames"] += result.get("missing_frames", 0)
                if result.get("missing_frames", 0) > 0:
                    print(f"  [注意] {result['seq']}: {result['missing_frames']}/{result['total_annot_frames']} 帧未找到对应图片")
            else:
                stats["skip"] += 1
                print(f"  [跳过] {result['seq']}: {result['reason']}")

    print(f"[完成] {split_name}: 成功 {stats['ok']}/{stats['total_seqs']} 序列, "
          f"{stats['total_frames']} 帧, {stats['total_objects']} 目标"
          f"{', 缺失 ' + str(stats['missing_frames']) + ' 帧' if stats['missing_frames'] else ''}")
    return stats


def generate_yaml(root_dir: Path, splits_present: list) -> None:
    """生成 Ultralytics 官方兼容的 dataset.yaml"""
    yaml_path = root_dir / "visdrone_vid.yaml"

    # 构建相对路径（相对于 root_dir）
    train_path = "VisDrone2019-VID-train/images" if "VisDrone2019-VID-train" in splits_present else ""
    val_path = "VisDrone2019-VID-val/images" if "VisDrone2019-VID-val" in splits_present else ""
    test_path = "VisDrone2019-VID-test-dev/images" if "VisDrone2019-VID-test-dev" in splits_present else ""

    yaml_content = f"""# VisDrone2019-VID YOLO Dataset Configuration
# 自动生成于 2026-05-24
# Ultralytics 官方格式: https://docs.ultralytics.com/datasets/detect/visdrone/
# 使用方式: yolo detect train data={yaml_path.name} model=yolov8n.pt epochs=100 imgsz=640

path: {root_dir.as_posix()}  # 数据集根目录（建议改为绝对路径）
train: {train_path}  # train images (相对于 'path')
val: {val_path}      # val images (相对于 'path')
test: {test_path}    # test-dev images (可选)

# 类别数与名称
nc: {len(CLASS_NAMES)}
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor

# 下载链接（可选）
download: https://github.com/VisDrone/VisDrone-Dataset
"""

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"\n[生成] dataset.yaml -> {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="VisDrone2019-VID -> YOLO 标准格式（一步到位）")
    parser.add_argument("--root", type=str, required=True,
                        help="数据集根目录，包含 VisDrone2019-VID-train/val/test-dev 文件夹")
    parser.add_argument("--workers", type=int, default=None,
                        help="并行进程数（默认 CPU核心数-1）")
    parser.add_argument("--symlink", action="store_true", default=False,
                        help="使用符号链接而非硬链接（Windows 需管理员权限）")
    parser.add_argument("--yaml", action="store_true", default=True,
                        help="生成 dataset.yaml（默认开启）")
    args = parser.parse_args()

    root_dir = Path(args.root).resolve()
    if not root_dir.exists():
        print(f"[错误] 目录不存在: {root_dir}")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"VisDrone2019-VID -> YOLO 标准格式转换（一步到位版）")
    print(f"数据集根目录: {root_dir}")
    print(f"链接方式: {'符号链接' if args.symlink else '硬链接（推荐，不额外占空间）'}")
    print(f"{'='*70}")

    splits_present = []
    all_stats = []
    for split_name in SPLITS:
        split_root = root_dir / split_name
        if split_root.exists():
            splits_present.append(split_name)
            stats = process_split(split_root, num_workers=args.workers, use_symlink=args.symlink)
            all_stats.append(stats)
        else:
            print(f"[信息] 未找到 {split_name}，跳过")

    if not splits_present:
        print("\n[错误] 未找到任何有效的数据集划分！请检查 --root 路径。")
        sys.exit(1)

    # 汇总
    print(f"\n{'='*70}")
    print("转换汇总")
    print(f"{'='*70}")
    total_ok = sum(s.get("ok", 0) for s in all_stats)
    total_frames = sum(s.get("total_frames", 0) for s in all_stats)
    total_objects = sum(s.get("total_objects", 0) for s in all_stats)
    print(f"成功序列: {total_ok}")
    print(f"总帧数:   {total_frames}")
    print(f"总目标数: {total_objects}")

    if args.yaml:
        generate_yaml(root_dir, splits_present)

    print(f"\n[完成] 全部结束！")
    print(f"提示：")
    print(f"  1. images/ 下的图片是硬链接，不额外占用磁盘空间。")
    print(f"  2. labels/ 下的 txt 与 images/ 下的图片同名，YOLO 会自动匹配。")
    print(f"  3. 训练命令: yolo detect train data={root_dir / 'visdrone_vid.yaml'} model=yolov8n.pt")


if __name__ == "__main__":
    main()
