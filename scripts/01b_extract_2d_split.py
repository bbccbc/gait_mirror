"""
scripts/01b_extract_2d_split.py
Thử nghiệm trích xuất 2D tách riêng người thật và người ảo (gương) trên nhánh độc lập,
tái sử dụng trực tiếp các module của pipeline gốc mà không sửa file hiện có.

Các chế độ (--split_mode):
  none   : Chạy đúng luồng gốc toàn khung hình (dùng để kiểm chứng sai lệch < 1 px).
  noflip : Dựng ROI bám theo từng người (làm mượt qua thời gian), crop riêng người thật
           và người ảo rồi chạy ViTPose độc lập cho từng người.
  flip   : Như noflip, nhưng lật ngang crop người ảo trước khi suy luận để detector nhìn
           đúng chiều giải phẫu, sau đó lật ngược tọa độ và hoán nhãn L/R về quy ước raw
           để 03_reconstruct_dlt.py --hypothesis swap hoạt động giữ nguyên.

Thay đổi so với bản trước:
  - Kiểm tra "mất dấu" dựa trên toàn bộ keypoint thay vì chỉ keypoint 0.
  - ROI chỉ nội suy qua khoảng mất dấu <= max_gap khung; khoảng dài hơn để NaN (bỏ qua crop).
  - ROI dựng bằng bbox bền vững (loại keypoint outlier) thay vì min/max thô.
  - bbox gốc của Pass 1 được GIỮ NGUYÊN; ROI lưu ở key riêng (real_roi, mirror_roi).
  - Ghi nguồn dữ liệu từng khung (pass2_src_real/mirror: 0=crop, 1=fallback Pass 1, 2=thiếu)
    và thêm flag vào flags_per_frame.
  - Bỏ qua crop quá nhỏ; chặn lỗi index khi số khung thực tế khác metadata.
  - Chế độ flip bù lệch hệ thống ~0.0101*h_crop px theo trục x (--flip_shift_ratio).
  - Loại kết quả crop nếu tâm người phát hiện lệch quá xa tâm ROI (chống bắt nhầm người kia).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.ndimage import median_filter
from tqdm import tqdm

from gaitmirror.detection.person_yolo import PersonDetectorYOLO
from gaitmirror.gait.filters import filter_keypoints_pipeline
from gaitmirror.io.storage import save_assigned_2d
from gaitmirror.io.video_reader import VideoReader
from gaitmirror.pose.assign_flip import clean_and_associate, drop_bystanders_frame
from gaitmirror.pose.vitpose_infer import ViTPoseInference

# ---------------------------------------------------------------------------
# Nạp hàm & hằng số từ scripts/01_extract_2d.py bằng importlib (không copy code)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_MOD01_PATH = _SCRIPT_DIR / "01_extract_2d.py"
_SPEC = importlib.util.spec_from_file_location("extract_2d_base", _MOD01_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Không thể nạp {_MOD01_PATH}")
_MOD01 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD01)

NUM_KPTS_OUT: int = _MOD01.NUM_KPTS_OUT
KEYPOINT_FORMAT: str = _MOD01.KEYPOINT_FORMAT
_slice_kpts = _MOD01._slice_kpts
_match_kpts_to_bboxes = _MOD01._match_kpts_to_bboxes

# Cặp hoán đổi Trái/Phải chuẩn cho 23 điểm (COCO-17 + 6 điểm bàn chân)
DEFAULT_LR_PAIRS: List[Tuple[int, int]] = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
    (13, 14), (15, 16), (17, 20), (18, 21), (19, 22),
]

# Mã nguồn dữ liệu của từng khung ở Pass 2
SRC_CROP = 0       # lấy từ kết quả crop
SRC_FALLBACK = 1   # crop thất bại, dùng lại kết quả Pass 1
SRC_MISSING = 2    # không có dữ liệu nào


def _swap_lr_23(kpts_23: np.ndarray) -> np.ndarray:
    """Hoán đổi nhãn Trái/Phải trên mảng (23, 3) để khớp quy ước raw của bước 03."""
    out = kpts_23.copy()
    for l_idx, r_idx in DEFAULT_LR_PAIRS:
        out[[l_idx, r_idx]] = out[[r_idx, l_idx]]
    return out


def _robust_bbox(pts: np.ndarray, k: float = 3.0) -> np.ndarray:
    """
    bbox [x0, y0, x1, y1] từ tập điểm, loại các điểm xa tâm median hơn k lần
    khoảng cách median (chống một keypoint sai làm phình ROI).
    """
    med = np.median(pts, axis=0)
    d = np.linalg.norm(pts - med, axis=1)
    thr = k * max(float(np.median(d)), 1.0)
    keep = d <= thr
    if keep.sum() >= 4:
        pts = pts[keep]
    return np.array(
        [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
        dtype=np.float32,
    )


def _long_gap_mask(valid: np.ndarray, max_gap: int) -> np.ndarray:
    """True ở các khung thuộc đoạn mất dấu liên tiếp dài hơn max_gap (kể cả đầu/cuối video)."""
    T = len(valid)
    mask = np.zeros(T, dtype=bool)
    t = 0
    while t < T:
        if valid[t]:
            t += 1
            continue
        s = t
        while t < T and not valid[t]:
            t += 1
        if (t - s) > max_gap:
            mask[s:t] = True
    return mask


def _build_smoothed_rois(
    kpts_seq: np.ndarray,
    width: int,
    height: int,
    conf_thresh: float = 0.2,
    pad: float = 0.25,
    median_win: int = 9,
    max_gap: int = 15,
) -> np.ndarray:
    """
    Tính chuỗi ROI (T, 4) [x0, y0, x1, y1] bám theo từng người từ kết quả Pass 1.
    - bbox bền vững theo từng khung (loại keypoint outlier)
    - nội suy khoảng mất dấu ngắn (<= max_gap), khoảng dài để NaN
    - làm mượt bằng lọc trung vị, rồi pad và clip vào khung hình
    """
    T = len(kpts_seq)
    bb = np.full((T, 4), np.nan, dtype=np.float32)
    for t in range(T):
        valid = np.isfinite(kpts_seq[t, :, :2]).all(axis=1) & (kpts_seq[t, :, 2] >= conf_thresh)
        if valid.sum() >= 5:
            bb[t] = _robust_bbox(kpts_seq[t, valid, :2])

    frame_ok = np.isfinite(bb).all(axis=1)
    if not frame_ok.any():
        return bb  # toàn NaN

    long_gap = _long_gap_mask(frame_ok, max_gap)

    idx = np.flatnonzero(frame_ok)
    filled = np.empty_like(bb)
    for c in range(4):
        filled[:, c] = np.interp(np.arange(T), idx, bb[idx, c])

    win = max(int(median_win), 1)
    if win > 1:
        filled = median_filter(filled, size=(win, 1), mode="nearest")

    w = filled[:, 2] - filled[:, 0]
    h = filled[:, 3] - filled[:, 1]
    out = filled.copy()
    out[:, 0] = np.clip(filled[:, 0] - pad * w, 0, width - 1)
    out[:, 2] = np.clip(filled[:, 2] + pad * w, 0, width - 1)
    out[:, 1] = np.clip(filled[:, 1] - pad * h, 0, height - 1)
    out[:, 3] = np.clip(filled[:, 3] + pad * h, 0, height - 1)

    out[long_gap] = np.nan
    return out.astype(np.float32)


def _pick_best_crop_person(
    kpts_dict: Dict[int, np.ndarray],
    crop_w: int,
    crop_h: int,
    max_center_dist: float = 0.35,
) -> Optional[np.ndarray]:
    """
    Nếu trong vùng crop có nhiều hơn 1 người (do mép gương ở gần), chọn bộ keypoints
    có tâm gần tâm vùng crop nhất và độ tin cậy cao nhất.
    Loại hẳn các ứng viên có tâm lệch quá max_center_dist * đường chéo crop
    (thường là người khác lọt vào mép crop).
    """
    cands = [v for v in kpts_dict.values() if isinstance(v, np.ndarray)]
    if not cands:
        return None

    crop_center = np.array([crop_w / 2.0, crop_h / 2.0], dtype=np.float32)
    diag = max(float(np.hypot(crop_w, crop_h)), 1.0)

    best_kpts = None
    best_score = -float("inf")
    for kpts in cands:
        valid = np.isfinite(kpts[:, :2]).all(axis=1) & (kpts[:, 2] > 0.2)
        if valid.sum() < 4:
            continue
        center = np.median(kpts[valid, :2], axis=0)
        dist_norm = float(np.linalg.norm(center - crop_center)) / diag
        if dist_norm > max_center_dist:
            continue
        mean_conf = float(np.mean(kpts[valid, 2]))
        score = mean_conf - 1.5 * dist_norm
        if score > best_score:
            best_score = score
            best_kpts = kpts
    return best_kpts


def _full_frame_pass(
    video_path: str,
    detector: PersonDetectorYOLO,
    pose_estimator: ViTPoseInference,
    iou_thresh: float,
    ratio_thresh: float,
):
    """Chạy lượt quét toàn khung hình chuẩn (giống hệt 01_extract_2d.py)."""
    with VideoReader(video_path) as reader:
        meta = reader.get_metadata()
        T = meta.total_frames
        real_kpts_all = np.full((T, NUM_KPTS_OUT, 3), np.nan, dtype=np.float32)
        mirror_kpts_raw_all = np.full((T, NUM_KPTS_OUT, 3), np.nan, dtype=np.float32)
        real_bboxes_all = np.full((T, 4), np.nan, dtype=np.float32)
        mirror_bboxes_all = np.full((T, 4), np.nan, dtype=np.float32)
        torso_ratios_all = np.full((T,), np.nan, dtype=np.float32)
        flags_all: List[List[str]] = []

        for frame_idx, frame in tqdm(reader.frames(), total=T, desc="[Pass 1] Toàn khung"):
            if frame_idx >= T:
                break
            yolo_boxes = detector.detect(frame, max_persons=5)
            kpts_dict = pose_estimator.infer_frame(frame)
            kpts_list = [v for v in kpts_dict.values() if isinstance(v, np.ndarray)]
            bboxes = _match_kpts_to_bboxes(kpts_list, yolo_boxes)

            if len(kpts_list) < 2:
                flags_all.append(["THIEU_NGUOI"])
                continue

            selected_kpts, selected_bboxes, drop_flags = drop_bystanders_frame(
                kpts_list, bboxes, top_k=2
            )
            if len(selected_kpts) < 2:
                flags_all.append(drop_flags + ["THIEU_NGUOI"])
                continue

            frame_res, assoc_flags = clean_and_associate(
                selected_kpts[0],
                selected_kpts[1],
                selected_bboxes[0],
                selected_bboxes[1],
                iou_thresh=iou_thresh,
                ratio_thresh=ratio_thresh,
            )
            flags_all.append(drop_flags + assoc_flags)

            if frame_res is not None:
                real_kpts_all[frame_idx] = _slice_kpts(frame_res.real_kpts)
                mirror_kpts_raw_all[frame_idx] = _slice_kpts(frame_res.mirror_kpts_raw)
                real_bboxes_all[frame_idx] = frame_res.real_bbox
                mirror_bboxes_all[frame_idx] = frame_res.mirror_bbox
                torso_ratios_all[frame_idx] = frame_res.torso_ratio

    return (
        meta,
        real_kpts_all,
        mirror_kpts_raw_all,
        real_bboxes_all,
        mirror_bboxes_all,
        torso_ratios_all,
        flags_all,
    )


_TORSO_IDX = [5, 6, 11, 12]  # vai trái/phải, hông trái/phải (COCO)


def _torso_len(kpts: np.ndarray, conf: float = 0.2) -> float:
    """Độ dài thân (trung điểm vai -> trung điểm hông); NaN nếu thiếu điểm."""
    k = kpts[_TORSO_IDX]
    if not (np.isfinite(k[:, :2]).all() and (k[:, 2] >= conf).all()):
        return float("nan")
    sh = 0.5 * (kpts[5, :2] + kpts[6, :2])
    hip = 0.5 * (kpts[11, :2] + kpts[12, :2])
    return float(np.linalg.norm(sh - hip))


def _bbox_from_kpts(kpts: np.ndarray, conf: float = 0.2) -> Optional[np.ndarray]:
    """bbox bám sát từ keypoint hợp lệ; None nếu có < 5 điểm."""
    valid = np.isfinite(kpts[:, :2]).all(axis=1) & (kpts[:, 2] >= conf)
    if valid.sum() < 5:
        return None
    return _robust_bbox(kpts[valid, :2])


def _roi_to_int_box(
    roi: np.ndarray, width: int, height: int, min_size: int
) -> Optional[Tuple[int, int, int, int]]:
    """Đổi ROI float sang box nguyên hợp lệ; trả None nếu quá nhỏ hoặc suy biến."""
    if not np.isfinite(roi).all():
        return None
    x0, y0, x1, y1 = [int(round(c)) for c in roi]
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, width), min(y1, height)
    if (x1 - x0) < min_size or (y1 - y0) < min_size:
        return None
    return x0, y0, x1, y1


def run_split_pipeline(
    video_path: str,
    split_mode: str = "noflip",
    raw_output_dir: Optional[str] = None,
    filtered_output_dir: Optional[str] = None,
    yolo_weight: str = "yolo26n.pt",
    vitpose_weight: str = "vitpose_b_wholebody.pth",
    device: str = "cuda:0",
    iou_thresh: float = 0.15,
    ratio_thresh: float = 0.95,
    pad: float = 0.25,
    median_win: int = 9,
    max_gap: int = 15,
    min_crop: int = 32,
    flip_shift_ratio: float = 0.0101,
    filter_cutoff: float = 6.0,
    filter_conf: float = 0.3,
) -> Tuple[str, str]:
    """Thực thi trích xuất 2D theo chế độ split_mode và xuất cả raw + filtered .npz."""
    if split_mode not in ("none", "noflip", "flip"):
        raise ValueError(f"split_mode không hợp lệ: {split_mode}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    if raw_output_dir is None:
        raw_output_dir = f"data/interim/assigned_2d_split_{split_mode}"
    if filtered_output_dir is None:
        filtered_output_dir = f"data/processed/split_{split_mode}"

    os.makedirs(raw_output_dir, exist_ok=True)
    os.makedirs(filtered_output_dir, exist_ok=True)

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA không khả dụng, chuyển sang CPU.")
        device = "cpu"

    print(f"--- PIPELINE 01b [split_mode={split_mode}] ({device}) ---")
    detector = PersonDetectorYOLO(model_weight=yolo_weight, device=device)
    pose_estimator = ViTPoseInference(
        model_weight=vitpose_weight, yolo_weight=yolo_weight, device=device
    )

    (
        meta,
        real_kpts_all,
        mirror_kpts_raw_all,
        real_bboxes_all,
        mirror_bboxes_all,
        torso_ratios_all,
        flags_all,
    ) = _full_frame_pass(
        video_path=video_path,
        detector=detector,
        pose_estimator=pose_estimator,
        iou_thresh=iou_thresh,
        ratio_thresh=ratio_thresh,
    )
    T = meta.total_frames

    # Đảm bảo flags_all có đúng T phần tử để gắn flag Pass 2 theo chỉ số khung
    flags_all = [list(f) for f in flags_all][:T]
    flags_all += [[] for _ in range(T - len(flags_all))]

    extra_payload: Dict[str, np.ndarray] = {}

    # Pass 2: Nếu split_mode != 'none', crop riêng từng người và detect độc lập
    if split_mode in ("noflip", "flip"):
        bb_real = _build_smoothed_rois(
            real_kpts_all, meta.width, meta.height, pad=pad, median_win=median_win, max_gap=max_gap
        )
        bb_mir = _build_smoothed_rois(
            mirror_kpts_raw_all, meta.width, meta.height, pad=pad, median_win=median_win, max_gap=max_gap
        )

        split_real = np.full((T, NUM_KPTS_OUT, 3), np.nan, dtype=np.float32)
        split_mir = np.full((T, NUM_KPTS_OUT, 3), np.nan, dtype=np.float32)

        with VideoReader(video_path) as reader:
            for frame_idx, frame in tqdm(
                reader.frames(), total=T, desc=f"[Pass 2] Crop [{split_mode}]"
            ):
                if frame_idx >= T:
                    break

                # 1. Người thật (không lật)
                box = _roi_to_int_box(bb_real[frame_idx], meta.width, meta.height, min_crop)
                if box is not None:
                    x0, y0, x1, y1 = box
                    crop_r = np.ascontiguousarray(frame[y0:y1, x0:x1])
                    kr_full = _pick_best_crop_person(
                        pose_estimator.infer_frame(crop_r), crop_r.shape[1], crop_r.shape[0]
                    )
                    if kr_full is not None:
                        kr = _slice_kpts(kr_full).copy()
                        kr[:, 0] += x0
                        kr[:, 1] += y0
                        split_real[frame_idx] = kr

                # 2. Người ảo trong gương (noflip hoặc flip)
                box = _roi_to_int_box(bb_mir[frame_idx], meta.width, meta.height, min_crop)
                if box is not None:
                    x0, y0, x1, y1 = box
                    crop_m = frame[y0:y1, x0:x1]
                    w_c, h_c = crop_m.shape[1], crop_m.shape[0]
                    if split_mode == "flip":
                        crop_m = crop_m[:, ::-1]
                    crop_m = np.ascontiguousarray(crop_m)

                    km_full = _pick_best_crop_person(
                        pose_estimator.infer_frame(crop_m), w_c, h_c
                    )
                    if km_full is not None:
                        km = _slice_kpts(km_full).copy()
                        if split_mode == "flip":
                            km[:, 0] = (w_c - 1.0) - km[:, 0]
                            # Bù lệch hệ thống của ViTPose khi suy luận trên ảnh lật
                            # (đo: x lệch ~ -0.0101 * chiều cao crop, ở pad=0.25).
                            km[:, 0] += flip_shift_ratio * h_c
                            km = _swap_lr_23(km)
                        km[:, 0] += x0
                        km[:, 1] += y0
                        split_mir[frame_idx] = km

        # Khung crop mất dấu hoàn toàn (tất cả keypoint NaN) -> fallback Pass 1
        miss_r = np.isnan(split_real[..., :2]).all(axis=(1, 2))
        miss_m = np.isnan(split_mir[..., :2]).all(axis=(1, 2))
        split_real[miss_r] = real_kpts_all[miss_r]
        split_mir[miss_m] = mirror_kpts_raw_all[miss_m]

        def _source_codes(missed: np.ndarray, merged: np.ndarray) -> np.ndarray:
            src = np.full((T,), SRC_CROP, dtype=np.int8)
            still_missing = np.isnan(merged[..., :2]).all(axis=(1, 2))
            src[missed] = SRC_FALLBACK
            src[missed & still_missing] = SRC_MISSING
            return src

        src_real = _source_codes(miss_r, split_real)
        src_mir = _source_codes(miss_m, split_mir)

        # Ghi flag để downstream biết khung nào đến từ fallback / được cứu lại
        for t in range(T):
            if src_real[t] == SRC_FALLBACK:
                flags_all[t].append("FALLBACK_PASS1_REAL")
            if src_mir[t] == SRC_FALLBACK:
                flags_all[t].append("FALLBACK_PASS1_MIRROR")
            if "THIEU_NGUOI" in flags_all[t] and src_real[t] == SRC_CROP and src_mir[t] == SRC_CROP:
                flags_all[t].append("RECOVERED_PASS2")

        n_fb_r, n_fb_m = int((src_real == SRC_FALLBACK).sum()), int((src_mir == SRC_FALLBACK).sum())
        print(f"[Pass 2] fallback Pass 1: real={n_fb_r}/{T}, mirror={n_fb_m}/{T}")

        # Bù torso_ratio và bbox CHỈ cho khung Pass 1 để trống (NaN), không ghi đè giá trị Pass 1.
        # Lưu mask để downstream phân biệt bbox YOLO với bbox suy từ keypoint.
        bbox_kp_real = np.zeros((T,), dtype=bool)
        bbox_kp_mir = np.zeros((T,), dtype=bool)
        n_torso = 0
        for t in range(T):
            if np.isnan(torso_ratios_all[t]):
                lr, lm = _torso_len(split_real[t]), _torso_len(split_mir[t])
                if np.isfinite(lr) and np.isfinite(lm) and lr > 1e-3 and lm > 1e-3:
                    torso_ratios_all[t] = lm / lr
                    n_torso += 1
            if np.isnan(real_bboxes_all[t]).any() and src_real[t] == SRC_CROP:
                b = _bbox_from_kpts(split_real[t])
                if b is not None:
                    real_bboxes_all[t] = b
                    bbox_kp_real[t] = True
            if np.isnan(mirror_bboxes_all[t]).any() and src_mir[t] == SRC_CROP:
                b = _bbox_from_kpts(split_mir[t])
                if b is not None:
                    mirror_bboxes_all[t] = b
                    bbox_kp_mir[t] = True
        print(
            f"[Pass 2] bù torso_ratio={n_torso} khung, "
            f"bbox từ keypoint: real={int(bbox_kp_real.sum())}, mirror={int(bbox_kp_mir.sum())}"
        )

        real_kpts_all = split_real
        mirror_kpts_raw_all = split_mir
        # Khung có bbox YOLO ở Pass 1 giữ nguyên; ROI lưu ở key riêng.
        extra_payload["bbox_from_kpts_real"] = bbox_kp_real
        extra_payload["bbox_from_kpts_mirror"] = bbox_kp_mir
        extra_payload["real_roi"] = bb_real
        extra_payload["mirror_roi"] = bb_mir
        extra_payload["pass2_src_real"] = src_real
        extra_payload["pass2_src_mirror"] = src_mir

    # Lưu bản raw (.npz) đúng chuẩn save_assigned_2d
    video_stem = Path(video_path).stem
    raw_out_path = os.path.join(raw_output_dir, f"{video_stem}.npz")
    metadata_dict = {
        "video_path": video_path,
        "video_name": video_stem,
        "split_mode": split_mode,
        "fps": meta.fps,
        "total_frames": T,
        "width": meta.width,
        "height": meta.height,
        "duration_s": meta.duration_s,
        "is_cfr_standard": meta.is_cfr_standard,
        "iou_thresh": iou_thresh,
        "ratio_thresh": ratio_thresh,
        "num_keypoints": NUM_KPTS_OUT,
        "keypoint_format": KEYPOINT_FORMAT,
        "roi_pad": pad,
        "roi_median_win": median_win,
        "roi_max_gap": max_gap,
        "flip_shift_ratio": flip_shift_ratio if split_mode == "flip" else 0.0,
    }
    save_assigned_2d(
        output_path=raw_out_path,
        real_kpts=real_kpts_all,
        mirror_kpts_raw=mirror_kpts_raw_all,
        real_bboxes=real_bboxes_all,
        mirror_bboxes=mirror_bboxes_all,
        flags_per_frame=flags_all,
        torso_ratios=torso_ratios_all,
        metadata=metadata_dict,
    )

    # Bổ sung các key phụ (ROI, nguồn dữ liệu) vào file raw mà không đổi key chuẩn.
    # 03_reconstruct_dlt.py đọc data["fps"] ở top-level nên ghi sẵn các scalar metadata.
    with np.load(raw_out_path, allow_pickle=True) as z:
        payload = {k: z[k] for k in z.files}
    for key, val in (
        ("fps", np.float64(meta.fps)),
        ("total_frames", np.int64(T)),
        ("width", np.int64(meta.width)),
        ("height", np.int64(meta.height)),
        ("duration_s", np.float64(meta.duration_s)),
    ):
        payload.setdefault(key, val)
    payload.update(extra_payload)
    np.savez_compressed(raw_out_path, **payload)

    # Chạy bộ lọc chuẩn của repo (filter_keypoints_pipeline) -> *_filtered.npz
    real_filt, mask_real = filter_keypoints_pipeline(
        real_kpts_all, fs=float(meta.fps), cutoff=filter_cutoff, conf_thresh=filter_conf
    )
    mir_filt, mask_mir = filter_keypoints_pipeline(
        mirror_kpts_raw_all, fs=float(meta.fps), cutoff=filter_cutoff, conf_thresh=filter_conf
    )

    filt_out_path = os.path.join(filtered_output_dir, f"{video_stem}_filtered.npz")
    payload["real_kpts"] = real_filt.astype(np.float32)
    payload["mirror_kpts_raw"] = mir_filt.astype(np.float32)
    payload["interp_mask_real"] = mask_real
    payload["interp_mask_mirror"] = mask_mir
    np.savez_compressed(filt_out_path, **payload)

    print(f"Đã lưu raw:      {raw_out_path}")
    print(f"Đã lưu filtered: {filt_out_path}")
    return raw_out_path, filt_out_path


def _verify_against_ref(new_npz: str, ref_npz: str) -> None:
    """Kiểm tra sai lệch trung vị giữa --split_mode none và file .npz gốc."""
    with np.load(new_npz, allow_pickle=True) as zn, np.load(ref_npz, allow_pickle=True) as zr:
        for key in ("real_kpts", "mirror_kpts_raw"):
            if key not in zn.files or key not in zr.files:
                continue
            a = zn[key][..., :2].astype(float)
            b = zr[key][..., :2].astype(float)
            if a.shape != b.shape:
                raise AssertionError(f"Khác shape ở {key}: {a.shape} vs {b.shape}")
            ok = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1)
            diff = np.linalg.norm(a[ok] - b[ok], axis=-1)
            med = float(np.median(diff)) if len(diff) else float("nan")
            print(f"[VERIFY {key}] median |new - ref| = {med:.4f} px (yêu cầu < 1.0 px)")
            if not (med < 1.0):
                raise AssertionError(f"Sai lệch {key} vượt ngưỡng 1 px: {med:.4f} px")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích xuất 2D tách người thật/ảo (01b)")
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="noflip",
        choices=["none", "noflip", "flip"],
        help="none: luồng gốc; noflip: crop tách riêng; flip: crop + lật ngang ảnh gương",
    )
    parser.add_argument("--raw_output_dir", type=str, default=None)
    parser.add_argument("--filtered_output_dir", type=str, default=None)
    parser.add_argument("--yolo_weight", type=str, default="yolo26n.pt")
    parser.add_argument("--vitpose_weight", type=str, default="vitpose_b_wholebody.pth")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--iou_thresh", type=float, default=0.15)
    parser.add_argument("--ratio_thresh", type=float, default=0.95)
    parser.add_argument("--pad", type=float, default=0.25)
    parser.add_argument("--median_win", type=int, default=9)
    parser.add_argument(
        "--max_gap", type=int, default=15,
        help="Số khung mất dấu liên tiếp tối đa được nội suy ROI; dài hơn thì bỏ qua crop",
    )
    parser.add_argument(
        "--min_crop", type=int, default=32,
        help="Cạnh crop tối thiểu (px); nhỏ hơn thì bỏ qua khung đó",
    )
    parser.add_argument(
        "--flip_shift_ratio", type=float, default=0.0101,
        help="Hệ số bù x sau un-flip (nhân chiều cao crop). Đo ở pad=0.25; đặt 0 để tắt, "
             "hiệu chỉnh lại nếu đổi trọng số hoặc --pad",
    )
    parser.add_argument(
        "--verify_against",
        type=str,
        default=None,
        help="Đường dẫn file .npz gốc để đối chiếu khi chạy --split_mode none",
    )
    args = parser.parse_args()

    raw_path, _ = run_split_pipeline(
        video_path=args.video_path,
        split_mode=args.split_mode,
        raw_output_dir=args.raw_output_dir,
        filtered_output_dir=args.filtered_output_dir,
        yolo_weight=args.yolo_weight,
        vitpose_weight=args.vitpose_weight,
        device=args.device,
        iou_thresh=args.iou_thresh,
        ratio_thresh=args.ratio_thresh,
        pad=args.pad,
        median_win=args.median_win,
        max_gap=args.max_gap,
        min_crop=args.min_crop,
        flip_shift_ratio=args.flip_shift_ratio,
    )
    if args.verify_against:
        _verify_against_ref(raw_path, args.verify_against)


if __name__ == "__main__":
    main()