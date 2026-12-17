#!/usr/bin/env python3
"""Ước lượng mặt phẳng gương (n, d) từ video bàn cờ cầm tay ÁP PHẲNG LÊN MẶT KÍNH.

Ý tưởng: bàn cờ nằm sát gương nên mọi góc bàn cờ (3D, hệ camera) nằm trên
(gần) mặt phẳng gương. Ước lượng tư thế bàn cờ bằng solvePnP với K đã hiệu
chuẩn, gom góc 3D của nhiều VỊ TRÍ khác nhau trên gương, fit một mặt phẳng
bằng SVD. Cách lấy mặt phẳng gương bằng bàn cờ đặt trên gương: Fang et al.,
CVPR 2021, mục 4.1 (dùng làm ground truth của họ). Phần gom nhiều vị trí và
đánh giá độ lặp là cách làm của script này, không có nguồn công bố riêng.

Kết quả KHÔNG dùng keypoint người, nên độc lập với epipole của 07. Nhưng vẫn
phụ thuộc K: hiệu chuẩn K (00) ở ĐÚNG chế độ quay video trước khi chạy.

Quy ước mặt phẳng giống mirror_camera.py: n^T X + d = 0, d > 0, n_z < 0
(n hướng về phía camera), X tính bằng mét trong hệ camera OpenCV.

Cách quay:
  * Camera trên chân máy, ĐÚNG vị trí/chế độ lúc quay dáng đi; gương không dịch.
  * Áp bàn cờ phẳng sát kính, mặt ô vuông quay về camera, ở >= 6 vị trí rải
    khắp mặt gương (trên/dưới, phần gần/xa camera). Giữ yên 1-2 s mỗi vị trí.

Ví dụ::

    python scripts/02_calibrate.py --video data/raw/calib/mirror_board.MOV \\
        --config_camera configs/camera.yaml --config_mirror configs/mirror.yaml \\
        --board 9 6 --square_mm 28 --debug_dir data/interim/mirror_calib_debug
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gaitmirror.reconstruction.mirror_camera import MirrorCameraSystem  # noqa: E402

LOG = logging.getLogger("calibrate_mirror")


# ---------------------------------------------------------------------- #
# Đọc K
# ---------------------------------------------------------------------- #
def load_camera(path: Path, frame_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """K (đã quy đổi về kích thước khung video) và hệ số méo từ camera.yaml."""
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cam = cfg.get("camera", cfg)
    if "K" in cam:
        K = np.asarray(cam["K"], float).reshape(3, 3)
    else:
        K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], float)
    calib_size = cam.get("calib_image_size", cam.get("image_size"))
    if calib_size is not None:
        K = MirrorCameraSystem._rescale_K(K, calib_size, frame_size,
                                          str(cam.get("aspect_mode", "none")))
    dist = np.asarray(cam.get("dist", cam.get("dist_coeffs", [0, 0, 0, 0, 0])), float)
    return K, dist


# ---------------------------------------------------------------------- #
# Dò bàn cờ trong video
# ---------------------------------------------------------------------- #
def object_points(board: Tuple[int, int], square_m: float) -> np.ndarray:
    obj = np.zeros((board[0] * board[1], 3), np.float64)
    obj[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_m
    return obj


def detect(gray: np.ndarray, board: Tuple[int, int], use_sb: bool) -> Optional[np.ndarray]:
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, board, cv2.CALIB_CB_ACCURACY)
        return c.reshape(-1, 2).astype(np.float64) if ok else None
    # FAST_CHECK loại nhanh khung không có bàn cờ (khung chuyển vị trí chiếm phần lớn thời gian).
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(gray, board, flags)
    if not ok:
        return None
    c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3))
    return c.reshape(-1, 2).astype(np.float64)


def scan_video(video: Path, board: Tuple[int, int], step: int, still_px: float,
               roi: Optional[List[int]], use_sb: bool, max_frames: Optional[int]
               ) -> Tuple[List[Dict], Tuple[int, int], float]:
    """Trả về danh sách khung có bàn cờ đứng yên: {frame, corners (N,2)}."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out, prev, idx, n_det = [], None, -1, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if max_frames is not None and idx >= max_frames:
            break
        if idx % step:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0 = y0 = 0
        if roi is not None:
            x0, y0, x1, y1 = roi
            gray = gray[y0:y1, x0:x1]
        c = detect(gray, board, use_sb)
        if c is None:
            prev = None
            continue
        n_det += 1
        c = c + np.array([x0, y0], float)
        # Đứng yên: góc dịch chuyển ít so với khung lấy mẫu trước (loại khung nhòe).
        if prev is not None and np.max(np.linalg.norm(c - prev["corners"], axis=1)) <= still_px:
            out.append(dict(frame=idx, corners=c))
        prev = dict(frame=idx, corners=c)
    cap.release()
    LOG.info("Video %dx%d @ %.1f fps: dò được bàn cờ ở %d khung lấy mẫu, %d khung đứng yên.",
             w, h, fps, n_det, len(out))
    return out, (w, h), fps


# ---------------------------------------------------------------------- #
# Tư thế bàn cờ, gom vị trí, fit mặt phẳng
# ---------------------------------------------------------------------- #
def board_pose(corners: np.ndarray, obj: np.ndarray, K: np.ndarray, dist: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Góc 3D trong hệ camera (N,3), pháp tuyến bàn cờ, RMS tái chiếu (px)."""
    flag = getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("solvePnP thất bại")
    rvec, tvec = cv2.solvePnPRefineLM(obj, corners, K, dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    X = obj @ R.T + tvec.reshape(1, 3)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
    return X, R[:, 2].copy(), rms


def group_positions(frames: List[Dict], min_move_m: float) -> List[List[int]]:
    """Gom các khung liên tiếp có tâm bàn cờ gần nhau thành một vị trí."""
    groups: List[List[int]] = []
    for i, f in enumerate(frames):
        c = f["X"].mean(axis=0)
        if groups:
            last = frames[groups[-1][-1]]["X"].mean(axis=0)
            if np.linalg.norm(c - last) < min_move_m:
                groups[-1].append(i)
                continue
        groups.append([i])
    return groups


def fit_plane(P: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Mặt phẳng bình phương tối thiểu (SVD): n^T X + d = 0, d > 0. Trả về n, d, phần dư (m)."""
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    d = -float(n @ c)
    if d < 0:
        n, d = -n, -d
    return n, d, (P - c) @ n


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Góc giữa hai phương (không phân biệt dấu), độ."""
    c = abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--config_camera", type=Path, required=True)
    p.add_argument("--config_mirror", type=Path, default=None,
                   help="Chỉ để SO SÁNH với n, d hiện có; script không ghi đè file này.")
    p.add_argument("--board", type=int, nargs=2, required=True, metavar=("COLS", "ROWS"),
                   help="Số GÓC TRONG (cột, hàng), như 00_calibrate_camera.py.")
    p.add_argument("--square_mm", type=float, required=True)
    p.add_argument("--offset_mm", type=float, default=0.0,
                   help="Khoảng cách từ mặt in ô vuông tới mặt phản xạ, đo theo hướng ra xa camera "
                        "(độ dày bìa + kính nếu gương tráng bạc mặt sau). Chỉ dịch d, không đổi n.")
    p.add_argument("--step", type=int, default=10, help="Lấy 1 khung mỗi STEP khung.")
    p.add_argument("--still_px", type=float, default=1.0,
                   help="Góc dịch tối đa (px) giữa hai khung lấy mẫu liên tiếp để coi là đứng yên.")
    p.add_argument("--min_move_m", type=float, default=0.10,
                   help="Tâm bàn cờ dịch hơn mức này thì tính là vị trí mới.")
    p.add_argument("--max_pnp_rms_px", type=float, default=1.0)
    p.add_argument("--roi", type=int, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Chỉ dò trong vùng này (vd. để tránh nhận nhầm ảnh phản xạ của bàn cờ).")
    p.add_argument("--classic", action="store_true",
                   help="Dùng findChessboardCorners + cornerSubPix thay cho findChessboardCornersSB (mặc định). "
                        "Bản classic có thể rất chậm (hàng chục giây/khung) ở khung không có bàn cờ.")
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--debug_dir", type=Path, default=None,
                   help="Lưu ảnh vẽ góc của 1 khung mỗi vị trí để kiểm bằng mắt.")
    p.add_argument("--output_json", type=Path, default=Path("data/interim/mirror_calib.json"))
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    board = (int(args.board[0]), int(args.board[1]))
    obj = object_points(board, args.square_mm / 1000.0)

    frames, size, fps = scan_video(args.video, board, args.step, args.still_px,
                                   args.roi, not args.classic, args.max_frames)
    K, dist = load_camera(args.config_camera, size)
    LOG.info("K dùng (đã quy đổi về %dx%d): fx=%.1f fy=%.1f cx=%.1f cy=%.1f | dist=%s",
             size[0], size[1], K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.round(dist, 4).tolist())

    kept = []
    for f in frames:
        X, nb, rms = board_pose(f["corners"], obj, K, dist)
        if rms > args.max_pnp_rms_px:
            continue
        f.update(X=X, nb=nb, rms=rms)
        kept.append(f)
    if not kept:
        raise SystemExit("Không còn khung hợp lệ sau solvePnP. Kiểm tra --board, --square_mm, K.")

    groups = group_positions(kept, args.min_move_m)
    groups = [g for g in groups if len(g) >= 2]
    LOG.info("%d khung hợp lệ, %d vị trí (mỗi vị trí >= 2 khung).", len(kept), len(groups))
    if len(groups) < 3:
        raise SystemExit("Cần >= 3 vị trí bàn cờ khác nhau trên gương để fit mặt phẳng.")

    # Mỗi vị trí: trung bình góc 3D các khung, để vị trí giữ lâu không lấn át.
    pos_X = [np.mean([kept[i]["X"] for i in g], axis=0) for g in groups]
    pos_c = np.array([x.mean(axis=0) for x in pos_X])
    s = np.linalg.svd(pos_c - pos_c.mean(axis=0), compute_uv=False)
    if s.size < 2 or s[1] < 0.05 * max(s[0], 1e-9):
        LOG.warning("Các vị trí gần như thẳng hàng (sv=%s): pháp tuyến kém xác định. "
                    "Rải bàn cờ cả theo chiều ngang lẫn chiều dọc của gương.", np.round(s, 3).tolist())

    P = np.concatenate(pos_X)
    n, d, resid = fit_plane(P)
    if n[2] >= 0:
        LOG.warning("n_z >= 0 sau khi chuẩn hóa d > 0: mặt phẳng không ở phía trước camera? n=%s",
                    np.round(n, 4).tolist())
    d_refl = d + args.offset_mm / 1000.0   # mặt phản xạ xa camera hơn mặt in

    # Độ lặp: bỏ từng vị trí rồi fit lại; độ lệch pháp tuyến từng bàn cờ so với mặt phẳng chung.
    loo = []
    for k in range(len(pos_X)):
        rest = np.concatenate([x for j, x in enumerate(pos_X) if j != k])
        nk, dk, _ = fit_plane(rest)
        loo.append((angle_deg(n, nk), dk - d))
    board_dev = [angle_deg(n, np.mean([kept[i]["nb"] for i in g], axis=0)) for g in groups]
    pos_off = [float(np.mean(x @ n) + d) for x in pos_X]

    axis_to_plane = float(np.degrees(np.arcsin(min(1.0, abs(n[2])))))
    rep = dict(
        video=str(args.video), fps=fps, frame_size=list(size),
        K=K.tolist(), dist=dist.tolist(), board=list(board), square_mm=args.square_mm,
        offset_mm=args.offset_mm, n_frames_used=len(kept), n_positions=len(groups),
        normal=n.tolist(), d_pattern_m=d, d_m=d_refl,
        axis_to_mirror_plane_deg=axis_to_plane,
        plane_resid_rms_mm=float(np.sqrt(np.mean(resid ** 2)) * 1000),
        plane_resid_max_mm=float(np.max(np.abs(resid)) * 1000),
        position_offset_mm=[o * 1000 for o in pos_off],
        loo_normal_change_deg=[a for a, _ in loo], loo_d_change_mm=[b * 1000 for _, b in loo],
        board_normal_vs_plane_deg=board_dev,
        pnp_rms_px_median=float(np.median([f["rms"] for f in kept])),
        position_frames=[[kept[i]["frame"] for i in g] for g in groups],
    )

    if args.config_mirror is not None:
        mcfg = yaml.safe_load(open(args.config_mirror, encoding="utf-8"))
        mir = mcfg.get("mirror", mcfg); setup = mcfg.get("setup", {}) or {}
        if "normal" in mir:
            n_old = np.asarray(mir["normal"], float); n_old /= np.linalg.norm(n_old)
            rep["config_normal"] = n_old.tolist()
            rep["angle_to_config_normal_deg"] = angle_deg(n, n_old)
            rep["config_d_m"] = float(mir.get("d", np.nan))
        if "angle_to_mirror_deg" in setup:
            rep["setup_angle_to_mirror_deg"] = float(setup["angle_to_mirror_deg"])
        if "vertical_down" in mir:
            g = np.asarray(mir["vertical_down"], float)
            rep["config_vertical_down_tilt_from_plane_deg"] = float(
                np.degrees(np.arcsin(min(1.0, abs(g @ n) / np.linalg.norm(g)))))

    if args.debug_dir is not None:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(args.video))
        for gi, g in enumerate(groups):
            f = kept[g[len(g) // 2]]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            cv2.drawChessboardCorners(img, board, f["corners"].reshape(-1, 1, 2).astype(np.float32), True)
            cv2.imwrite(str(args.debug_dir / f"pos{gi:02d}_frame{f['frame']:06d}.jpg"), img)
        cap.release()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Mặt phẳng gương từ bàn cờ áp lên kính ===")
    print(f"  Số vị trí: {len(groups)} | khung dùng: {len(kept)} | PnP RMS median: {rep['pnp_rms_px_median']:.2f} px")
    print(f"  n = {np.round(n, 4).tolist()}   d = {d_refl:.4f} m (mặt in: {d:.4f} m, offset {args.offset_mm:.1f} mm)")
    print(f"  Góc trục quang học - mặt gương: {axis_to_plane:.2f} deg")
    print(f"  Phần dư phẳng: RMS {rep['plane_resid_rms_mm']:.1f} mm, max {rep['plane_resid_max_mm']:.1f} mm")
    print(f"  Bỏ từng vị trí: n đổi tối đa {max(rep['loo_normal_change_deg']):.2f} deg, "
          f"d đổi tối đa {max(abs(x) for x in rep['loo_d_change_mm']):.1f} mm")
    print(f"  Pháp tuyến từng bàn cờ lệch mặt phẳng chung: median {np.median(board_dev):.2f}, "
          f"max {max(board_dev):.2f} deg")
    print("  -> Chỉ số chẩn đoán chính là độ lệch pháp tuyến từng bàn cờ. Trên video TỔNG HỢP (lý tưởng, không nhòe,"
          " không méo): K đúng ~0.15 deg; fx sai 3% ~1.7 deg; fx sai 17% ~9 deg. Lớn bất thường => nghi K sai"
          " hoặc bàn cờ không sát kính. Ngưỡng cho video thật CHƯA xác định.")
    if "angle_to_config_normal_deg" in rep:
        print(f"  So với config: lệch pháp tuyến {rep['angle_to_config_normal_deg']:.2f} deg, "
              f"d config {rep['config_d_m']:.3f} m")
    if "setup_angle_to_mirror_deg" in rep:
        print(f"  So với số đo tay setup.angle_to_mirror_deg = {rep['setup_angle_to_mirror_deg']:.1f} deg")
    if "config_vertical_down_tilt_from_plane_deg" in rep:
        print(f"  vertical_down trong config lệch khỏi mặt gương mới: "
              f"{rep['config_vertical_down_tilt_from_plane_deg']:.2f} deg (07 tính nó qua n cũ: cần chạy lại 07)")
    print("\n  Dán vào configs/mirror.yaml nếu chấp nhận (script KHÔNG tự ghi):")
    print(f"    normal: [{n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f}]")
    print(f"    d: {d_refl:.4f}")
    print(f"\n  Chi tiết: {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
