# ================================================================
# ALPHA_REFINE v3  (dựa trên alpha_refine_v2 — đã bật chạy song song 4 nhân CPU)
# ================================================================
import os, sys, copy, json, subprocess, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, yaml, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import median_filter, uniform_filter1d

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
plt.rcParams["figure.dpi"] = 140; plt.rcParams["axes.unicode_minus"] = False

# ===================== 0. CẤU HÌNH =====================
BASE = Path(os.environ.get("GM_BASE", "/kaggle/working"))
VARIANT = os.environ.get("GM_VARIANT", "legacy")      # "legacy" | "2d" | "2d_b"

REPO_ROOT = BASE / "gait_mirror"
DLT_SCRIPT = REPO_ROOT / "scripts/03_reconstruct_dlt.py"
REFINE_SCRIPT = REPO_ROOT / "scripts/04_refine_3d.py"
CAM_CFG_PATH = REPO_ROOT / "configs/camera.yaml"
MIR_CFG_PATH = REPO_ROOT / "configs/mirror.yaml"
if VARIANT == "legacy":
    FILTERED_DIR = BASE
    ROOT = BASE / "outputs" / "alpha_refine"
else:
    FILTERED_DIR = BASE / "gait_mirror_stages" / "filtered" / VARIANT
    ROOT = BASE / "outputs" / f"alpha_refine_{VARIANT}"

HYPOTHESIS = "swap"
REFINE_ARGS = []                       # đúng các cờ bạn dùng cho 04
USE_SUBJECT_HEIGHT = False
RUN_PIPELINE = True                    # False = chỉ đọc file refined có sẵn
REUSE = True                           # True = bỏ qua video/điều kiện đã có file refined

CV_RUNS = ["lopo_pair", "leave_person_out"]        # có thể thêm "lopo_other_pairs", "forward_only"
SHRINK_T = True                        # co kappa/dr theo t-stat: r *= max(0, 1-1/t^2)  (không áp cho mô hình HIER)
DR_CLIP_CM = 15.0
TAU_GRID = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf]   # cm, cho mô hình HIER

# grp: "view" (κ/view) | "leg" (κ/view,chân) | "legdir" (κ/view,chân,chiều đi) | "near" (κ/view, chân gần-xa)
MODEL_SPECS = {
    "ALPHA_CHAIN":             dict(kind="chain"),
    "ALPHA_TILT":              dict(kind="tilt", grp="view",   rigid=False, hier=False),
    "ALPHA_TILT_LEG":          dict(kind="tilt", grp="leg",    rigid=False, hier=False),
    "ALPHA_TILT_LEG_RIGID":    dict(kind="tilt", grp="leg",    rigid=True,  hier=False),
    "ALPHA_TILT_NEAR_RIGID":   dict(kind="tilt", grp="near",   rigid=True,  hier=False),
    "ALPHA_TILT_LEGDIR_RIGID": dict(kind="tilt", grp="legdir", rigid=True,  hier=False),
    "ALPHA_TILT_NEAR_RIGID_NOSH": dict(kind="tilt", grp="near", rigid=True, hier=False, sh=False),   # như NEAR_RIGID nhưng KHÔNG dịch vai
    "ALPHA_HIER_LEG_RIGID":    dict(kind="tilt", grp="leg",    rigid=True,  hier=True),
    "ALPHA_CHAIN_FOOTROT":     dict(kind="chain", footrot=True),
    "ALPHA_TILT_LEG_FOOTROT":  dict(kind="tilt", grp="leg",    rigid=True,  hier=False, footrot=True),
    "NEG_FLIP":                dict(kind="tilt", grp="leg",    rigid=True,  hier=False, sign=-1),
    "NEG_SWAP":                dict(kind="tilt", grp="leg",    rigid=True,  hier=False, swap=True),
}
DIR_AWARE = {"near", "legdir"}
ACTIVE_MODES = ["ALPHA_CHAIN", "ALPHA_CHAIN_FOOTROT", "ALPHA_TILT_LEG_RIGID", "ALPHA_TILT_LEG_FOOTROT", "ALPHA_TILT_NEAR_RIGID", "ALPHA_TILT_NEAR_RIGID_NOSH", "ALPHA_TILT_LEGDIR_RIGID"]
NEG_CONTROLS = ["NEG_FLIP", "NEG_SWAP"]
NEG_CONTROL_CVS = ["leave_person_out"]          # chỉ chạy kiểm soát âm ở các CV này (tốn thời gian)
NOHARM_DCMC = -0.02                              # tiêu chí không làm hại: ΔCMC_shape >= -0.02 và MAE <= baseline

# --- Danh sách video / người / chiều đi ---
# Mặc định = pilot IMG_8385..8392 (giữ nguyên kết quả cũ). Với dữ liệu mới: đặt biến môi trường
# GM_DATASET=<đường dẫn dataset.json> (xem scripts/dataset_example.json).
_DS_PATH = os.environ.get("GM_DATASET")
if _DS_PATH:
    _ds = json.load(open(_DS_PATH, encoding="utf-8"))
    VIDS = list(_ds["videos"])
    PERSON = {v: str(_ds["person"][v]) for v in VIDS}
    H_TRUE = {v: float(_ds["height_m"][PERSON[v]]) for v in VIDS}           # chiều cao theo người (m)
    DIR_SIGN = {v: int(_ds["dir_sign"][v]) for v in VIDS}                   # +1 = xuôi (xa -> gần cam), -1 = ngược
    FOLDS_PAIR = [dict(người=f["person"], train=tuple(f["train"]), test=tuple(f["test"])) for f in _ds["folds_pair"]]
    REPEAT_PAIRS = [tuple(p) for p in _ds["repeat_pairs"]]
    DIR_PAIRS = [tuple(p) for p in _ds["dir_pairs"]]                        # (xuôi, ngược)
else:
    VIDS = [f"IMG_{i}" for i in range(8385, 8393)]
    PERSON = {v: ("A" if int(v[-2:]) <= 88 else "B") for v in VIDS}
    H_TRUE = {v: (1.64 if PERSON[v] == "A" else 1.57) for v in VIDS}
    DIR_SIGN = {v: (+1 if int(v[-1]) % 2 else -1) for v in VIDS}
    FOLDS_PAIR = [
        dict(người="A", train=("IMG_8385", "IMG_8386"), test=("IMG_8387", "IMG_8388")),
        dict(người="A", train=("IMG_8387", "IMG_8388"), test=("IMG_8385", "IMG_8386")),
        dict(người="B", train=("IMG_8389", "IMG_8390"), test=("IMG_8391", "IMG_8392")),
        dict(người="B", train=("IMG_8391", "IMG_8392"), test=("IMG_8389", "IMG_8390")),
    ]
    REPEAT_PAIRS = [("IMG_8385", "IMG_8387"), ("IMG_8386", "IMG_8388"), ("IMG_8389", "IMG_8391"), ("IMG_8390", "IMG_8392")]
    DIR_PAIRS = [("IMG_8385", "IMG_8386"), ("IMG_8387", "IMG_8388"), ("IMG_8389", "IMG_8390"), ("IMG_8391", "IMG_8392")]   # (xuôi, ngược)
FWD_VIDS = tuple(v for v in VIDS if DIR_SIGN[v] > 0)
PERSONS = tuple(sorted(set(PERSON.values())))   # pilot: ("A", "B")


def make_folds(cv):
    """-> list[(fold_name, train_vids, test_vids)]"""
    if cv == "lopo_other_pairs":
        return [(f"{f['người']}_test_{f['test'][0]}_{f['test'][-1]}_other_pairs", tuple(v for v in VIDS if v not in f["test"]), f["test"]) for f in FOLDS_PAIR]
    if cv == "lopo_pair":
        return [(f"{f['người']}_test_{f['test'][0]}_{f['test'][-1]}_pair", f["train"], f["test"]) for f in FOLDS_PAIR]
    if cv == "leave_person_out":
        return [(f"person_{ng}_out", tuple(v for v in VIDS if PERSON[v] != ng), tuple(v for v in VIDS if PERSON[v] == ng)) for ng in PERSONS]
    if cv == "forward_only":
        return [("train_forward_only", FWD_VIDS, tuple(VIDS))]
    raise ValueError(cv)


def modes_for(cv):
    ms = list(ACTIVE_MODES) + (list(NEG_CONTROLS) if cv in NEG_CONTROL_CVS else [])
    if cv == "forward_only":     # κ theo chiều đi không thể fit khi train chỉ có video đi xuôi
        ms = [m for m in ms if MODEL_SPECS[m].get("grp") not in DIR_AWARE]
    return ms


WALK_V_MIN, TRIM_S = 0.30, 0.50
STRIDE_MIN_S, STRIDE_MAX_S = 0.80, 3.00
CX_CLIP = 10.0
HS_PROM = 0.08

LEGS = {
    "T": dict(sh=5, hip=11, knee=13, ank=15, foot=[17, 18, 19], toe=17, heel=19),
    "P": dict(sh=6, hip=12, knee=14, ank=16, foot=[20, 21, 22], toe=20, heel=22),
}
JOINT_IDS = {leg: {"knee": jj["knee"], "sh": jj["sh"], "ank": jj["ank"],
                   "foot0": jj["foot"][0], "foot1": jj["foot"][1], "foot2": jj["foot"][2]} for leg, jj in LEGS.items()}
CHAIN_JOINTS = ["knee", "sh", "ank", "foot0", "foot1", "foot2"]
TILT_LOWER = ["knee", "ank", "foot0", "foot1", "foot2"]
FOOT_J = ("foot0", "foot1", "foot2")
OTHER_VIEW = {"REAL": "MIR", "MIR": "REAL"}
J_NEED = [5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
JN = ("hip", "knee", "ank")
SIGS = ("hip", "knee", "ank", "thigh", "shank", "foot", "trunk")      # khớp + góc đoạn
SIDES = {"T": dict(hip=11, knee=13, ank=15, toe=17, heel=19), "P": dict(hip=12, knee=14, ank=16, toe=20, heel=22)}
COND_COLORS = {"BASELINE": "#666666", "ALPHA_CHAIN": "#1f78b4", "ALPHA_TILT": "#d62728", "ALPHA_TILT_LEG": "#e67e22",
               "ALPHA_TILT_LEG_RIGID": "#2ca02c", "ALPHA_TILT_NEAR_RIGID": "#17becf", "ALPHA_TILT_NEAR_RIGID_NOSH": "#7f7f7f", "ALPHA_TILT_LEGDIR_RIGID": "#bcbd22",
               "ALPHA_HIER_LEG_RIGID": "#9467bd", "ALPHA_CHAIN_FOOTROT": "#0055aa", "ALPHA_TILT_LEG_FOOTROT": "#117733", "NEG_FLIP": "#000000", "NEG_SWAP": "#8c564b"}

ROOT.mkdir(parents=True, exist_ok=True)
for p in (REPO_ROOT, DLT_SCRIPT, REFINE_SCRIPT, CAM_CFG_PATH, MIR_CFG_PATH, FILTERED_DIR):
    if not Path(p).exists(): raise FileNotFoundError(f"Thiếu đường dẫn: {p}")

CFG_SIG = dict(variant=VARIANT, hypothesis=HYPOTHESIS, refine_args=list(REFINE_ARGS), use_height=USE_SUBJECT_HEIGHT)
if (ROOT / "config.json").exists():
    old_sig = json.load(open(ROOT / "config.json", encoding="utf-8"))
    if old_sig != CFG_SIG:
        raise RuntimeError(f"Cấu hình đã đổi so với lần chạy trước tại {ROOT}:\n  cũ: {old_sig}\n  mới: {CFG_SIG}\n"
                           "-> xóa thư mục này hoặc đổi VARIANT, nếu không REUSE sẽ dùng nhầm file cũ.")
else:
    json.dump(CFG_SIG, open(ROOT / "config.json", "w", encoding="utf-8"))

cam_full = yaml.safe_load(open(CAM_CFG_PATH, encoding="utf-8")); mir_full = yaml.safe_load(open(MIR_CFG_PATH, encoding="utf-8"))
_cam = cam_full.get("camera", cam_full); _mir = mir_full.get("mirror", mir_full); _rec = mir_full.get("reconstruction", {}) or {}
MIN_CONF = float(_rec.get("min_confidence", 0.2))
K_cfg = np.array(_cam["K"], float); DIST = np.array(_cam.get("dist", [0] * 5), float)
NG = np.array(_mir["vertical_down"], float); NG /= np.linalg.norm(NG)
DEFAULT_LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]
LR_PERM = np.arange(23)
for a_, b_ in [tuple(p) for p in _rec.get("lr_pairs", DEFAULT_LR_PAIRS)]:
    LR_PERM[a_], LR_PERM[b_] = LR_PERM[b_], LR_PERM[a_]
ERRORS = []


# ===================== 1. HÌNH HỌC & TIỆN ÍCH =====================
def refl_pt(X, n_, d_): return X - 2.0 * ((X @ n_) + d_)[..., None] * n_
def refl_dir(x, n_): return x - 2.0 * (x @ n_) * n_


def rays(uv):
    out = np.full((len(uv), 3), np.nan); ok = np.isfinite(uv).all(1)
    if ok.any():
        xy = cv2.undistortPoints(uv[ok].reshape(-1, 1, 2).astype(np.float64), K_cfg, DIST).reshape(-1, 2)
        rr = np.c_[xy, np.ones(len(xy))]; out[ok] = rr / np.linalg.norm(rr, axis=1, keepdims=True)
    return out


def to_plane(uv, p0, m, mirror, n_, d_):
    Tn, J, _ = uv.shape; rr = rays(uv.reshape(-1, 2)).reshape(Tn, J, 3)
    if mirror: p0, m = refl_pt(p0, n_, d_), refl_dir(m, n_)
    den = rr @ m; t = (p0 @ m)[:, None] / den
    t = np.where((np.abs(den) > 1e-6) & (t > 0), t, np.nan)
    X = t[..., None] * rr
    return refl_pt(X, n_, d_) if mirror else X


def from_plane(X, mirror, n_, d_):
    Tn, J, _ = X.shape; out = np.full((Tn, J, 2), np.nan)
    flat = (refl_pt(X, n_, d_) if mirror else X).reshape(-1, 3)
    ok = np.isfinite(flat).all(1) & (flat[:, 2] > 1e-4)
    if ok.any():
        uv, _ = cv2.projectPoints(flat[ok].astype(np.float64), np.zeros(3), np.zeros(3), K_cfg, DIST)
        out.reshape(-1, 2)[ok] = uv.reshape(-1, 2)
    return out


def ray_geometry(pel, m, a_g, n_, d_, mirror):
    r = pel - (-2.0 * d_ * n_) if mirror else pel
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    phi = np.degrees(np.arcsin(np.clip(np.abs(r @ m), 1e-3, 1.0)))
    rp = r - (r @ m)[:, None] * m; e = rp / np.linalg.norm(rp, axis=1, keepdims=True)
    return phi, 1.0 / np.tan(np.radians(phi)), e @ a_g


def ols(X, y):
    """OLS dùng pinv (chịu được cột cộng tuyến, vd. train chỉ-xuôi)."""
    X = np.asarray(X, float); y = np.asarray(y, float); ok = np.isfinite(X).all(1) & np.isfinite(y); X, y = X[ok], y[ok]
    n, p = X.shape
    if n <= p + 1: return None
    XtXi = np.linalg.pinv(X.T @ X); beta = XtXi @ (X.T @ y); res = y - X @ beta; s2 = float(res @ res) / (n - p)
    return dict(beta=beta, se=np.sqrt(np.clip(np.diag(s2 * XtXi), 0, None)), n=int(n))


def fill_nan(P, joints):
    P = P.copy(); t = np.arange(len(P))
    for j in joints:
        ok = np.isfinite(P[:, j]).all(1)
        if ok.sum() < 10: continue
        for k in range(3): P[:, j, k] = np.interp(t, t[ok], P[ok, j, k])
    return P


def interp_rows(A):
    t = np.arange(len(A)); out = np.empty_like(A)
    for k in range(A.shape[1]):
        ok = np.isfinite(A[:, k]); out[:, k] = np.interp(t, np.flatnonzero(ok), A[ok, k])
    return out


def _run(cmd, tag):
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if res.returncode != 0: raise RuntimeError(f"{tag} lỗi:\n{res.stderr[-3000:]}")
    return res


def _find(out_dir, video, suffix):
    p = out_dir / f"{video}_{suffix}.npz"
    if p.exists(): return p
    hits = sorted(out_dir.glob(f"*{video}*{suffix}*.npz"))
    return hits[-1] if hits else None


def run_dlt(input_npz, out_dir, video, reuse=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    if reuse and _find(out_dir, video, "3d") is not None: return _find(out_dir, video, "3d")
    _run([sys.executable, str(DLT_SCRIPT), "--input_npz", str(input_npz), "--config_camera", str(CAM_CFG_PATH),
          "--config_mirror", str(MIR_CFG_PATH), "--output_dir", str(out_dir), "--hypothesis", HYPOTHESIS,
          "--mirror_key", "auto"], f"DLT {video}")
    p = _find(out_dir, video, "3d")
    if p is None: raise FileNotFoundError(f"Không thấy file 3D của {video} trong {out_dir}")
    return p


def run_refine(in_3d, out_dir, video, reuse=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    if reuse and _find(out_dir, video, "refined") is not None: return _find(out_dir, video, "refined")
    cmd = [sys.executable, str(REFINE_SCRIPT), "--input_npz", str(in_3d), "--config_mirror", str(MIR_CFG_PATH),
           "--output_dir", str(out_dir), *REFINE_ARGS]
    if USE_SUBJECT_HEIGHT: cmd += ["--subject_height_m", str(H_TRUE[video])]
    _run(cmd, f"REFINE {video}")
    p = _find(out_dir, video, "refined")
    if p is None: raise FileNotFoundError(f"Không thấy file refined của {video} trong {out_dir}")
    return p


# ===================== 2. BASELINE =====================
FILE2 = {}
for v in VIDS:
    p = FILTERED_DIR / f"{v}_filtered.npz"
    if not p.exists(): raise FileNotFoundError(f"Thiếu {p}")
    FILE2[v] = p
print(f"VARIANT={VARIANT} | input 2D: {FILTERED_DIR} | DLT --hypothesis {HYPOTHESIS} | REFINE_ARGS {REFINE_ARGS} | kết quả: {ROOT}")
DLT_BASE = {v: run_dlt(FILE2[v], ROOT / "DLT" / "BASELINE", v, reuse=True) for v in VIDS}
REF_BASE = {v: run_refine(DLT_BASE[v], ROOT / "REFINED" / "BASELINE", v, reuse=True) for v in VIDS}

# ===================== 3. DỮ LIỆU HÌNH HỌC (từ DLT baseline) =====================
D = {}
for v in VIDS:
    with np.load(FILE2[v], allow_pickle=True) as z2: raw_2d = {k: z2[k].copy() for k in z2.files}
    with np.load(DLT_BASE[v], allow_pickle=True) as z3:
        P = fill_nan(z3["pose_3d"].astype(float), J_NEED); mir_can = z3["mirror_kpts_corrected"].astype(float)
        swap = np.asarray(z3["mirror_swap"]).astype(bool); n_m = z3["mirror_normal"].astype(float)
        d_m = float(z3["mirror_d"]); fps = float(z3["fps"])
    assert swap.shape == (len(P),)
    mir_keys = [k for k in ("mirror_kpts_raw", "mirror_kpts") if k in raw_2d]
    D[v] = dict(raw_2d=raw_2d, mir_keys=mir_keys,
                P=P, real=raw_2d["real_kpts"].astype(float), mir_can=mir_can, swap=swap, n=n_m, d=d_m, fps=fps)
    D[v]["pel"] = np.nanmean(P[:, [11, 12]], axis=1)

pel_h = {v: D[v]["pel"] - np.outer(D[v]["pel"] @ NG, NG) for v in VIDS}
X_all = np.concatenate([pel_h[v] for v in VIDS]); X_all = X_all[np.isfinite(X_all).all(1)]
a_g = np.linalg.svd(X_all - X_all.mean(0), full_matrices=False)[2][0]; a_g -= (a_g @ NG) * NG; a_g /= np.linalg.norm(a_g)
disp = [(lambda h: (h[-1] - h[0]) @ a_g)(pel_h[v][np.isfinite(pel_h[v]).all(1)]) for v in VIDS if DIR_SIGN[v] > 0]
if np.mean(disp) < 0: a_g = -a_g
print("Kiểm tra hướng đi (lẻ phải > 0, chẵn phải < 0):")
bad_dir = []
for v in VIDS:
    h = pel_h[v][np.isfinite(pel_h[v]).all(1)]; dd = float((h[-1] - h[0]) @ a_g)
    ok_dir = np.sign(dd) == DIR_SIGN[v]; bad_dir += [] if ok_dir else [v]
    print(f"  {v}: {dd:+.2f} m (quy ước {DIR_SIGN[v]:+d}) {'OK' if ok_dir else '<<< SAI HƯỚNG'}")
if bad_dir: raise RuntimeError(f"Quy ước DIR_SIGN sai ở {bad_dir}")
m_pl = np.cross(NG, a_g); m_pl /= np.linalg.norm(m_pl)

for v in VIDS:
    dv = D[v]; P, pel, fps = dv["P"], dv["pel"], dv["fps"]; Tn = len(P)
    s = interp_rows(pel_h[v].copy()) @ a_g
    vel = np.gradient(np.convolve(s, np.ones(11) / 11.0, "same")) * fps
    mv = np.flatnonzero(np.abs(vel) > WALK_V_MIN)
    if mv.size == 0: raise RuntimeError(f"{v}: không phát hiện đoạn đi")
    tr = int(TRIM_S * fps); a_w, b_w = mv[0] + tr, mv[-1] - tr
    if b_w <= a_w: raise RuntimeError(f"{v}: đoạn đi quá ngắn")
    pel_i = interp_rows(np.where(np.isfinite(pel), pel, np.nan))
    sep = (P[:, 15] - P[:, 16]) @ (DIR_SIGN[v] * a_g)
    pk, _ = find_peaks(sep[a_w:b_w + 1], distance=int(0.7 * fps), prominence=0.05); pk = pk + a_w
    dv.update(s=s, pel_i=pel_i, pk=pk, views={})
    for name, kp, mirror in (("REAL", dv["real"], False), ("MIR", dv["mir_can"], True)):
        xy = kp[..., :2].copy(); xy[kp[..., 2] < MIN_CONF] = np.nan
        X_raw = np.full((Tn, 23, 3), np.nan); X_raw[:, J_NEED] = to_plane(xy[:, J_NEED], pel_i, m_pl, mirror, dv["n"], dv["d"])
        phi, cot, ex = ray_geometry(pel_i, m_pl, a_g, dv["n"], dv["d"], mirror)
        dv["views"][name] = dict(X_raw=X_raw, X_fill=fill_nan(X_raw, J_NEED), cx=np.clip(cot * ex, -CX_CLIP, CX_CLIP))


# ===================== 4. FIT THAM SỐ (cấp sải, đơn vị cm) =====================
def stride_joint_df(vids_subset):
    rows = []
    for v in vids_subset:
        dv = D[v]; fps, pk = dv["fps"], dv["pk"]
        for view in ("REAL", "MIR"):
            vw = dv["views"][view]
            for k in range(len(pk) - 1):
                i0, i1 = int(pk[k]), int(pk[k + 1])
                if not (STRIDE_MIN_S <= (i1 - i0) / fps <= STRIDE_MAX_S): continue
                sl = slice(i0, i1 + 1); cxm = float(np.nanmean(vw["cx"][sl]))
                for leg, jj in LEGS.items():
                    for jname, jid in JOINT_IDS[leg].items():
                        vec = vw["X_fill"][sl, jid] - vw["X_fill"][sl, jj["hip"]]
                        h = vec @ NG
                        rows.append(dict(vid=v, người=PERSON[v], dir=DIR_SIGN[v], view=view, chân=leg, khớp=jname, k=k,
                                         Dx=float(np.nanmean(vec @ a_g)), cx=cxm, z=float(np.nanmean(h * vw["cx"][sl]))))
    return pd.DataFrame(rows)


S_ALL = stride_joint_df(VIDS)


def _shrink(dr, t):
    dr_c = float(np.clip(dr, -DR_CLIP_CM, DR_CLIP_CM))
    if not SHRINK_T: return dr_c
    return dr_c * max(0.0, 1.0 - 1.0 / t ** 2) if (np.isfinite(t) and t != 0) else 0.0


def fit_dr(S):
    params = {(view, leg): {} for view in ("REAL", "MIR") for leg in LEGS}; diag = []
    for (view, leg, jname), g in S.groupby(["view", "chân", "khớp"]):
        pers = sorted(g["người"].unique())
        X = np.c_[tuple([g["dir"].to_numpy() * (g["người"] == pp).to_numpy() for pp in pers] + [g["cx"].to_numpy()])]
        fit = ols(X, g["Dx"].to_numpy() * 100.0)
        if fit is None: dr, se, t = 0.0, np.nan, np.nan
        else:
            dr, se = float(fit["beta"][-1]), float(fit["se"][-1]); t = dr / se if se > 0 else np.nan
        dr_use = _shrink(dr, t)
        params[(view, leg)][jname] = dr_use / 100.0
        diag.append(dict(view=view, chân=leg, khớp=jname, n_sải=len(g), dr_cm=dr, se_cm=se, t=t, dr_dùng_cm=dr_use))
    return params, diag


# --- TILT / HIER: Dx_j(cm) = D0_{người,chân,khớp}*dir + kappa*z_j + [u_{chân,khớp}*cx nếu tau>0] ---
def grp_key(grp, view, leg, d):
    """Khóa nhóm của κ. 'near': chân gần/xa theo tính chẵn lẻ (chân T khi đi xuôi, chân P khi đi ngược cùng nhóm)."""
    if grp == "view": return (view,)
    if grp == "leg": return (view, leg)
    if grp == "legdir": return (view, leg, int(d))
    if grp == "near": return (view, bool((leg == "T") == (d > 0)))
    raise ValueError(grp)


def _tilt_X(g, joints, with_u):
    g = g[g["khớp"].isin(joints)]
    if len(g) == 0: return None
    key = list(zip(g["người"], g["chân"], g["khớp"])); combos = sorted(set(key))
    cols = [g["dir"].to_numpy() * np.array([k == c for k in key], float) for c in combos]
    nD = len(cols); cols.append(g["z"].to_numpy())
    ucombos = sorted(set(zip(g["chân"], g["khớp"]))) if with_u else []
    ukey = list(zip(g["chân"], g["khớp"]))
    for c in ucombos: cols.append(g["cx"].to_numpy() * np.array([k == c for k in ukey], float))
    X = np.c_[tuple(cols)]; y = g["Dx"].to_numpy() * 100.0; ok = np.isfinite(X).all(1) & np.isfinite(y)
    return g[ok], X[ok], y[ok], nD, ucombos


def _beta_tau(X, y, nD, tau):
    """tau=0: bỏ u (TILT thuần). tau=inf: u tự do (≈CHAIN). 0<tau<inf: ridge trên u, lam = s2/tau^2."""
    p = X.shape[1]; beta = np.zeros(p); k = nD + 1 if tau == 0 else p
    Xs = X[:, :k]; A = Xs.T @ Xs; pen = np.zeros(k)
    if tau > 0 and np.isfinite(tau) and k > nD + 1:
        b0 = np.linalg.pinv(A) @ (Xs.T @ y); r = y - Xs @ b0; s2 = float(r @ r) / max(len(y) - k, 1)
        pen[nD + 1:] = s2 / tau ** 2
    beta[:k] = np.linalg.pinv(A + np.diag(pen)) @ (Xs.T @ y)
    return beta


def _fit_group(g, joints, tau):
    r = _tilt_X(g, joints, tau > 0)
    if r is None: return None
    gj, X, y, nD, uc = r; n, p = X.shape
    if n <= p + 1: return None
    beta = _beta_tau(X, y, nD, tau); se = np.nan
    if tau == 0:
        res = y - X @ beta; s2 = float(res @ res) / (n - p)
        se = float(np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(X.T @ X)), 0, None))[nD])
    u = {c: float(np.clip(beta[nD + 1 + i], -DR_CLIP_CM, DR_CLIP_CM)) for i, c in enumerate(uc)}
    return float(beta[nD]), se, u


def select_tau(g, joints, train_vids):
    """Chọn tau bằng leave-one-video-out (sai số dự đoán Dx trên video bị bỏ)."""
    r = _tilt_X(g, joints, True)
    if r is None or len(train_vids) < 4: return 0.0
    gj, X, y, nD, uc = r; vids = gj["vid"].to_numpy(); score = {}
    for tau in TAU_GRID:
        err, cnt = 0.0, 0
        for h in train_vids:
            tr, te = vids != h, vids == h
            if te.sum() == 0 or tr.sum() <= X.shape[1] + 1: continue
            beta = _beta_tau(X[tr], y[tr], nD, tau); err += float(((y[te] - X[te] @ beta) ** 2).sum()); cnt += int(te.sum())
        score[tau] = err / cnt if cnt else np.inf
    return min(score, key=score.get)


def variant_of(spec): return (spec["grp"], spec["rigid"], spec["hier"])


def fit_tilt_variant(S, train, variant):
    grp, rigid, hier = variant; joints = ["knee", "ank"] if rigid else TILT_LOWER
    kap, uu, diag = {}, {}, []
    S = S[S["khớp"].isin(joints)].copy()
    keys = [grp_key(grp, vw, lg, dr_) for vw, lg, dr_ in zip(S["view"], S["chân"], S["dir"])]
    S["_g"] = ["|".join(map(str, k)) for k in keys]; kmap = dict(zip(S["_g"], keys))
    for gname in sorted(kmap):
        key = kmap[gname]; g = S[S["_g"] == gname]; tau = select_tau(g, joints, train) if hier else 0.0
        res = _fit_group(g, joints, tau)
        row = dict(variant=f"grp={grp},rigid={rigid},hier={hier}", nhóm=gname, tau=tau, n=len(g))
        if res is None:
            kap[key] = 0.0; diag.append(dict(**row, kappa_cm_per_m=np.nan)); continue
        k, se, u = res; t = k / se if (np.isfinite(se) and se > 0) else np.nan
        k_use = k if hier else _shrink(k, t)
        ks = [r[0] for r in (_fit_group(g[g["vid"] != h], joints, tau) for h in train) if r is not None]      # leave-one-video-out
        jack = float(np.sqrt((len(ks) - 1) / len(ks) * np.sum((np.array(ks) - np.mean(ks)) ** 2))) if len(ks) > 1 else np.nan
        kap[key] = k_use / 100.0
        for (lg, jn), val in u.items(): uu[(key[0], lg, jn)] = val / 100.0
        diag.append(dict(**row, kappa_cm_per_m=k, se=se, t=t, kappa_dùng=k_use / 100.0,
                         lovo_min=float(np.min(ks)) if ks else np.nan, lovo_max=float(np.max(ks)) if ks else np.nan, jackknife_se=jack))
    return dict(kappa=kap, u=uu), diag


def fit_fold(train, modes):
    S = stride_joint_df(train); dr, ddiag = fit_dr(S); tilt, tdiag = {}, []
    for m in modes:
        sp = MODEL_SPECS[m]
        if sp["kind"] != "tilt" or variant_of(sp) in tilt: continue
        tilt[variant_of(sp)], dg = fit_tilt_variant(S, train, variant_of(sp)); tdiag += dg
    return dict(dr=dr, TILT=tilt), ddiag, tdiag


# --- Chẩn đoán κ theo (view, chân, chiều đi): in gọn, phần chi tiết lưu CSV ---
def kappa_diagnostics(S, out_dir):
    J = ["knee", "ank"]; Sj = S[S["khớp"].isin(J)]

    def fit(g):
        r = _fit_group(g, J, 0.0)
        return (np.nan, np.nan) if r is None else (r[0], r[1])

    pooled = []
    for (view, leg, d_), g in Sj.groupby(["view", "chân", "dir"]):
        k, se = fit(g); pooled.append(dict(view=view, chân=leg, dir=d_, kappa_cm_per_m=k, se=se, n=len(g)))
    pooled = pd.DataFrame(pooled)
    pat = []
    for view, g in pooled.groupby("view"):
        k = {(r["chân"], r["dir"]): r["kappa_cm_per_m"] for _, r in g.iterrows()}
        if not all(c in k for c in [("T", 1), ("T", -1), ("P", 1), ("P", -1)]): continue
        vals = np.array(list(k.values()))
        pat.append(dict(view=view, k_T_xuôi=k[("T", 1)], k_T_ngược=k[("T", -1)], k_P_xuôi=k[("P", 1)], k_P_ngược=k[("P", -1)],
                        dư_hiệu_chuẩn=float(np.mean(np.abs(vals - vals.mean()))),
                        dư_gắn_cơ_thể=(abs(k[("T", 1)] + k[("T", -1)]) + abs(k[("P", 1)] + k[("P", -1)])) / 4,
                        dư_gần_xa=(abs(k[("T", 1)] - k[("P", -1)]) + abs(k[("P", 1)] - k[("T", -1)])) / 4))
    pat = pd.DataFrame(pat)
    per_vid = []
    for (view, leg, vid), g in Sj.groupby(["view", "chân", "vid"]):
        k, se = fit(g)
        per_vid.append(dict(người=PERSON[vid], view=view, chân=leg, dir=DIR_SIGN[vid], vid=vid, kappa=k, se=se,
                            cx_span=float(g["cx"].max() - g["cx"].min()), n=len(g)))
    per_vid = pd.DataFrame(per_vid)
    per_person = []
    for (view, leg, d_, ng), g in Sj.groupby(["view", "chân", "dir", "người"]):
        k, se = fit(g); per_person.append(dict(view=view, chân=leg, dir=d_, người=ng, kappa=k, se=se, n=len(g)))
    pooled.to_csv(out_dir / "K1_kappa_pooled.csv", index=False); pat.to_csv(out_dir / "K2_pattern_scores.csv", index=False)
    per_vid.to_csv(out_dir / "K3_kappa_per_video.csv", index=False)
    pd.DataFrame(per_person).to_csv(out_dir / "K4_kappa_per_person.csv", index=False)
    print("\n=== κ (cm/m) theo (view, chân, chiều đi), gộp 2 người ===")
    print(pooled.round(2).to_string(index=False))
    print("\n=== Khớp mẫu: dư nhỏ = hợp hơn (hiệu chuẩn ⊂ gần-xa; chỉ mang tính mô tả) ===")
    print(pat.round(2).to_string(index=False))
    print("\n=== κ (cm/m) TỪNG VIDEO (cặp lặp: 8385-8387 | 8386-8388 | 8389-8391 | 8390-8392) ===")
    print(per_vid.pivot_table(index=["người", "view", "chân", "dir"], columns="vid", values="kappa").round(1).to_string())
    print(f"(SE, cx_span, κ theo từng người: {out_dir}/K3_*.csv, K4_*.csv)")


kappa_diagnostics(S_ALL, ROOT)


# ===================== 5. TẠO ĐẦU VÀO 2D ĐÃ HIỆU CHỈNH =====================
def tilt_shift(spec, tp, view, leg, jname, h_j, h_ank, cx, d_dir):
    """Dịch (m) theo a_g cho 1 khớp trong mô hình tilt. Vật rắn: điểm bàn chân dùng đúng dịch của cổ chân."""
    vk = OTHER_VIEW[view] if spec.get("swap") else view
    kap = tp["kappa"].get(grp_key(spec["grp"], vk, leg, d_dir), 0.0)
    rigid_foot = spec["rigid"] and jname in FOOT_J
    jj, hh = ("ank", h_ank) if rigid_foot else (jname, h_j)
    u = tp["u"].get((vk, leg, jj), 0.0)
    return spec.get("sign", 1) * (-(kap * hh + u) * cx)


def rotate_foot_with_shank(X_fill, X_raw, X_corr, leg):
    ank, kn = JOINT_IDS[leg]["ank"], JOINT_IDS[leg]["knee"]
    ang = lambda v: np.arctan2(v @ a_g, v @ NG)
    d = (ang(X_corr[:, ank] - X_corr[:, kn]) - ang(X_fill[:, ank] - X_fill[:, kn]) + np.pi) % (2 * np.pi) - np.pi
    t_idx = np.arange(len(d))
    ok_d = np.isfinite(d)
    d = np.interp(t_idx, t_idx[ok_d], d[ok_d]) if ok_d.sum() >= 2 else np.zeros(len(d))
    ank_shift = X_corr[:, ank] - X_fill[:, ank]
    ok_a = np.isfinite(ank_shift).all(1)
    if ok_a.sum() >= 2:
        for k in range(3):
            ank_shift[:, k] = np.interp(t_idx, t_idx[ok_a], ank_shift[ok_a, k])
    ank_corr = X_fill[:, ank] + ank_shift
    c, s = np.cos(d), np.sin(d)
    for j in FOOT_J:
        jid = JOINT_IDS[leg][j]
        r = X_fill[:, jid] - X_fill[:, ank]
        ra, rn = r @ a_g, r @ NG
        r_perp = r - ra[:, None] * a_g - rn[:, None] * NG
        ra2, rn2 = ra * c + rn * s, rn * c - ra * s
        new = ank_corr + ra2[:, None] * a_g + rn2[:, None] * NG + r_perp
        X_corr[:, jid] = np.where(np.isfinite(X_raw[:, jid]), new, np.nan)


def build_corrected_npz(video, out, fold_name, mode, params):
    dv = D[video]; raw_out = copy.deepcopy(dv["raw_2d"]); spec = MODEL_SPECS[mode]
    for view, mirror in (("REAL", False), ("MIR", True)):
        kp_orig = dv["real"].copy() if view == "REAL" else dv["mir_can"].copy()
        vw = dv["views"][view]; X_corr = vw["X_raw"].copy(); cx = vw["cx"]
        for leg in LEGS:
            hip = LEGS[leg]["hip"]; Hd = lambda jid: (vw["X_fill"][:, jid] - vw["X_fill"][:, hip]) @ NG
            if spec["kind"] == "chain":
                j_list = ["knee", "sh", "ank"] if spec.get("footrot") else CHAIN_JOINTS
                for jname in j_list:
                    X_corr[:, JOINT_IDS[leg][jname]] += (-params["dr"][(view, leg)][jname] * cx)[:, None] * a_g[None, :]
            else:
                if spec.get("sh", True):
                    vk_sh = OTHER_VIEW[view] if spec.get("swap") else view
                    X_corr[:, JOINT_IDS[leg]["sh"]] += spec.get("sign", 1) * (-params["dr"][(vk_sh, leg)]["sh"] * cx)[:, None] * a_g[None, :]
                tp = params["TILT"][variant_of(spec)]; h_ank = Hd(JOINT_IDS[leg]["ank"])
                t_list = ["knee", "ank"] if spec.get("footrot") else TILT_LOWER
                for jname in t_list:
                    jid = JOINT_IDS[leg][jname]
                    X_corr[:, jid] += tilt_shift(spec, tp, view, leg, jname, Hd(jid), h_ank, cx, DIR_SIGN[video])[:, None] * a_g[None, :]
            if spec.get("footrot"):
                rotate_foot_with_shank(vw["X_fill"], vw["X_raw"], X_corr, leg)
        uv = from_plane(X_corr[:, J_NEED], mirror, dv["n"], dv["d"])
        valid = np.isfinite(uv).all(axis=2) & np.isfinite(kp_orig[:, J_NEED, :2]).all(axis=2)
        kp_new = kp_orig.copy()
        for i_loc, j_glob in enumerate(J_NEED):
            ok = valid[:, i_loc]; kp_new[ok, j_glob, :2] = uv[ok, i_loc]
        if view == "MIR" and dv["swap"].any():
            kp_new[dv["swap"]] = kp_new[dv["swap"]][:, LR_PERM, :]
        for target_key in (["real_kpts"] if view == "REAL" else dv["mir_keys"]):
            raw_out[target_key] = kp_new
    d_ = out / "CORRECTED_INPUTS" / mode / fold_name; d_.mkdir(parents=True, exist_ok=True)
    p = d_ / f"{video}_filtered.npz"; np.savez_compressed(p, **raw_out); return p


def ensure_refined(out, mode, fold_name, v, params):
    ref_dir = out / "REFINED" / mode / fold_name
    if REUSE and _find(ref_dir, v, "refined") is not None: return _find(ref_dir, v, "refined")
    if not RUN_PIPELINE: return None
    try:
        cin = build_corrected_npz(v, out, fold_name, mode, params)
        d3 = run_dlt(cin, out / "DLT" / mode / fold_name, v)
        return run_refine(d3, ref_dir, v)
    except Exception as e:
        msg = f"{mode}/{fold_name}/{v}: {str(e)[-400:]}"; ERRORS.append(msg); print("  [LỖI]", msg.splitlines()[0]); return None


# ===================== 6. ĐÁNH GIÁ =====================
def load_ref(path):
    with np.load(path, allow_pickle=True) as z:
        P = fill_nan(z["pose_3d_cam"].astype(float), J_NEED)
        rp = np.asarray(z["reproj_error"], float) if "reproj_error" in z.files else None
        valid = z["valid_mask"].astype(bool) if "valid_mask" in z.files else np.isfinite(P).all(2)
    return P, rp, valid


def seg_angle(vv, u): return np.degrees(np.arctan2(vv @ u, vv @ NG))


def angles_one_pose(P, u, s):
    th = seg_angle(P[:, s["knee"]] - P[:, s["hip"]], u); sh = seg_angle(P[:, s["ank"]] - P[:, s["knee"]], u)
    ft = seg_angle(P[:, s["toe"]] - P[:, s["heel"]], u)
    tr = 0.5 * (P[:, 5] + P[:, 6]) - 0.5 * (P[:, 11] + P[:, 12]); phi = np.degrees(np.arctan2(tr @ u, -(tr @ NG)))
    return dict(hip=th + phi, knee=th - sh, ank=ft - sh - 90.0, thigh=th, shank=sh, foot=ft, trunk=phi)   # góc khớp = tổ hợp góc đoạn


def zeni_events(P, hipm, u, fps, s, a, b):
    xh = median_filter((P[:, s["heel"]] - hipm) @ u, 5, mode="nearest")
    hs, _ = find_peaks(xh, distance=max(1, int(0.8 * fps)), prominence=HS_PROM)
    return hs[(hs >= a) & (hs <= b)]


def cmc(Y):
    Y = np.asarray(Y, float); M, F = Y.shape
    if M < 2: return np.nan
    r = 1 - (((Y - Y.mean(0)) ** 2).sum() / (F * (M - 1))) / (((Y - Y.mean()) ** 2).sum() / (F * M - 1))
    return float(np.sqrt(r)) if r >= 0 else np.nan


EV = {}      # cửa sổ/hướng đi/sự kiện bước từ BASELINE refined -> mọi điều kiện dùng đúng cùng các chu kỳ
for v in VIDS:
    Pb, _, _ = load_ref(REF_BASE[v]); fps = D[v]["fps"]; hipm = 0.5 * (Pb[:, 11] + Pb[:, 12])
    hxy = median_filter(hipm - np.outer(hipm @ NG, NG), size=(15, 1), mode="nearest")
    sp = uniform_filter1d(np.linalg.norm(np.gradient(hxy, axis=0), axis=1) * fps, max(1, int(fps * 0.5)))
    mv = np.flatnonzero(sp > WALK_V_MIN); m = int(TRIM_S * fps); a, b = mv[0] + m, mv[-1] - m
    u = hxy[b] - hxy[a]; u /= np.linalg.norm(u)
    EV[v] = dict(u=u, a=a, b=b, fps=fps, hipm=hipm, hs={sd: zeni_events(Pb, hipm, u, fps, s, a, b) for sd, s in SIDES.items()})


def cond_curves(cond, refs):
    CY, QUAL = {}, []
    for v in VIDS:
        P, rp, valid = load_ref(refs[v]); ev = EV[v]; A = {sd: angles_one_pose(P, ev["u"], s) for sd, s in SIDES.items()}
        for sd in SIDES:
            hs = ev["hs"][sd]; curves = {j: [] for j in SIGS}
            for k in range(len(hs) - 1):
                i0, i1 = int(hs[k]), int(hs[k + 1])
                if not (0.8 <= (i1 - i0) / ev["fps"] <= 3.0): continue
                idx = np.arange(i0, i1 + 1); tt = np.linspace(i0, i1, 101)
                for j in SIGS: curves[j].append(np.interp(tt, idx, A[sd][j][i0:i1 + 1]))
            CY[(v, sd)] = {j: (np.array(curves[j]) if curves[j] else np.empty((0, 101))) for j in SIGS}
        w = slice(ev["a"], ev["b"] + 1)
        th = 0.5 * (np.linalg.norm(P[:, 13] - P[:, 11], axis=1) + np.linalg.norm(P[:, 14] - P[:, 12], axis=1))[w]
        sk = 0.5 * (np.linalg.norm(P[:, 15] - P[:, 13], axis=1) + np.linalg.norm(P[:, 16] - P[:, 14], axis=1))[w]
        QUAL.append(dict(điều_kiện=cond, vid=v, valid_pct=float(valid.mean() * 100),
                         reproj_real_px=float(np.nanmean(rp[..., 0])) if rp is not None else np.nan,
                         reproj_mir_px=float(np.nanmean(rp[..., 1])) if rp is not None else np.nan,
                         thigh_cv_pct=float(th.std() / th.mean() * 100), shank_cv_pct=float(sk.std() / sk.mean() * 100)))
    return CY, QUAL


def pair_rows(CYall, cond, pairs, tag):
    mc = lambda v, sd, j: (CYall[(cond, v, sd)][j].mean(0) if len(CYall[(cond, v, sd)][j]) else None)
    rows = []
    for v1, v2 in pairs:
        for jn in SIGS:
            r = dict(điều_kiện=cond, nhóm=tag, người=PERSON[v1], cặp=f"{v1[-4:]}-{v2[-4:]}", has_8385=("IMG_8385" in (v1, v2)), khớp=jn)
            for sd in SIDES:
                c1, c2 = mc(v1, sd, jn), mc(v2, sd, jn)
                if c1 is None or c2 is None:
                    r.update({f"CMC_{sd}": np.nan, f"CMC_shape_{sd}": np.nan, f"RMSE_{sd}": np.nan, f"off_{sd}": np.nan}); continue
                r[f"CMC_{sd}"] = cmc([c1, c2]); r[f"CMC_shape_{sd}"] = cmc([c1 - c1.mean(), c2 - c2.mean()])
                r[f"RMSE_{sd}"] = float(np.sqrt(np.mean((c1 - c2) ** 2))); r[f"off_{sd}"] = float(c2.mean() - c1.mean())
            rows.append(r)
    return rows


def side_asym(CYall, conds):
    """mean(P) - mean(T) theo video, theo tín hiệu: tách hip_P-hip_T thành thigh / shank / foot."""
    rows = []
    for c in conds:
        for v in VIDS:
            r = dict(điều_kiện=c, vid=v, người=PERSON[v])
            for j in SIGS:
                a, b = CYall[(c, v, "T")][j], CYall[(c, v, "P")][j]
                r[j] = float(b.mean() - a.mean()) if len(a) and len(b) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def no_harm(PT_rep, PT_dir, conds):
    allp = pd.concat([PT_rep, PT_dir]); rows = []
    for ng in PERSONS:
        for jn in JN:
            for sd in SIDES:
                def st(c):
                    a = allp[(allp["điều_kiện"] == c) & (allp["người"] == ng) & (allp["khớp"] == jn)][f"CMC_shape_{sd}"].mean()
                    m_ = PT_dir[(PT_dir["điều_kiện"] == c) & (PT_dir["người"] == ng) & (PT_dir["khớp"] == jn)][f"off_{sd}"].abs().mean()
                    return a, m_
                b_cmc, b_mae = st("BASELINE")
                for c in conds:
                    if c == "BASELINE": continue
                    cm, ma = st(c); d = cm - b_cmc
                    rows.append(dict(điều_kiện=c, người=ng, khớp=jn, bên=sd, dCMC_shape=d, MAE=ma, MAE_base=b_mae,
                                     harm=bool((d < NOHARM_DCMC) or (ma > b_mae))))
    return pd.DataFrame(rows)


def summary_blocks(conds, PT_rep, PT_dir):
    """OPP = |ngược−xuôi| TB (2 bên, 2 cặp); lặp = |lệch giữa 2 video cùng chiều| (sàn nhiễu); CMC_shape TB mọi cặp."""
    rows = []
    for c in conds:
        for ng in PERSONS:
            for jn in JN:
                sel = lambda PT: PT[(PT["điều_kiện"] == c) & (PT["người"] == ng) & (PT["khớp"] == jn)]
                d, r = sel(PT_dir), sel(PT_rep); both = pd.concat([d, r])
                rows.append(dict(điều_kiện=c, người=ng, khớp=jn,
                                 OPP=float(np.nanmean(np.abs(d[["off_T", "off_P"]].to_numpy(float)))),
                                 lặp=float(np.nanmean(np.abs(r[["off_T", "off_P"]].to_numpy(float)))),
                                 CMC_shape=float(np.nanmean(both[["CMC_shape_T", "CMC_shape_P"]].to_numpy(float)))))
    return pd.DataFrame(rows)


# ---- Bảng ở mức Dx (tuyến tính hóa, không chạy pipeline) ----
def dx_asym(conds, PARAMS_V):
    """A = 0.5*(mean Dx_xuôi + mean Dx_ngược) (cm) của cặp đối hướng cùng người. D0*dir triệt tiêu -> phần còn lại là lệch bề mặt. Hiệu chỉnh tốt => A -> 0."""
    S = S_ALL; c = {k: S[k].to_numpy() for k in ["vid", "view", "chân", "khớp", "k", "Dx", "cx", "z", "dir"]}; N = len(S)
    zank = {(c["vid"][i], c["view"][i], c["chân"][i], c["k"][i]): c["z"][i] for i in range(N) if c["khớp"][i] == "ank"}

    def corr(i, mode):
        dx = c["Dx"][i] * 100.0
        if mode == "BASELINE": return dx
        v, view, leg, j, cx = c["vid"][i], c["view"][i], c["chân"][i], c["khớp"][i], c["cx"][i]; p = PARAMS_V[v]; sp = MODEL_SPECS[mode]
        if sp["kind"] == "chain": return dx - p["dr"][(view, leg)][j] * 100.0 * cx
        if j == "sh":
            if not sp.get("sh", True): return dx
            vk_sh = OTHER_VIEW[view] if sp.get("swap") else view
            return dx - sp.get("sign", 1) * p["dr"][(vk_sh, leg)][j] * 100.0 * cx
        tp = p["TILT"][variant_of(sp)]; vk = OTHER_VIEW[view] if sp.get("swap") else view
        kap = tp["kappa"].get(grp_key(sp["grp"], vk, leg, int(c["dir"][i])), 0.0)
        rig = sp["rigid"] and j in FOOT_J
        z = zank.get((v, view, leg, c["k"][i]), np.nan) if rig else c["z"][i]; jj = "ank" if rig else j
        u = tp["u"].get((vk, leg, jj), 0.0)
        return dx + sp.get("sign", 1) * (-(kap * z + u * cx) * 100.0)

    rows = []
    for mode in conds:
        val = np.array([corr(i, mode) for i in range(N)]); df = S.assign(Dxc=val)
        for v1, v2 in DIR_PAIRS:
            g = df[df["vid"].isin([v1, v2])]
            for (view, leg, j), gg in g.groupby(["view", "chân", "khớp"]):
                a1 = gg[gg["vid"] == v1]["Dxc"].mean(); a2 = gg[gg["vid"] == v2]["Dxc"].mean()
                rows.append(dict(điều_kiện=mode, người=PERSON[v1], cặp=f"{v1[-4:]}-{v2[-4:]}", has_8385=("IMG_8385" in (v1, v2)),
                                 view=view, chân=leg, khớp=j, A_cm=0.5 * (a1 + a2)))
    return pd.DataFrame(rows)


def plot_opp(cv, PT_dir, conds, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True); xs = np.arange(len(conds))
    for ax, jn in zip(axes, JN):
        ax.axhspan(-3, 3, color="#2ecc71", alpha=0.13); ax.axhline(0, color="black", lw=0.8)
        for ci, c in enumerate(conds):
            sub = PT_dir[(PT_dir["điều_kiện"] == c) & (PT_dir["khớp"] == jn)]
            for _, r in sub.iterrows():
                for si, sd in enumerate(SIDES):
                    ax.scatter(ci + (-0.16 if r["người"] == "A" else 0.16) + (si - 0.5) * 0.08, r[f"off_{sd}"],
                               marker="o" if sd == "T" else "s", color=COND_COLORS.get(c, "#333"), edgecolor="black" if r["has_8385"] else "none", s=34, alpha=0.85)
        ax.set_xticks(xs); ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8); ax.set_title(jn); ax.grid(axis="y", ls="--", alpha=0.4)
    axes[0].set_ylabel("ngược − xuôi (độ), từng cặp; trái=A, phải=B; ○=T ▢=P; viền đen = cặp có IMG_8385")
    fig.suptitle(f"[{cv}] Lệch đối hướng theo từng cặp (không median)", fontweight="bold"); plt.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


# ---- OPP theo đoạn (baseline): nghiêng cả khung -> mọi đoạn lệch như nhau, góc khớp không đổi ----
CY_B, Q_B = cond_curves("BASELINE", REF_BASE)
CYall_B = {("BASELINE", v, sd): val for (v, sd), val in CY_B.items()}
bseg = pd.DataFrame(pair_rows(CYall_B, "BASELINE", DIR_PAIRS, "xuôi vs ngược")); bseg.to_csv(ROOT / "B1_baseline_opp_per_pair.csv", index=False)
blocks = []
for sd in SIDES:
    t = bseg.pivot_table(index="người", columns="khớp", values=f"off_{sd}", aggfunc="mean")[list(SIGS)]; t.insert(0, "bên", sd); blocks.append(t)
print("\n=== BASELINE: lệch đối hướng (ngược − xuôi, độ) theo góc khớp và góc đoạn, TB các cặp ===")
print(pd.concat(blocks).reset_index().set_index(["người", "bên"]).round(2).to_string())

# ===================== 7. CHẠY THEO TỪNG CHẾ ĐỘ CV (4 NHÂN CPU) =====================
for cv in CV_RUNS:
    OUT = ROOT / cv; PLOT = OUT / "plots"; PLOT.mkdir(parents=True, exist_ok=True)
    modes = modes_for(cv); REFcv = {m: {} for m in modes}; PARAMS_V = {}; DR_DIAG, T_DIAG = [], []
    print(f"\n{'=' * 30} CV = {cv} | modes = {modes} {'=' * 30}")
    for fold_name, train, test in make_folds(cv):
        if cv != "forward_only": assert not set(train) & set(test)
        else: assert all(DIR_SIGN[v] > 0 for v in train)                         # kappa chưa từng thấy video đi ngược
        if cv == "leave_person_out": assert not {PERSON[v] for v in train} & {PERSON[v] for v in test}
        params, ddiag, tdiag = fit_fold(train, modes)
        DR_DIAG += [dict(fold=fold_name, test_persons="".join(sorted({PERSON[v] for v in test})), **r) for r in ddiag]
        T_DIAG += [dict(fold=fold_name, **r) for r in tdiag]
        for v in test: PARAMS_V[v] = params
        with ThreadPoolExecutor(max_workers=4) as _ex:
            _futs = {_ex.submit(ensure_refined, OUT, m, fold_name, v, params): (m, v) for m in modes for v in test}
            _done, _tot = 0, len(_futs)
            for _f in as_completed(_futs):
                _m, _v = _futs[_f]
                REFcv[_m][_v] = _f.result()
                _done += 1
                if "FOOTROT" in _m:
                    print(f"  [{fold_name}] ({_done}/{_tot}) xong {_m} - {_v}", flush=True)

    pd.DataFrame(DR_DIAG).to_csv(OUT / "T1_dr_params.csv", index=False)
    pd.DataFrame(T_DIAG).to_csv(OUT / "T1_tilt_kappa.csv", index=False)

    conds = ["BASELINE"] + [m for m in modes if all(REFcv[m].get(v) is not None for v in VIDS)]
    skipped = [m for m in modes if m not in conds]
    if skipped: print("Bỏ qua (thiếu file refined):", skipped)

    DX = dx_asym(["BASELINE"] + [m for m in modes], PARAMS_V); DX.to_csv(OUT / "T5_dx_asym.csv", index=False)

    CYall, QUAL = dict(CYall_B), list(Q_B)
    for c in conds:
        if c == "BASELINE": continue
        cy, q = cond_curves(c, REFcv[c]); QUAL += q
        for (v, sd), val in cy.items(): CYall[(c, v, sd)] = val
    PT_rep = pd.DataFrame([r for c in conds for r in pair_rows(CYall, c, REPEAT_PAIRS, "lặp lại")])
    PT_dir = pd.DataFrame([r for c in conds for r in pair_rows(CYall, c, DIR_PAIRS, "xuôi vs ngược")])
    pd.concat([PT_rep, PT_dir]).to_csv(OUT / "pairs.csv", index=False)
    for tag, PT, nm in (("opp", PT_dir, "opp"), ("same", PT_rep, "same")):
        for sd in SIDES:
            val = PT[f"off_{sd}"] if PT is PT_dir else PT[f"off_{sd}"].abs()
            PT.assign(val=val).pivot_table(index=["người", "cặp", "has_8385", "khớp"], columns="điều_kiện", values="val")[conds].to_csv(OUT / f"T2_offset_{nm}_{sd}.csv")
    SA = side_asym(CYall, conds); SA.to_csv(OUT / "T6_side_asym.csv", index=False)
    NH = no_harm(PT_rep, PT_dir, conds); NH.to_csv(OUT / "T7_no_harm.csv", index=False)
    T3 = pd.DataFrame(QUAL).groupby("điều_kiện")[["valid_pct", "reproj_real_px", "reproj_mir_px", "thigh_cv_pct", "shank_cv_pct"]].mean().loc[conds]
    T3.to_csv(OUT / "T3_quality.csv")
    SB = summary_blocks(conds, PT_rep, PT_dir); SB.to_csv(OUT / "T0_summary.csv", index=False)
    plot_opp(cv, PT_dir, conds, PLOT / "fig_opp_per_pair.png")

    # ---- CHỈ IN PHẦN CẦN ĐỌC ----
    order = [(ng, jn) for ng in PERSONS for jn in JN]
    for col, title in (("OPP", "OPP = |ngược − xuôi| (độ), TB 2 bên & 2 cặp (nhỏ = tốt)"),
                       ("lặp", "Sàn nhiễu = |lệch giữa 2 video cùng chiều| (độ)"),
                       ("CMC_shape", "CMC_shape TB mọi cặp (lớn = tốt)")):
        print(f"\n--- [{cv}] {title} ---")
        print(SB.pivot_table(index=["người", "khớp"], columns="điều_kiện", values=col)[conds].reindex(order).round(2).to_string())
    print(f"\n--- [{cv}] Tiêu chí không làm hại: số vi phạm / tổng (ΔCMC_shape ≥ {NOHARM_DCMC} và MAE ≤ baseline) ---")
    if len(NH): print(NH.groupby("điều_kiện")["harm"].agg(vi_phạm="sum", tổng="count").to_string())
    print(f"\n--- [{cv}] Chất lượng refined (TB 8 video) ---"); print(T3.round(3).to_string())
    dxs = DX[DX["khớp"].isin(["knee", "ank"])].assign(absA=lambda d_: d_["A_cm"].abs())
    print(f"\n--- [{cv}] |A| (cm) mức Dx, gối & cổ chân, TB (gần 0 là tốt) ---")
    print(dxs.pivot_table(index="người", columns="điều_kiện", values="absA")[["BASELINE"] + modes].round(2).to_string())
    print(f"Đã lưu tại: {OUT}   (T1,T2,T5,T6,T7, pairs.csv, plots/)")

if ERRORS:
    open(ROOT / "errors.log", "w", encoding="utf-8").write("\n\n".join(ERRORS)); print(f"\n{len(ERRORS)} lỗi, xem {ROOT / 'errors.log'}")


def show(path, n=80):
    """In sau một file CSV đã lưu, vd show(ROOT/'leave_person_out'/'T7_no_harm.csv')."""
    print(pd.read_csv(path).round(3).head(n).to_string(index=False))
