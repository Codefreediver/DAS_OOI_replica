# -*- coding: utf-8 -*-
from pathlib import Path
import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.signal import wiener
from daspy import read, DASDateTime, Section

# ---------- Block 平均（不使用 DASPy 的 downsampling）----------
def block_average(data, x_factor=5, t_factor=5):
    nch, nt = data.shape
    nch_new = nch // x_factor
    nt_new  = nt // t_factor
    if nch_new == 0 or nt_new == 0:
        raise ValueError("block_average: 資料尺寸比 block 還小，請降低 x_factor 或 t_factor。")
    data = data[:nch_new * x_factor, :nt_new * t_factor]
    data_blk = data.reshape(nch_new, x_factor, nt_new, t_factor).mean(axis=(1, 3))
    return data_blk

# ========= 檔案與輸出 =========
INFILE   = r"D:\DAS_OOI\OOIPacCity_UTC_20211102_065824.839.tdms"
OUT_DIR  = Path(r"D:\DAS_OOI\template_matching_t1sx200m")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sec = read(INFILE)

# ========= 參數 =========
SCAN_WHOLE = True
BLOCK_X_FACTOR   = 5
BLOCK_T_FACTOR   = 5
TARGET_FS        = 100.0

BLOCK_ABS        = True
BP_ORDER         = 5
BP_LO, BP_HI     = 10.0, 40.0
WIENER_WIN       = 31

X_MIN, X_MAX = 31000, 37000
REQ_T_MIN = DASDateTime.fromisoformat("2021-11-02T06:58:24+00:00")
REQ_T_MAX = REQ_T_MIN + 15

# 模板大小（論文：4 km × 2 s）
TEMPLATE_DURATION_SEC = 2
APERTURE_CHANNELS     = 400

# 掃描步距（你這版）
t_step = 1.0     # s
x_step = 200.0   # m

# ========= NMS + QC 小工具 =========
try:
    from scipy.ndimage import binary_dilation
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

def non_max_suppression(score_map, k=50, rad_x=2, rad_t=2):
    # Template matching 做完後，移除相鄰重複高峰
    sm = score_map.copy()
    picks = []
    for _ in range(min(k, sm.size)):
        idx = np.argmax(sm); val = sm.flat[idx]  # 找最大值
        if not np.isfinite(val): break           # 沒有可用最大值就結束
        ix, it = np.unravel_index(idx, sm.shape) # 轉回 2D index (x, t)
        picks.append((ix, it, val))
        i0 = max(0, ix - rad_x); i1 = min(sm.shape[0], ix + rad_x + 1)
        j0 = max(0, it - rad_t); j1 = min(sm.shape[1], it + rad_t + 1)
        sm[i0:i1, j0:j1] = -np.inf               # 抑制半徑內其他高峰
    return picks

def build_qc_masks_box(nch, nt, xs_idx, t0_idx, blk_dx, blk_dt,
                       aperture_m, template_len_samples,
                       x_step_m, t_step_s,
                       margin_ch=5, margin_t=2):
    """矩形內框 vs 外環（供 SNR 計算）"""
    inside = np.zeros((nch, nt), dtype=bool)
    outside = np.zeros((nch, nt), dtype=bool)

    half_h_ch = int(round((aperture_m / 2) / blk_dx))
    half_w_t  = int(math.floor(template_len_samples / 2))
    ch_center = int(round(xs_idx * (x_step_m / blk_dx)))
    t_center  = int(round(t0_idx * (t_step_s / blk_dt)))

    r0 = max(0, ch_center - half_h_ch); r1 = min(nch, ch_center + half_h_ch + 1)
    c0 = max(0, t_center  - half_w_t ); c1 = min(nt,  t_center  + half_w_t  + 1)
    if r1 > r0 and c1 > c0:
        inside[r0:r1, c0:c1] = True

    if _HAS_SCIPY:
        struct = np.ones((2*margin_ch+1, 2*margin_t+1), dtype=bool)
        dil = binary_dilation(inside, structure=struct)
        outside = dil & (~inside)
    else:
        rr0 = max(0, r0 - margin_ch); rr1 = min(nch, r1 + margin_ch)
        cc0 = max(0, c0 - margin_t ); cc1 = min(nt,  c1 + margin_t )
        outside[rr0:rr1, cc0:cc1] = True
        outside[r0:r1, c0:c1] = False

    return inside, outside

def compute_snr(data, inside_mask, outside_mask, eps=1e-12):
    S = np.mean(np.abs(data)[inside_mask]) if inside_mask.any() else 0.0
    N = np.mean(np.abs(data)[outside_mask]) if outside_mask.any() else 0.0
    return S / (N + eps)

# ========= 1) 取整段或視窗 =========
if SCAN_WHOLE:
    s_raw = sec.copy()
else:
    T_MIN = max(REQ_T_MIN, sec.start_time)
    T_MAX = max(T_MIN, min(REQ_T_MAX, sec.end_time))
    s_raw = sec.copy().trimming(xmin=X_MIN, xmax=X_MAX, tmin=T_MIN, tmax=T_MAX)

# ========= 2) 相位→應變 + 前處理 =========
s_proc = s_raw.copy()
lam = 1550.12e-9; e = 0.78; n = 1.4682
gl  = getattr(sec, "gauge_length", 30.0)

s_proc.phase2strain(lam, e, n, gl)
s_proc.demeaning().detrending()
s_proc.bandpass(BP_LO, BP_HI, corners=BP_ORDER)

ds_factor = max(1, int(round(s_proc.fs / TARGET_FS)))
if ds_factor > 1:
    s_proc.downsampling(tint=ds_factor)

try:
    s_proc.fk_filter(mode='retain', vmin=1400, vmax=15000, flag=0, edge=0.1)
except Exception:
    pass
try:
    s_proc.common_mode_noise_removal().spike_removal()
except Exception:
    pass

s_proc.data = wiener(s_proc.data, mysize=(1, WIENER_WIN))
s_proc.normalization(method='MAD')
s_proc.data = np.arcsinh(1.0 * s_proc.data)

# ========= 3) Block 化 =========
proc_data = np.abs(s_proc.data) if BLOCK_ABS else s_proc.data
blk_data = block_average(proc_data, x_factor=BLOCK_X_FACTOR, t_factor=BLOCK_T_FACTOR)

blk_dx = s_proc.dx * BLOCK_X_FACTOR
blk_fs = s_proc.fs / BLOCK_T_FACTOR
blk_dt = 1.0 / blk_fs
blk_start_distance = s_proc.start_distance

s_blk = Section(
    blk_data, dx=blk_dx, fs=blk_fs,
    start_channel=s_proc.start_channel,
    start_distance=blk_start_distance,
    start_time=s_proc.start_time,
    gauge_length=(getattr(s_proc, 'gauge_length', None) + s_proc.dx*(BLOCK_X_FACTOR-1)) if getattr(s_proc, 'gauge_length', None) is not None else None,
    headers=getattr(s_proc, 'headers', None),
    source=getattr(s_proc, 'source', None),
    source_type=getattr(s_proc, 'source_type', None)
)

nch_blk, nt_blk = s_blk.data.shape
x_dist  = s_blk.start_distance + np.arange(nch_blk) * s_blk.dx
T_total = nt_blk * blk_dt

# ========== Template & 掃描格點 ==========
template_block_len   = int(np.round(TEMPLATE_DURATION_SEC * blk_fs))  # 2 s * (200/5)=40
aperture_channels    = APERTURE_CHANNELS
aperture_m           = aperture_channels * blk_dx
template_duration    = template_block_len * blk_dt

PLOT_T_MAX = min(T_total, 15.0)
t0_grid = np.arange(0.0, PLOT_T_MAX + 1e-6, t_step)

if SCAN_WHOLE:
    xs_min, xs_max = x_dist[0], x_dist[-1]
else:
    xs_min, xs_max = X_MIN, X_MAX
xs_grid = np.arange(xs_min, xs_max + 0.5 * x_step, x_step)

# =========== Physical template scanning ===========
c_sound = 1480.0
z_depth = 300.0
t_sigma = 0.10   # s

def gaussian_time_kernel(t, t_center, sigma):
    return np.exp(-0.5 * ((t - t_center)/sigma)**2)

score_map = np.zeros((len(xs_grid), len(t0_grid)), dtype=float)
data_p1, data_p99 = np.percentile(s_blk.data, [1, 99])

for i_xs, xs in enumerate(xs_grid):
    dx_arr = np.abs(x_dist - xs)
    spatial_mask = dx_arr <= (aperture_m / 2.0)
    if not np.any(spatial_mask): 
        continue
    channel_indices = np.where(spatial_mask)[0]

    r_arr = np.sqrt(dx_arr[channel_indices]**2 + z_depth**2) + 1e-9
    amp_geom = (1.0 / r_arr) * ((dx_arr[channel_indices] / r_arr)**2)  # 1/r * cos^2

    for j_t0, t0 in enumerate(t0_grid):
        t_arr = t0 + (r_arr / c_sound)          # 到時
        k_center = np.rint(t_arr / blk_dt).astype(int)

        acc = 0.0; wsum = 0.0
        half_len = template_block_len // 2

        for idx_chan_i, ch in enumerate(channel_indices):
            kc = k_center[idx_chan_i]
            k_start = kc - half_len
            k_end   = k_start + template_block_len - 1

            k_valid_start = max(0, k_start)
            k_valid_end   = min(nt_blk - 1, k_end)
            if k_valid_end < k_valid_start: 
                continue

            time_idxs = np.arange(k_valid_start, k_valid_end + 1, dtype=int)
            t_near = time_idxs * blk_dt

            w_time = gaussian_time_kernel(t_near, t_arr[idx_chan_i], t_sigma)
            w = amp_geom[idx_chan_i] * w_time
            s_vals = s_blk.data[ch, time_idxs]

            acc  += np.sum(w * s_vals)
            wsum += np.sum(w)

        score_map[i_xs, j_t0] = (acc / wsum) if wsum > 0 else 0.0

# ---- Top-5（經 QC 篩選） ----
best_idx = np.unravel_index(np.argmax(score_map), score_map.shape)
best_xs = xs_grid[best_idx[0]]; best_t0 = t0_grid[best_idx[1]]

nms_rad_x = max(1, int(round((aperture_m/2) / x_step)))
nms_rad_t = max(1, int(round((template_duration/2) / t_step)))
nms_picks = non_max_suppression(score_map, k=20, rad_x=nms_rad_x, rad_t=nms_rad_t)
top_candidates = [(ix, it) for ix, it, _ in nms_picks]

SNR_TH = 1.0
qc_margin_ch = 5
qc_margin_t  = 2

keepers = []
for (ix, it) in top_candidates:
    inside_mask, outside_mask = build_qc_masks_box(
        nch=nch_blk, nt=nt_blk,
        xs_idx=ix, t0_idx=it,
        blk_dx=blk_dx, blk_dt=blk_dt,
        aperture_m=aperture_m,
        template_len_samples=template_block_len,
        x_step_m=x_step, t_step_s=t_step,
        margin_ch=qc_margin_ch, margin_t=qc_margin_t
    )
    snr = compute_snr(s_blk.data, inside_mask, outside_mask)
    if snr >= SNR_TH:
        keepers.append((ix, it, snr))

keepers = sorted(keepers, key=lambda x: score_map[x[0], x[1]], reverse=True)[:5]
top5_coords = [(ix, it) for (ix, it, _) in keepers]
top5_snrs   = [snr for (_, _, snr) in keepers]

# ---- 圖 1：score heatmap ----
fig3, ax3 = plt.subplots(figsize=(10, 5))
im3 = ax3.imshow(
    score_map, origin='lower', aspect='auto',
    extent=[0.0, PLOT_T_MAX, xs_grid[0], xs_grid[-1]],
    interpolation='nearest', cmap='jet'
)
plt.colorbar(im3, ax=ax3, orientation='vertical', pad=0.02, label='Template score')
ax3.scatter([best_t0], [best_xs], s=40, c='k', marker='x', label='best')
ax3.set_xlabel("Template start time t0 (s)")
ax3.set_ylabel("Hypothesized source horizontal position xs (m)")
ax3.set_title("Physical template scan (1/r · cos²θ, c=1480 m/s, z=300 m)")
ax3.legend(loc='upper right')
fig3.tight_layout()
fig3.savefig(OUT_DIR / "FIG3_template_physical_scan.png", dpi=300, bbox_inches="tight")
plt.close(fig3)

# ---- 圖 2：Top-5 疊加 ----
fig_top5, ax_top5 = plt.subplots(figsize=(12, 6))
im = ax_top5.imshow(
    s_blk.data, aspect='auto', origin='lower',
    extent=[0.0, min(PLOT_T_MAX, T_total), x_dist[0], x_dist[-1]],
    interpolation='nearest', vmin=data_p1, vmax=data_p99, cmap='jet'
)
cbar = fig_top5.colorbar(im, ax=ax_top5, pad=0.02)
cbar.set_label('Template-weighted signal (arcsinh-MAD norm)')

colors = ['w', 'k', 'y', 'c', 'm']
for ii, (ix, it) in enumerate(top5_coords):
    xs_top = xs_grid[ix]; t0_top = t0_grid[it]
    dx_arr = np.abs(x_dist - xs_top)
    r_arr = np.sqrt(dx_arr**2 + z_depth**2) + 1e-9
    trav = r_arr / c_sound
    t_arr_top = t0_top + trav
    ax_top5.plot(t_arr_top, x_dist, linewidth=1.5,
                 label=(f"top{ii+1}: xs={xs_top:.1f} t0={t0_top:.3f} s "
                        f"score={score_map[ix,it]:.3e} SNR={top5_snrs[ii]:.2f}"),
                 color=colors[ii % len(colors)])
    rect = Rectangle((t0_top, xs_top - 0.5*aperture_m), template_duration, aperture_m,
                     linewidth=1.0, edgecolor=colors[ii % len(colors)], facecolor='none', linestyle='--')
    ax_top5.add_patch(rect)
    ax_top5.scatter([t0_top], [xs_top], c=colors[ii % len(colors)], s=30, marker='x')

ax_top5.set_xlabel("time (s)")
ax_top5.set_ylabel("distance (m)")
ax_top5.set_title("Top 5 template matches overlaid on block data (QC passed)")
ax_top5.set_xlim(0.0, min(PLOT_T_MAX, T_total))
ax_top5.legend(loc='upper right', fontsize='small')
fig_top5.tight_layout()
fig_top5.savefig(OUT_DIR / "FIG3_top5_templates.png", dpi=300, bbox_inches="tight")
plt.close(fig_top5)

# ========= (V) 三個模板（4000 m × 2 s） 以「物理模板」生成  ========

# ==== NEW: 物理模板影像（彎曲 V + 幾何權重）====
def make_physical_template(H, W, blk_dx, blk_dt, xs=0.0, z=300.0, c=1480.0,
                           t0=0.0, sigma_t=0.12):
    """
    生成 HxW 的物理模板影像（彎曲 V + 幾何權重），單位以 block 對齊。
    H: 通道數 (aperture_ch)，W: 時間樣本數 (template_len)
    blk_dx, blk_dt: block 尺度 (m/sample)
    xs: 模板中心的水平座標（以距離軸上的 '0' 為基準）
    z: 假設深度
    """
    # 建 channel 與 time 格點（實際單位）
    x = (np.arange(H) - H//2) * blk_dx     # 讓模板中心在中間，左右各 ~2 km
    t = np.arange(W) * blk_dt              # 模板 2 s → 約 40 samples
    T = np.zeros((H, W), dtype=float)

    # 幾何量
    dx = x - xs
    r = np.sqrt(dx**2 + z**2) + 1e-9
    amp = (1.0/r) * (np.abs(dx)/r)**2      # 1/r · cos^2

    for i in range(H):
        tc = t0 + r[i] / c                 # 該 channel 的到時
        g  = np.exp(-0.5 * ((t - tc)/sigma_t)**2)
        T[i, :] += amp[i] * g

    # 視覺化前的正規化（不影響掃描，只為了看得像論文）
    T = T / (np.percentile(T, 99) + 1e-12)
    return np.clip(T, 0, 1)

# ==== NEW: 從物理模板影像推得 Inside/Outside（彎曲 QC 區域）====
def make_inside_outside_from_template(T, grow_in=(3,2), grow_out=(8,3), thr=0.3):
    """
    從物理模板影像 T 產生 Inside/Outside（彎曲形狀）
    grow_in/grow_out: (channels, time) 的膨脹半徑
    thr: 二值化門檻（相對 T 的最大值）
    """
    core = (T >= thr*np.max(T))
    from scipy.ndimage import binary_dilation
    inside  = binary_dilation(core, structure=np.ones((2*grow_in[0]+1, 2*grow_in[1]+1)))
    outer   = binary_dilation(core, structure=np.ones((2*grow_out[0]+1, 2*grow_out[1]+1)))
    outside = outer & (~inside) & (~core)
    return core, inside, outside

# ==== NEW: 生成並繪圖（大小=400 × template_block_len）====
T_phys = make_physical_template(
    H=APERTURE_CHANNELS, W=template_block_len,
    blk_dx=blk_dx, blk_dt=blk_dt,
    xs=0.0, z=300.0, c=1480.0, t0=0.0, sigma_t=0.12
)
T_core, T_inside, T_outside = make_inside_outside_from_template(
    T_phys, grow_in=(6, 3), grow_out=(14, 5), thr=0.35
)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, title, mat in zip(axes, ["Template", "Inside", "Outside"],
                          [T_phys, T_inside.astype(float), T_outside.astype(float)]):
    im = ax.imshow(mat, origin='lower', aspect='auto', cmap='viridis')
    ax.set_title(title)
    ax.set_xlabel("Time [Blocks]")
    ax.set_ylabel("Channel [Blocks]")
    ax.set_xlim(0, template_block_len-1); ax.set_ylim(0, APERTURE_CHANNELS-1)
fig.tight_layout()
fig.savefig(OUT_DIR / "FIG4_qc_templates_physical.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"All outputs saved to: {OUT_DIR}")
