# -*- coding: utf-8 -*-
from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.signal import wiener
from daspy import read, DASDateTime, Section
try:
    from daspy import Collection     # 若環境支援，優先使用
    _HAS_COLLECTION = True
except Exception:
    _HAS_COLLECTION = False

# ================== 使用者輸入 ==================
FILES = [
    r"D:\CODES\Rapid_DAS_data\Oregon_North_transmit\OOIPacCity_UTC_20211102_061509.839.tdms",
    r"D:\CODES\Rapid_DAS_data\Oregon_North_transmit\OOIPacCity_UTC_20211102_061524.839.tdms",
    r"D:\CODES\Rapid_DAS_data\Oregon_North_transmit\OOIPacCity_UTC_20211102_061539.839.tdms",
]
OUT_DIR = Path(r"D:\DAS_OOI\template_matching_collection")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 掃描 / 前處理參數（沿用你現有設定，可自行調整）
SCAN_WHOLE       = True
BLOCK_X_FACTOR   = 5
BLOCK_T_FACTOR   = 5
TARGET_FS        = 100.0
BLOCK_ABS        = True
BP_ORDER         = 5
BP_LO, BP_HI     = 10.0, 40.0
WIENER_WIN       = 31

# Template 尺度與掃描格點
TEMPLATE_DURATION_SEC = 2.0     # 2 s
APERTURE_CHANNELS     = 400     # 4 km after 5x block → 400 blocks
t_step = 0.20                   # s (你也可設 1.0 / 0.1 之類)
x_step = 200.0                  # m

# 物理假設
c_sound = 1480.0
z_depth = 300.0
t_sigma = 0.10                  # time kernel (s)

SNR_TH       = 2.0              # QC 門檻
qc_margin_ch = 5
qc_margin_t  = 2

# =============== 小工具 ===============
def block_average(data, x_factor=5, t_factor=5):
    nch, nt = data.shape
    nch_new = nch // x_factor
    nt_new  = nt  // t_factor
    if nch_new == 0 or nt_new == 0:
        raise ValueError("block_average: 資料尺寸比 block 還小，請降低 x_factor 或 t_factor。")
    data = data[:nch_new*x_factor, :nt_new*t_factor]
    return data.reshape(nch_new, x_factor, nt_new, t_factor).mean(axis=(1,3))

def gaussian_time_kernel(t, t_center, sigma):
    return np.exp(-0.5 * ((t - t_center)/sigma)**2)

def non_max_suppression(score_map, k=50, rad_x=2, rad_t=2):
    # 移除相鄰重複高峰（在 xs × t0 平面做 NMS）
    sm = score_map.copy()
    picks = []
    for _ in range(min(k, sm.size)):
        idx = np.argmax(sm); val = sm.flat[idx]
        if not np.isfinite(val): break
        ix, it = np.unravel_index(idx, sm.shape)
        picks.append((ix, it, val))
        i0 = max(0, ix - rad_x); i1 = min(sm.shape[0], ix + rad_x + 1)
        j0 = max(0, it - rad_t); j1 = min(sm.shape[1], it + rad_t + 1)
        sm[i0:i1, j0:j1] = -np.inf
    return picks

def build_qc_masks_box(nch, nt, xs_idx, t0_idx, blk_dx, blk_dt,
                       aperture_m, template_len_samples,
                       x_step_m, t_step_s,
                       margin_ch=5, margin_t=2):
    """矩形內框/外環（for SNR）"""
    inside  = np.zeros((nch, nt), dtype=bool)
    outside = np.zeros((nch, nt), dtype=bool)

    half_h_ch = int(round((aperture_m / 2) / blk_dx))
    half_w_t  = int(math.floor(template_len_samples / 2))
    ch_center = int(round(xs_idx * (x_step_m / blk_dx)))
    t_center  = int(round(t0_idx * (t_step_s / blk_dt)))

    r0 = max(0, ch_center - half_h_ch); r1 = min(nch, ch_center + half_h_ch + 1)
    c0 = max(0, t_center  - half_w_t ); c1 = min(nt,  t_center  + half_w_t  + 1)
    if r1 > r0 and c1 > c0:
        inside[r0:r1, c0:c1] = True

    # 外環用膨脹減掉內框
    try:
        from scipy.ndimage import binary_dilation
        struct = np.ones((2*margin_ch+1, 2*margin_t+1), dtype=bool)
        outside = binary_dilation(inside, structure=struct) & (~inside)
    except Exception:
        rr0 = max(0, r0 - margin_ch); rr1 = min(nch, r1 + margin_ch)
        cc0 = max(0, c0 - margin_t ); cc1 = min(nt,  c1 + margin_t )
        outside[rr0:rr1, cc0:cc1] = True
        outside[r0:r1, c0:c1] = False

    return inside, outside

def compute_snr(data, inside_mask, outside_mask, eps=1e-12):
    S = np.mean(np.abs(data)[inside_mask]) if inside_mask.any() else 0.0
    N = np.mean(np.abs(data)[outside_mask]) if outside_mask.any() else 0.0
    return S / (N + eps)

# =============== 讀取並「時間拼接」三個檔案 ===============
def read_and_concatenate_sections(file_list):
    """優先嘗試 DASPy Collection；若不可用，退回手動拼接。"""
    secs = [read(p) for p in file_list]

    # --- 若有 Collection 而且提供簡單串接，就直接用（保守寫法） ---
    if _HAS_COLLECTION:
        try:
            col = Collection(secs)  # 多數實作支援以 Section list 初始化
            # 若 Collection 有 to_section / concat_time 之類方法可改這裡
            # 這裡保守地手動拼接，因為不同版本 API 可能不同
        except Exception:
            pass

    # --- 保守：手動沿時間軸拼接成一個新的 Section ---
    # 先檢查必要的相容性（fs/dx/起點距離/通道數）
    base = secs[0]
    for s in secs[1:]:
        assert np.isclose(s.fs, base.fs), "fs 不一致，無法沿時間拼接"
        assert np.isclose(s.dx, base.dx), "dx 不一致，無法沿時間拼接"
        assert s.data.shape[0] == base.data.shape[0], "通道數不一致，無法沿時間拼接"
        assert np.isclose(s.start_distance, base.start_distance), "start_distance 不一致"

    data_cat = np.concatenate([s.data, *[t.data for t in secs[1:]]], axis=1)

    # 新的 Section 時間從第一段開始，fs/dx 延用；gauge_length 等中繼資料延用第一段
    sec_cat = Section(
        data_cat,
        dx=base.dx, fs=base.fs,
        start_channel=base.start_channel,
        start_distance=base.start_distance,
        start_time=base.start_time,
        gauge_length=getattr(base, "gauge_length", None),
        headers=getattr(base, "headers", None),
        source=";".join(file_list),
        source_type=getattr(base, "source_type", None)
    )
    return sec_cat

# 讀並串接
sec_all = read_and_concatenate_sections(FILES)

# ================== 前處理（與你現有流程一致） ==================
s_proc = sec_all.copy()

# 相位→應變（若原檔即為 strain 可視需要關閉）
lam = 1550.12e-9; e = 0.78; n = 1.4682
gl  = getattr(sec_all, "gauge_length", 30.0)
s_proc.phase2strain(lam, e, n, gl)

s_proc.demeaning().detrending()
s_proc.bandpass(BP_LO, BP_HI, corners=BP_ORDER)

# 降採樣到 TARGET_FS（整段）
ds_factor = max(1, int(round(s_proc.fs / TARGET_FS)))
if ds_factor > 1:
    s_proc.downsampling(tint=ds_factor)

# 可選濾波/去雜訊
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

# ================== 5×5 block（空間×時間） ==================
proc_data = np.abs(s_proc.data) if BLOCK_ABS else s_proc.data
blk_data  = block_average(proc_data, x_factor=BLOCK_X_FACTOR, t_factor=BLOCK_T_FACTOR)

blk_dx = s_proc.dx * BLOCK_X_FACTOR
blk_fs = s_proc.fs / BLOCK_T_FACTOR
blk_dt = 1.0 / blk_fs

s_blk = Section(
    blk_data,
    dx=blk_dx, fs=blk_fs,
    start_channel=s_proc.start_channel,
    start_distance=s_proc.start_distance,
    start_time=s_proc.start_time,
    gauge_length=(getattr(s_proc, 'gauge_length', None) + s_proc.dx*(BLOCK_X_FACTOR-1)) if getattr(s_proc, 'gauge_length', None) is not None else None,
    headers=getattr(s_proc, 'headers', None),
    source="concatenated",
)

nch_blk, nt_blk = s_blk.data.shape
x_dist  = s_blk.start_distance + np.arange(nch_blk) * s_blk.dx
T_total = nt_blk * blk_dt

# ================== Template 與掃描格點 ==================
template_block_len = int(round(TEMPLATE_DURATION_SEC * blk_fs))  # 約 40
aperture_m         = APERTURE_CHANNELS * blk_dx
template_duration  = template_block_len * blk_dt

# 全段掃描時間格點
t0_grid = np.arange(0.0, max(0.0, T_total) + 1e-9, t_step)
xs_grid = np.arange(x_dist[0], x_dist[-1] + 0.5*x_step, x_step)

# ================== 物理 template-matching（幾何衰減 + cos^2） ==================
score_map = np.zeros((len(xs_grid), len(t0_grid)), dtype=float)
data_p1, data_p99 = np.percentile(s_blk.data, [1, 99])

for i_xs, xs in enumerate(xs_grid):
    dx_arr = np.abs(x_dist - xs)
    spatial_mask = dx_arr <= (aperture_m / 2.0)
    if not np.any(spatial_mask):
        continue
    channel_indices = np.where(spatial_mask)[0]

    r_arr = np.sqrt(dx_arr[channel_indices]**2 + z_depth**2) + 1e-9
    amp_geom = (1.0 / r_arr) * ((dx_arr[channel_indices] / r_arr)**2)  # 1/r · cos²

    for j_t0, t0 in enumerate(t0_grid):
        t_arr    = t0 + (r_arr / c_sound)                     # 每個 channel 的到時
        k_center = np.rint(t_arr / blk_dt).astype(int)

        acc = 0.0; wsum = 0.0
        half_len = template_block_len // 2

        for idx_i, ch in enumerate(channel_indices):
            kc = k_center[idx_i]
            k_start = kc - half_len
            k_end   = k_start + template_block_len - 1

            k_valid_start = max(0, k_start)
            k_valid_end   = min(nt_blk - 1, k_end)
            if k_valid_end < k_valid_start: 
                continue

            time_idxs = np.arange(k_valid_start, k_valid_end + 1, dtype=int)
            t_near    = time_idxs * blk_dt

            w_time = gaussian_time_kernel(t_near, t_arr[idx_i], t_sigma)
            w      = amp_geom[idx_i] * w_time
            s_vals = s_blk.data[ch, time_idxs]

            acc  += np.sum(w * s_vals)
            wsum += np.sum(w)

        score_map[i_xs, j_t0] = (acc / wsum) if wsum > 0 else 0.0

# ================== NMS + QC（SNR 內/外框） ==================
best_idx = np.unravel_index(np.argmax(score_map), score_map.shape)
best_xs  = xs_grid[best_idx[0]]
best_t0  = t0_grid[best_idx[1]]

nms_rad_x = max(1, int(round((aperture_m/2)      / x_step)))
nms_rad_t = max(1, int(round((template_duration/2) / t_step)))
nms_picks = non_max_suppression(score_map, k=30, rad_x=nms_rad_x, rad_t=nms_rad_t)
top_candidates = [(ix, it) for ix, it, _ in nms_picks]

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

# ================== 圖：score heatmap ==================
fig3, ax3 = plt.subplots(figsize=(11, 5))
im3 = ax3.imshow(
    score_map, origin='lower', aspect='auto',
    extent=[t0_grid[0], t0_grid[-1] if len(t0_grid)>1 else 0.0, xs_grid[0], xs_grid[-1]],
    interpolation='nearest', cmap='jet'
)
plt.colorbar(im3, ax=ax3, pad=0.02, label='Template score')
ax3.scatter([best_t0], [best_xs], s=40, c='k', marker='x', label='best')
ax3.set_xlabel("Template start time t0 (s)")
ax3.set_ylabel("Hypothesized source horizontal position xs (m)")
ax3.set_title("Physical template scan on concatenated 3 files (1/r · cos²θ)")
ax3.legend(loc='upper right')
fig3.tight_layout()
fig3.savefig(OUT_DIR / "FIG3_template_physical_scan.png", dpi=300, bbox_inches="tight")
plt.close(fig3)

# ================== 圖：Top-5 疊加在 block 後資料 ==================
fig_top5, ax_top5 = plt.subplots(figsize=(12, 6))
im = ax_top5.imshow(
    s_blk.data, origin='lower', aspect='auto',
    extent=[0.0, T_total, x_dist[0], x_dist[-1]],
    interpolation='nearest',
    vmin=data_p1, vmax=data_p99, cmap='jet'
)
cbar = fig_top5.colorbar(im, ax=ax_top5, pad=0.02)
cbar.set_label('Template-weighted signal (arcsinh-MAD norm)')

colors = ['w', 'k', 'y', 'c', 'm']
for ii, (ix, it) in enumerate(top5_coords):
    xs_top = xs_grid[ix]; t0_top = t0_grid[it]
    dx_arr = np.abs(x_dist - xs_top)
    r_arr  = np.sqrt(dx_arr**2 + z_depth**2) + 1e-9
    t_arr  = t0_top + r_arr / c_sound
    ax_top5.plot(t_arr, x_dist, linewidth=1.5,
                 label=(f"top{ii+1}: xs={xs_top:.1f} m, t0={t0_top:.3f} s, "
                        f"score={score_map[ix,it]:.3e}, SNR={top5_snrs[ii]:.2f}"),
                 color=colors[ii % len(colors)])
    rect = Rectangle((t0_top, xs_top - 0.5*aperture_m), template_duration, aperture_m,
                     linewidth=1.0, edgecolor=colors[ii % len(colors)], facecolor='none', linestyle='--')
    ax_top5.add_patch(rect)
    ax_top5.scatter([t0_top], [xs_top], c=colors[ii % len(colors)], s=30, marker='x')

ax_top5.set_xlabel("time (s)")
ax_top5.set_ylabel("distance (m)")
ax_top5.set_title("Top 5 template matches overlaid on concatenated block data")
ax_top5.set_xlim(0.0, T_total)
ax_top5.legend(loc='upper right', fontsize='small')
fig_top5.tight_layout()
fig_top5.savefig(OUT_DIR / "FIG3_top5_templates.png", dpi=300, bbox_inches="tight")
plt.close(fig_top5)

print(f"All outputs saved to: {OUT_DIR}")
