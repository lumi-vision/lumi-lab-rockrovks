# B2 부분 감광(Partial) + 적색 분리 보정 실행 예시 (모드: base | hold | safe | all, 적색모드: hybrid | abs)
# python Partial\B2\run_partial_1112.py --video <입력영상경로> --output-dir <출력폴더경로> --mode base --no-show
"""Unified CLI & 5-Panel Comparison Plot Runner for LUMI B2 Partial + Separated Red-Channel Dimming (`run_partial_1112.py`).

Supports all three B2 scheduling modes (`base`, `hold`, `safe`, or `all` to run all three)
on top of `vdcoreps`, `vdcorefs`, and `partial_coreops_1112.py`:
  - Default paths are set to `"경로를 입력하세요!"` (never hardcoded).
  - Default execution mode is `"base"` (`--mode base | hold | safe | all`), default red mode `"hybrid"`.
  - Saves original-resolution partially dimmed `.mp4` video (with top-left Korean hazard stroke caption):
      * `base`: `<stem>_partial_dimmed.mp4`
      * `hold`: `<stem>_partial_hold_dimmed.mp4`
      * `safe`: `<stem>_partial_safe_dimmed.mp4`
  - Saves the 5-panel vertical Layout 1 partial comparison chart (`.png`):
      * `base`: `<stem>_partial_graph.png`
      * `hold`: `<stem>_partial_hold_graph.png`
      * `safe`: `<stem>_partial_safe_graph.png`
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Sequence

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import vdcorefs
from vdcoreps import (
    PSEConfig,
    PartialDetectorCache,
    PartialMaskConfig,
    ViewingConfig,
    ViewingProfile,
    analyze_video,
    mask_to_spans,
)
from partial_coreops_1112 import (
    ALPHA_AT_RISK_50,
    ALPHA_AT_RISK_100,
    B2Mode,
    B2PartialConfig,
    B2PartialDimmingResult,
    FADE_DURATION_SEC,
    FEATHER_ANGLE_DEG,
    HALF_HOLD_DURATION_SEC,
    RedMitigationMode,
    TARGET_SAFE_RED_EXCESS,
    TARGET_SAFE_RED_RATIO,
    TEMPORAL_WINDOW_SEC,
    VALID_B2_MODES,
    VALID_RED_MODES,
    dim_video_partial_b2,
)

# Windows Korean font & minus-sign configuration
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ===========================================================================
# Default Standalone Settings (Replace paths or pass --video / --output-dir)
# ===========================================================================
PLACEHOLDER_PATH = "경로를 입력하세요!"
VIDEO_PATH: str = PLACEHOLDER_PATH
OUTPUT_DIR: str = PLACEHOLDER_PATH
DEFAULT_MODE: str = "base"                     # 'base' | 'hold' | 'safe' | 'all'
DEFAULT_RED_MODE: RedMitigationMode = "hybrid" # 'hybrid' (방안 1-B) | 'abs' (방안 1-A)
DEFAULT_PROFILE: ViewingProfile = "laptop"

_MODE_TITLES: dict[B2Mode, str] = {
    "base": "기본형 (코사인 Fade-in/out)",
    "hold": "절반 완화 유지형 (Half-Hold)",
    "safe": "Safe형 (확정 구간 ∪ 4종 지표>=50% + Half-Hold)",
}

_MODE_SUFFIXES: dict[B2Mode, tuple[str, str]] = {
    "base": ("_partial_dimmed.mp4", "_partial_graph.png"),
    "hold": ("_partial_hold_dimmed.mp4", "_partial_hold_graph.png"),
    "safe": ("_partial_safe_dimmed.mp4", "_partial_safe_graph.png"),
}


def _validate_user_path(raw_path: str | Path | None, arg_label: str) -> Path:
    if raw_path is None:
        raise ValueError(f"{arg_label} 경로가 비어 있습니다. '{PLACEHOLDER_PATH}' 대신 실제 경로를 지정해 주세요.")
    text = str(raw_path).strip()
    if not text or "경로를 입력" in text:
        raise ValueError(
            f"{arg_label}에 '{text or PLACEHOLDER_PATH}'가 설정되어 있습니다. "
            f"스크립트 상단 변수 또는 CLI 옵션(--video / --output-dir)으로 실제 경로를 입력해 주세요."
        )
    return Path(text)


def _plot_4metrics_panel(
    ax_left: plt.Axes,
    time_sec: np.ndarray,
    res_df,
    panel_title: str,
    y_label_left: str,
) -> None:
    """Render 3 `[0, 100]` risk metrics on left axis + raw `risk_nomura` `[0, 1]` on aligned right axis."""
    ax_left.plot(
        time_sec,
        res_df["risk_calibrated"],
        color="#dc2626",
        linewidth=1.6,
        label="risk_calibrated (경계=50)",
    )
    ax_left.plot(
        time_sec,
        res_df["risk_ppr_pct"],
        color="#2563eb",
        linewidth=1.3,
        label="risk_ppr_pct (%)",
    )
    ax_left.plot(
        time_sec,
        res_df["risk_vfm_weibull"],
        color="#7c3aed",
        linewidth=1.3,
        label="risk_vfm_weibull (Apple UFM)",
    )
    ax_left.axhline(
        50.0,
        color="#dc2626",
        linestyle=":",
        linewidth=1.15,
        alpha=0.85,
        label="위험 경계 (50.0 / Nomura 0.50)",
    )
    ax_left.set_ylabel(y_label_left, fontsize=10.5, fontweight="bold")
    ax_left.set_title(panel_title, fontsize=11, fontweight="bold", loc="left")
    ax_left.set_ylim(-3.0, 105.0)

    ax_right = ax_left.twinx()
    ax_right.plot(
        time_sec,
        res_df["risk_nomura"],
        color="#0d9488",
        linewidth=1.25,
        linestyle="--",
        alpha=0.9,
        label="risk_nomura 원시값 e(t) (경계=0.5)",
    )
    ax_right.set_ylabel("Nomura e(t) [0-1]", color="#0d9488", fontsize=10)
    ax_right.tick_params(axis="y", labelcolor="#0d9488")
    ax_right.set_ylim(-0.03, 1.05)

    lines_l, labels_l = ax_left.get_legend_handles_labels()
    lines_r, labels_r = ax_right.get_legend_handles_labels()
    ax_left.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", ncol=3, fontsize=8.3)


def plot_and_save_b2_partial_layout_1(
    result: B2PartialDimmingResult,
    save_png_path: str | Path,
    *,
    show_window: bool = False,
) -> Path:
    """Save the 5-panel vertical Layout 1 before/after B2 partial mitigation comparison chart (`.png`)."""
    out_png = Path(save_png_path)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    df_before = result.before.frame_metrics_df
    df_after = result.after.frame_metrics_df
    phys_before = result.before.physical_stats
    phys_after = result.after.physical_stats
    if phys_before is None or phys_after is None:
        raise ValueError("Physical stats are required on both `before` and `after` results for plotting.")

    fps = max(result.fps, 1e-6)
    dt_sec = 1.0 / fps
    time_sec = df_before["timestamp_ms"].to_numpy(dtype=np.float64) / 1000.0
    t_end = float(time_sec[-1] + dt_sec) if len(time_sec) else 1.0

    orig_max_lum = phys_before["max_lum_cd_m2"]
    orig_mean_lum = phys_before["mean_lum_cd_m2"]
    dim_max_lum = phys_after["max_lum_cd_m2"]
    dim_mean_lum = phys_after["mean_lum_cd_m2"]

    confirmed_spans = mask_to_spans(df_before["is_dangerous"].to_numpy(dtype=bool))
    red_spans = mask_to_spans(result.in_red_mask)
    extra_spans = result.extra_safe_runs

    num_iv_before = len(result.before.intervals)
    num_iv_after = len(result.after.intervals)
    video_name = Path(result.input_video_path).name
    mode_title = _MODE_TITLES[result.mode]
    red_label = "방안 1-B 하이브리드" if result.red_mode == "hybrid" else "방안 1-A 절대 상한"
    a50_pct = result.config.alpha_at_risk_50 * 100.0
    a100_pct = result.config.alpha_at_risk_100 * 100.0
    avg_area_pct = (
        100.0 * float(result.active_dimmed_area[result.in_danger_mask].mean())
        if np.any(result.in_danger_mask)
        else 0.0
    )

    if result.mode == "safe":
        n_u_before = int(np.sum(result.over_4metrics_before))
        n_u_after = int(np.sum(result.over_4metrics_after))
        subtitle = (
            f"(확정 위험 구간: {num_iv_before}개 → {num_iv_after}개  |  "
            f"4종>=50%: {n_u_before}f → {n_u_after}f  |  "
            f"평균 감광 면적: {avg_area_pct:.1f}%  |  적색: {red_label}  |  해상도: {result.orig_width}x{result.orig_height})"
        )
    else:
        subtitle = (
            f"(확정 위험 구간: {num_iv_before}개 → {num_iv_after}개  |  "
            f"활성 구간 평균 감광 면적: {avg_area_pct:.1f}%  |  "
            f"적색 모드: {red_label}  |  저장 해상도: {result.orig_width}x{result.orig_height})"
        )

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(14, 16.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.10, 1.10, 1.10, 1.02, 1.06]},
    )
    fig.suptitle(
        f"LUMI B2 부분 감광+적색 분리 보정 [{mode_title}, 1112] 전·후 비교 — {video_name}\n{subtitle}",
        fontsize=13.0,
        fontweight="bold",
        y=0.988,
    )

    # Background interval shading across all 5 panels
    for ax_idx, ax in enumerate(axes):
        for sp_idx, (s_f, e_f) in enumerate(confirmed_spans):
            lbl = "원본 확정 위험 구간" if (ax_idx == 0 and sp_idx == 0) else None
            ax.axvspan(
                float(time_sec[s_f]),
                float(time_sec[e_f] + dt_sec),
                color="#ffcccc",
                alpha=0.33,
                label=lbl,
            )
        for ex_idx, (s_ex, e_ex) in enumerate(extra_spans):
            lbl_ex = "Safe 추가 보정 구간 (4종>=50%)" if (ax_idx == 0 and ex_idx == 0) else None
            ax.axvspan(
                float(time_sec[s_ex]),
                float(time_sec[e_ex] + dt_sec),
                color="#ffe0b2",
                alpha=0.45,
                label=lbl_ex,
            )
        for rd_idx, (s_r, e_r) in enumerate(red_spans):
            lbl_r = "적색 감쇠 활성 구간" if (ax_idx == 4 and rd_idx == 0) else None
            ax.axvspan(
                float(time_sec[s_r]),
                float(time_sec[e_r] + dt_sec),
                color="#ff8a80",
                alpha=0.25 if ax_idx < 4 else 0.36,
                label=lbl_r,
            )
        ax.set_xlim(0.0, t_end)
        ax.grid(True, linestyle="--", alpha=0.4)

    # Panel 1: Physical Luminance (Before vs After)
    ax1 = axes[0]
    ax1.plot(time_sec, orig_max_lum, color="#d62728", linewidth=1.4, alpha=0.85, label="보정 전 최대 물리 휘도 (cd/m²)")
    ax1.plot(time_sec, orig_mean_lum, color="#ff7f0e", linewidth=1.1, linestyle=":", alpha=0.85, label="보정 전 평균 물리 휘도 (cd/m²)")
    ax1.plot(time_sec, dim_max_lum, color="#1f77b4", linewidth=1.6, label="보정 후 최대 물리 휘도 (cd/m²)")
    ax1.plot(time_sec, dim_mean_lum, color="#17becf", linewidth=1.2, linestyle="--", label="보정 후 평균 물리 휘도 (cd/m²)")
    ax1.axhline(20.0, color="#2ca02c", linestyle="--", linewidth=1.2, label="국제 표준 안전 역치 (20 cd/m²)")
    ax1.set_ylabel("물리 휘도 (cd/m²)", fontsize=10.5, fontweight="bold")
    ax1.set_title("① 보정 전 vs 보정 후 프레임별 물리 휘도 변화", fontsize=11, fontweight="bold", loc="left")
    ax1.set_ylim(bottom=0.0)
    ax1.legend(loc="upper right", fontsize=8.4, ncol=3)

    # Panel 2: Before-Mitigation 4 Continuous Risk Metrics
    _plot_4metrics_panel(
        axes[1],
        time_sec,
        df_before,
        panel_title="② 보정 전 4종 연속 위험도 시계열",
        y_label_left="보정 전 위험도 [0-100]",
    )

    # Panel 3: After-Mitigation 4 Continuous Risk Metrics
    _plot_4metrics_panel(
        axes[2],
        time_sec,
        df_after,
        panel_title="③ 보정 후 4종 연속 위험도 시계열",
        y_label_left="보정 후 위험도 [0-100]",
    )

    # Panel 4: Full-Screen Mean G,B Multipliers + Core `alpha_t` + Active Dimmed Area (`mean W_t`)
    ax4 = axes[3]
    ax4.plot(
        time_sec,
        result.mean_gb_linear_multiplier * 100.0,
        color="#16a34a",
        linewidth=1.8,
        label="전체화면 평균 G,B 선형 배율 (mean M_GB, %)",
    )
    ax4.plot(
        time_sec,
        result.mean_gb_srgb_multiplier * 100.0,
        color="#7c3aed",
        linewidth=1.5,
        linestyle="--",
        label="전체화면 평균 G,B 체감 sRGB 배율 (%)",
    )
    ax4.plot(
        time_sec,
        result.alpha_schedule * 100.0,
        color="#64748b",
        linewidth=1.15,
        linestyle=":",
        alpha=0.9,
        label="마스크 코어 G,B 선형 배율 (alpha_t, %)",
    )
    ax4.set_ylabel("G,B 유지 배율 (%)", fontsize=10.5, fontweight="bold")
    ax4.set_title(
        f"④ 전체화면 평균 G,B 배율 및 감광 활성 면적 비율 "
        f"[risk_calibrated 비례: 50→{a50_pct:.0f}%, 100→{a100_pct:.0f}% | {mode_title}]",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax4.set_ylim(-3.0, 105.0)

    ax4_r = ax4.twinx()
    ax4_r.fill_between(
        time_sec,
        0.0,
        result.active_dimmed_area * 100.0,
        color="#f97316",
        alpha=0.14,
    )
    ax4_r.plot(
        time_sec,
        result.active_dimmed_area * 100.0,
        color="#ea580c",
        linewidth=1.4,
        linestyle="-.",
        label="감광 활성 면적 비율 (mean W_t, %)",
    )
    ax4_r.set_ylabel("감광 활성 면적 (%)", color="#ea580c", fontsize=10)
    ax4_r.tick_params(axis="y", labelcolor="#ea580c")
    ax4_r.set_ylim(-3.0, 105.0)

    l4_l, lb4_l = ax4.get_legend_handles_labels()
    l4_r, lb4_r = ax4_r.get_legend_handles_labels()
    ax4.legend(l4_l + l4_r, lb4_l + lb4_r, loc="lower right", fontsize=8.3, ncol=2)

    # Panel 5: Full-Screen Mean R Multipliers + Red Core (`beta_R,t`, `alpha_R,t`) + Red Active Area (`mean W_R,t`)
    ax5 = axes[4]
    ax5.plot(
        time_sec,
        result.mean_r_linear_multiplier * 100.0,
        color="#dc2626",
        linewidth=1.8,
        label="전체화면 평균 적색(R) 선형 배율 (mean M_R, %)",
    )
    ax5.plot(
        time_sec,
        result.mean_r_srgb_multiplier * 100.0,
        color="#f59e0b",
        linewidth=1.45,
        linestyle="--",
        label="전체화면 평균 적색(R) 체감 sRGB 배율 (%)",
    )
    ax5.plot(
        time_sec,
        result.beta_red_schedule * 100.0,
        color="#db2777",
        linewidth=1.35,
        linestyle="-.",
        label="적색 코어 추가 감쇠 배율 (beta_R,t, %)",
    )
    ax5.plot(
        time_sec,
        result.alpha_red_schedule * 100.0,
        color="#7f1d1d",
        linewidth=1.15,
        linestyle=":",
        label="적색 코어 최종 선형 배율 (alpha_R,t = alpha_t·beta_R,t, %)",
    )
    ax5.set_xlabel("시간 (초, sec)", fontsize=11, fontweight="bold")
    ax5.set_ylabel("적색(R) 배율 (%)", fontsize=10.5, fontweight="bold")
    ax5.set_title(
        f"⑤ 전체화면 평균 적색(R) 배율, 코어 적색 배율 및 적색 전용 감광 면적(W_R,t) [{red_label}]",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax5.set_ylim(-3.0, 105.0)

    ax5_r = ax5.twinx()
    ax5_r.fill_between(
        time_sec,
        0.0,
        result.red_active_dimmed_area * 100.0,
        color="#ef4444",
        alpha=0.12,
    )
    ax5_r.plot(
        time_sec,
        result.red_active_dimmed_area * 100.0,
        color="#b91c1c",
        linewidth=1.25,
        linestyle=(0, (3, 1, 1, 1)),
        label="적색 전용 감광 면적 비율 (mean W_R,t, %)",
    )
    ax5_r.set_ylabel("적색 감광 면적 (%)", color="#b91c1c", fontsize=10)
    ax5_r.tick_params(axis="y", labelcolor="#b91c1c")
    ax5_r.set_ylim(-3.0, 105.0)

    l5_l, lb5_l = ax5.get_legend_handles_labels()
    l5_r, lb5_r = ax5_r.get_legend_handles_labels()
    ax5.legend(l5_l + l5_r, lb5_l + lb5_r, loc="lower right", fontsize=8.1, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(out_png, dpi=150)

    if show_window:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    return out_png


def _print_mode_summary(res: B2PartialDimmingResult, out_png: Path, elapsed_sec: float) -> None:
    min_mean_gb_lin = float(np.min(res.mean_gb_linear_multiplier)) if len(res.mean_gb_linear_multiplier) else 1.0
    min_mean_gb_srgb = float(np.min(res.mean_gb_srgb_multiplier)) if len(res.mean_gb_srgb_multiplier) else 1.0
    min_core_gb_lin = float(np.min(res.alpha_schedule)) if len(res.alpha_schedule) else 1.0
    min_core_gb_srgb = min_core_gb_lin ** (1.0 / 2.4)

    min_beta_r = float(np.min(res.beta_red_schedule)) if len(res.beta_red_schedule) else 1.0
    min_core_r_lin = float(np.min(res.alpha_red_schedule)) if len(res.alpha_red_schedule) else 1.0
    min_core_r_srgb = min_core_r_lin ** (1.0 / 2.4)
    min_mean_r_lin = float(np.min(res.mean_r_linear_multiplier)) if len(res.mean_r_linear_multiplier) else 1.0
    min_mean_r_srgb = float(np.min(res.mean_r_srgb_multiplier)) if len(res.mean_r_srgb_multiplier) else 1.0

    if np.any(res.in_danger_mask):
        avg_area_pct = 100.0 * float(res.active_dimmed_area[res.in_danger_mask].mean())
        peak_area_pct = 100.0 * float(res.active_dimmed_area.max())
        avg_gb_lin_pct = 100.0 * float(res.mean_gb_linear_multiplier[res.in_danger_mask].mean())
        avg_gb_srgb_pct = 100.0 * float(res.mean_gb_srgb_multiplier[res.in_danger_mask].mean())
        avg_r_lin_pct = 100.0 * float(res.mean_r_linear_multiplier[res.in_danger_mask].mean())
        avg_r_srgb_pct = 100.0 * float(res.mean_r_srgb_multiplier[res.in_danger_mask].mean())
    else:
        avg_area_pct = 0.0
        peak_area_pct = 100.0 * float(res.active_dimmed_area.max()) if len(res.active_dimmed_area) else 0.0
        avg_gb_lin_pct = 100.0
        avg_gb_srgb_pct = 100.0
        avg_r_lin_pct = 100.0
        avg_r_srgb_pct = 100.0

    avg_red_area_pct = (
        100.0 * float(res.red_active_dimmed_area[res.in_red_mask].mean())
        if np.any(res.in_red_mask)
        else 0.0
    )

    before_cnt = len(res.before.intervals)
    after_cnt = len(res.after.intervals)
    red_label = "hybrid (방안 1-B)" if res.red_mode == "hybrid" else "abs (방안 1-A)"

    print("-" * 96)
    print(
        f"[모드: {res.mode.upper()} — {_MODE_TITLES[res.mode]} | red_mode={red_label}] "
        f"(소요 시간: {elapsed_sec:.2f}s)"
    )
    print(
        f" - 원본/저장 해상도   : {res.orig_width}x{res.orig_height} "
        f"(분석 해상도: {res.analysis_width}x{res.analysis_height}, {res.fps:.2f} fps, 총 {res.total_frames}f)"
    )
    print(
        f" - B2 비례 매핑       : risk_calibrated 50.0 → 선형 {res.config.alpha_at_risk_50 * 100:.1f}%  |  "
        f"100.0 → 선형 {res.effective_alpha_at_100 * 100:.2f}% (L_max={res.l_max_cd_m2:.0f} cd/m^2)  "
        f"(적색 상한: excess<={res.config.target_safe_red_excess}, ratio<={res.config.target_safe_red_ratio})"
    )
    print(f" - 확정 위험 구간     : 보정 전 {before_cnt}개  →  보정 후 {after_cnt}개")
    if res.mode == "safe":
        n_u_b = int(np.sum(res.over_4metrics_before))
        n_u_a = int(np.sum(res.over_4metrics_after))
        print(
            f" - 4종>=50% 합집합    : 보정 전 {n_u_b}프레임 (추가 구간 {len(res.extra_safe_runs)}개)  →  보정 후 {n_u_a}프레임"
        )
    print(
        f" - 감광 활성 면적 비율: 일반 평균 {avg_area_pct:.2f}% (최대 {peak_area_pct:.2f}%) | "
        f"적색 전용 평균 {avg_red_area_pct:.2f}%"
    )
    print(
        f" - 전체화면 평균 G,B  : 최소 선형 {min_mean_gb_lin * 100:.2f}% (sRGB {min_mean_gb_srgb * 100:.2f}%) | "
        f"활성 평균 선형 {avg_gb_lin_pct:.2f}% (sRGB {avg_gb_srgb_pct:.2f}%) | "
        f"코어 최소 {min_core_gb_lin * 100:.2f}% (sRGB {min_core_gb_srgb * 100:.2f}%)"
    )
    print(
        f" - 전체화면 평균 적색R: 최소 선형 {min_mean_r_lin * 100:.2f}% (sRGB {min_mean_r_srgb * 100:.2f}%) | "
        f"활성 평균 선형 {avg_r_lin_pct:.2f}% (sRGB {avg_r_srgb_pct:.2f}%) | "
        f"코어 추가 beta_R={min_beta_r * 100:.2f}%, 최종 alpha_R={min_core_r_lin * 100:.2f}% (sRGB {min_core_r_srgb * 100:.2f}%)"
    )
    if after_cnt == 0:
        print(" - 사후 검증 결과     : [검증 완료] 7대 광과민성 위험 구간이 모두 제거되었습니다 (안전).")
    else:
        rem = ", ".join(f"[{r.label}] {r.start_frame}~{r.end_frame}" for r in res.after.intervals)
        print(f" - 사후 검증 결과     : [B2 고유 비례 결과] 잔여 위험 구간 {after_cnt}개 — {rem}")
    cap_state = (
        f"활성 (배율 {res.config.caption_scale:.2f}x, 외곽선 한글 자막)"
        if res.config.show_hazard_caption
        else "비활성"
    )
    print(f" - 위험 구분 자막     : {cap_state}")
    print(f" - 보정 영상 저장     : {res.output_video_path}")
    print(f" - 비교 그래프 저장   : {out_png}")


def run_partial_dimming(
    video_path: str | Path = VIDEO_PATH,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    mode: str = DEFAULT_MODE,
    red_mode: RedMitigationMode = DEFAULT_RED_MODE,
    viewing: ViewingConfig | None = None,
    pse: PSEConfig | None = None,
    device: str | None = None,
    alpha_at_risk_50: float = ALPHA_AT_RISK_50,
    alpha_at_risk_100: float = ALPHA_AT_RISK_100,
    target_safe_red_excess: float = TARGET_SAFE_RED_EXCESS,
    target_safe_red_ratio: float = TARGET_SAFE_RED_RATIO,
    fade_duration_sec: float = FADE_DURATION_SEC,
    half_hold_duration_sec: float = HALF_HOLD_DURATION_SEC,
    temporal_window_sec: float = TEMPORAL_WINDOW_SEC,
    feather_angle_deg: float = FEATHER_ANGLE_DEG,
    enforce_zero_residual: bool = False,
    show_hazard_caption: bool = True,
    caption_scale: float = 1.0,
    show_window: bool = False,
) -> dict[B2Mode, B2PartialDimmingResult]:
    """Execute B2 partial dimming for `base`, `hold`, `safe`, or `all` modes and save `.mp4` + `.png`."""
    in_video = _validate_user_path(video_path, "입력 영상(VIDEO_PATH / --video)")
    out_folder = _validate_user_path(output_dir, "출력 폴더(OUTPUT_DIR / --output-dir)")
    if not in_video.exists():
        raise FileNotFoundError(f"입력 영상 파일을 찾을 수 없습니다: {in_video}")

    mode_clean = mode.strip().lower()
    if mode_clean == "all":
        target_modes: list[B2Mode] = list(VALID_B2_MODES)
    elif mode_clean in VALID_B2_MODES:
        target_modes = [mode_clean]  # type: ignore[list-item]
    else:
        raise ValueError(f"지원하지 않는 모드입니다: {mode!r} (선택 가능: base, hold, safe, all)")

    if red_mode not in VALID_RED_MODES:
        raise ValueError(f"지원하지 않는 red_mode입니다: {red_mode!r} (선택 가능: {VALID_RED_MODES})")

    out_folder.mkdir(parents=True, exist_ok=True)
    view_cfg = viewing or ViewingConfig(profile=DEFAULT_PROFILE)
    pse_cfg = pse or PSEConfig()
    mask_cfg = B2PartialConfig(
        temporal_window_sec=temporal_window_sec,
        fade_duration_sec=fade_duration_sec,
        half_hold_duration_sec=half_hold_duration_sec,
        feather_angle_deg=feather_angle_deg,
    ).to_mask_config()
    p_cache: PartialDetectorCache = {}
    v_cache: vdcorefs.DetectorCache = {}

    print("=" * 96)
    print("[LUMI B2 부분 감광+적색 분리 보정 실행 (1112, vdcoreps + risk_calibrated 비례 + 적색 전용 마스크)]")
    print(f" - 입력 영상 : {in_video}")
    print(f" - 출력 폴더 : {out_folder}")
    print(f" - 실행 모드 : {', '.join(m.upper() for m in target_modes)} (red_mode={red_mode})")
    print("=" * 96)

    # Run Pass 1 once (`vdcoreps.analyze_video`) and share across requested mode(s)
    t_p1 = time.perf_counter()
    pass1_res = analyze_video(
        in_video,
        viewing=view_cfg,
        pse=pse_cfg,
        mask_config=mask_cfg,
        device=device,
        collect_physical_stats=True,
        collect_masks=True,
        detector_cache=p_cache,
    )
    p1_elapsed = time.perf_counter() - t_p1
    cats_before = ", ".join(pass1_res.active_labels) if pass1_res.active_labels else "안전"
    print(
        f"[Pass 1 원본 진단 및 시공간 마스크 추출 완료] {p1_elapsed:.2f}s | "
        f"위험 구간 {len(pass1_res.intervals)}개 ({cats_before})"
    )

    stem = in_video.stem
    results: dict[B2Mode, B2PartialDimmingResult] = {}

    for m in target_modes:
        vid_suffix, png_suffix = _MODE_SUFFIXES[m]
        out_mp4 = out_folder / f"{stem}{vid_suffix}"
        out_png = out_folder / f"{stem}{png_suffix}"

        b2_cfg = B2PartialConfig(
            mode=m,
            red_mode=red_mode,
            alpha_at_risk_50=alpha_at_risk_50,
            alpha_at_risk_100=alpha_at_risk_100,
            target_safe_red_excess=target_safe_red_excess,
            target_safe_red_ratio=target_safe_red_ratio,
            fade_duration_sec=fade_duration_sec,
            half_hold_duration_sec=half_hold_duration_sec,
            temporal_window_sec=temporal_window_sec,
            feather_angle_deg=feather_angle_deg,
            enforce_zero_residual=enforce_zero_residual,
            show_hazard_caption=show_hazard_caption,
            caption_scale=caption_scale,
        )
        t_m = time.perf_counter()
        res_m = dim_video_partial_b2(
            in_video,
            out_mp4,
            b2_config=b2_cfg,
            viewing=view_cfg,
            pse=pse_cfg,
            device=device,
            partial_cache=p_cache,
            verify_cache=v_cache,
            pass1_result=pass1_res,
        )
        plot_and_save_b2_partial_layout_1(res_m, out_png, show_window=show_window)
        elapsed_m = time.perf_counter() - t_m

        _print_mode_summary(res_m, out_png, elapsed_m)
        results[m] = res_m

    print("=" * 96)
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LUMI B2 부분 감광+적색 분리 보정(risk_calibrated 비례 + 적색 전용 마스크) 통합 실행 및 5단 비교 그래프 스크립트 (1112)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=VIDEO_PATH,
        help=f"보정할 원본 동영상 파일 경로 (기본값: {PLACEHOLDER_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default=OUTPUT_DIR,
        help=f"보정 영상(.mp4) 및 그래프(.png) 저장 폴더 경로 (기본값: {PLACEHOLDER_PATH})",
    )
    parser.add_argument(
        "--mode",
        choices=["base", "hold", "safe", "all"],
        default=DEFAULT_MODE,
        help="감광 스케줄링 모드 선택 (기본값: base, 전체 실행: all)",
    )
    parser.add_argument(
        "--red-mode",
        "--red_mode",
        dest="red_mode",
        choices=["hybrid", "abs"],
        default=DEFAULT_RED_MODE,
        help="적색 추가 감쇠 모드 선택 (기본값: hybrid [방안 1-B], abs [방안 1-A])",
    )
    parser.add_argument(
        "--profile",
        choices=["laptop", "desktop", "tv"],
        default=DEFAULT_PROFILE,
        help="시청 환경 프로파일 (기본값: laptop)",
    )
    parser.add_argument("--diagonal-inch", type=float, default=None, help="화면 대각선 크기 (inch)")
    parser.add_argument("--distance-cm", type=float, default=None, help="시청 거리 (cm)")
    parser.add_argument("--l-max", type=float, default=200.0, help="디스플레이 최대 휘도 (cd/m^2)")
    parser.add_argument("--max-width", type=int, default=640, help="탐지 분석 최대 가로 해상도 (기본값: 640)")
    parser.add_argument("--device", type=str, default=None, help="연산 장치 (cuda 또는 cpu)")
    parser.add_argument(
        "--alpha-at-50",
        type=float,
        default=ALPHA_AT_RISK_50,
        help="risk_calibrated = 50.0일 때 선형 밝기 배율 (기본값: 0.50)",
    )
    parser.add_argument(
        "--alpha-at-100",
        type=float,
        default=ALPHA_AT_RISK_100,
        help="risk_calibrated = 100.0일 때 선형 밝기 배율 (기본값: 0.09)",
    )
    parser.add_argument("--fade-sec", type=float, default=FADE_DURATION_SEC, help="코사인 전환 시간 (초, 기본값: 0.20)")
    parser.add_argument(
        "--half-hold-sec",
        type=float,
        default=HALF_HOLD_DURATION_SEC,
        help="절반 완화 유지 시간 (초, 기본값: 0.50)",
    )
    parser.add_argument(
        "--temporal-window-sec",
        type=float,
        default=TEMPORAL_WINDOW_SEC,
        help="점멸 마스크 슬라이딩 시간창 반경 (초, 기본값: 0.16)",
    )
    parser.add_argument(
        "--feather-deg",
        type=float,
        default=FEATHER_ANGLE_DEG,
        help="외곽 단방향 공간 페더링 시야각 폭 (deg, 기본값: 0.40)",
    )
    parser.add_argument(
        "--enforce-zero-residual",
        "--enforce_zero_residual",
        dest="enforce_zero_residual",
        action="store_true",
        help="잔존 위험 구간 발생 시 추가 감쇠 보강을 적용하여 0개로 강제 수렴 (기본값: 비활성 [2-a])",
    )
    parser.add_argument(
        "--no-caption",
        "--no_caption",
        dest="no_caption",
        action="store_true",
        help="좌측 상단 한글 위험 구분 자막 오버레이 비활성화",
    )
    parser.add_argument(
        "--caption-scale",
        "--caption_scale",
        dest="caption_scale",
        type=float,
        default=1.0,
        help="좌측 상단 한글 위험 구분 자막 크기 배율 (기본값: 1.0)",
    )
    parser.add_argument(
        "--no-show",
        "--no_show",
        dest="no_show",
        action="store_true",
        help="그래프 창을 화면에 띄우지 않고 파일로만 저장",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    viewing = ViewingConfig(
        profile=args.profile,
        diagonal_inch=args.diagonal_inch,
        viewing_distance_cm=args.distance_cm,
        l_max_cd_m2=args.l_max,
        analysis_max_width=args.max_width,
    )
    run_partial_dimming(
        video_path=args.video,
        output_dir=args.output_dir,
        mode=args.mode,
        red_mode=args.red_mode,
        viewing=viewing,
        device=args.device,
        alpha_at_risk_50=args.alpha_at_50,
        alpha_at_risk_100=args.alpha_at_100,
        fade_duration_sec=args.fade_sec,
        half_hold_duration_sec=args.half_hold_sec,
        temporal_window_sec=args.temporal_window_sec,
        feather_angle_deg=args.feather_deg,
        enforce_zero_residual=args.enforce_zero_residual,
        show_hazard_caption=not args.no_caption,
        caption_scale=args.caption_scale,
        show_window=not args.no_show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
