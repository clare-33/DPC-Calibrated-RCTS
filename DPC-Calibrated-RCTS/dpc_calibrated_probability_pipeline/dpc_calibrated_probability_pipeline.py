
from __future__ import annotations

import argparse
import math
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec

try:
    from sklearn.isotonic import IsotonicRegression
except Exception:  # pragma: no cover
    IsotonicRegression = None

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "孕妇代码", "cluster", "current_week", "candidate_week",
    "raw_prob", "success_prob"
]
OPTIONAL_COLUMNS = [
    "target_week", "event", "recommended_week", "recommended_prob", "is_recommended",
    "年龄", "身高", "体重", "孕妇BMI", "怀孕次数", "生产次数", "IVF妊娠"
]

STRATEGY_ORDER = [
    "RCTS", "RCTS-无鲁棒项", "效用穷举", "原推荐", "阈值80%", "固定14周", "固定16周", "最大概率"
]

ABLATION_ORDER = [
    "完整RCTS", "去除鲁棒校正", "去除cutoff结构", "去除单调凹投影", "不用累计分布转换", "最大概率规则", "固定14周"
]

# Journal-style palette, kept consistent across all plots.
PALETTE = {
    "blue": "#2E5EAA",
    "light_blue": "#8FB3E2",
    "red": "#D04A3A",
    "orange": "#E39C37",
    "green": "#2F8F6B",
    "purple": "#7B5BA7",
    "gray": "#6B7280",
    "light_gray": "#E5E7EB",
    "dark": "#111827",
    "teal": "#0F766E",
    "gold": "#B7791F",
}


@dataclass
class RCTSConfig:
    probability_mode: str = "cdf_from_raw"
    lambda_value: float = 0.05
    threshold_value: float = 0.80
    epsilon_scale: float = 0.25
    max_epsilon: float = 0.15
    fixed_weeks: Tuple[float, float] = (14.0, 16.0)
    min_week: float = 12.0
    max_week: float = 25.0
    enforce_monotone: bool = True
    enforce_concavity: bool = True
    seed: int = 2026


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

def set_chinese_matplotlib_style() -> None:
    candidate_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    selected = None
    for p in candidate_paths:
        if os.path.exists(p):
            selected = p
            break
    if selected:
        fm.fontManager.addfont(selected)
        prop = fm.FontProperties(fname=selected)
        font_name = prop.get_name()
        plt.rcParams["font.family"] = font_name
        plt.rcParams["font.sans-serif"] = [font_name]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["grid.alpha"] = 0.18
    plt.rcParams["grid.linewidth"] = 0.6


def safe_float(x: object, default: float = np.nan) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def clip01(a: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=float), 0.0, 1.0)


def clean_filename(name: str) -> str:
    return re.sub(r"[\\/:*?\"<>|\s]+", "_", str(name)).strip("_")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> Tuple[Path, Path]:

    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    svg = output_dir / f"{stem}.svg"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg


def weighted_mean(values: Iterable[float], weights: Optional[Iterable[float]] = None) -> float:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    if weights is None:
        return float(np.mean(arr))
    w = np.asarray(list(weights), dtype=float)
    mask = np.isfinite(arr) & np.isfinite(w) & (w >= 0)
    if not np.any(mask):
        return float(np.mean(arr))
    return float(np.average(arr[mask], weights=w[mask]))


# -----------------------------------------------------------------------------
# Data loading and probability construction
# -----------------------------------------------------------------------------

def load_probability_data(input_path: Path) -> pd.DataFrame:
    df = pd.read_excel(input_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"输入数据缺少必要列: {missing}")

    keep_cols = [c for c in REQUIRED_COLUMNS + OPTIONAL_COLUMNS if c in df.columns]
    df = df[keep_cols].copy()

    numeric_cols = [
        "cluster", "current_week", "target_week", "event", "candidate_week",
        "年龄", "身高", "体重", "孕妇BMI", "怀孕次数", "生产次数",
        "raw_prob", "success_prob", "recommended_week", "recommended_prob", "is_recommended"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["raw_prob"] = df["raw_prob"].fillna(0).clip(lower=0)
    df["success_prob"] = df["success_prob"].fillna(0).clip(lower=0, upper=1)
    df["cluster"] = df["cluster"].fillna(-1).astype(int)
    if "event" not in df.columns:
        df["event"] = np.nan
    if "target_week" not in df.columns:
        df["target_week"] = np.nan
    if "recommended_week" not in df.columns:
        df["recommended_week"] = np.nan

    df = df.dropna(subset=["孕妇代码", "current_week", "candidate_week"]).copy()
    df = df.sort_values(["孕妇代码", "candidate_week"]).reset_index(drop=True)

    # Observed event label used only for evaluation, not for recommendation.
    df["observed_success"] = np.where(
        (df["event"] == 1) & df["target_week"].notna(),
        (df["candidate_week"] >= df["target_week"]).astype(float),
        np.nan,
    )
    return df


def construct_base_success_probability(g: pd.DataFrame, mode: str) -> np.ndarray:
    """
    Construct candidate-week success probability for one pregnant woman.

    mode:
      - cdf_from_raw: normalize raw_prob within subject and take cumulative sum;
      - cdf_from_success: normalize success_prob within subject and take cumulative sum;
      - direct_success: use success_prob as the success probability score;
      - direct_raw: use raw_prob clipped to [0, 1] as the success probability score.
    """
    if mode == "cdf_from_raw":
        mass = np.asarray(g["raw_prob"].fillna(0).clip(lower=0), dtype=float)
        s = float(np.sum(mass))
        if s <= 1e-12:
            return clip01(g["success_prob"].fillna(0).to_numpy(float))
        return clip01(np.cumsum(mass) / s)

    if mode == "cdf_from_success":
        mass = np.asarray(g["success_prob"].fillna(0).clip(lower=0), dtype=float)
        s = float(np.sum(mass))
        if s <= 1e-12:
            return clip01(g["raw_prob"].fillna(0).to_numpy(float))
        return clip01(np.cumsum(mass) / s)

    if mode == "direct_success":
        return clip01(g["success_prob"].fillna(0).to_numpy(float))

    if mode == "direct_raw":
        return clip01(g["raw_prob"].fillna(0).to_numpy(float))

    raise ValueError(f"未知 probability_mode: {mode}")


def isotonic_monotone_projection(weeks: np.ndarray, p: np.ndarray) -> np.ndarray:
    weeks = np.asarray(weeks, dtype=float)
    p = clip01(p)
    if len(p) <= 1:
        return p
    if IsotonicRegression is None:
        return np.maximum.accumulate(p)
    try:
        # The x values can be repeated in rare cases; aggregate by sorting is enough here.
        ir = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip")
        fitted = ir.fit_transform(weeks, p)
        return clip01(fitted)
    except Exception:
        return clip01(np.maximum.accumulate(p))


def concave_non_decreasing_projection(weeks: np.ndarray, p: np.ndarray) -> np.ndarray:

    weeks = np.asarray(weeks, dtype=float)
    p = clip01(p)
    if len(p) <= 2:
        return p
    dt = np.diff(weeks)
    dt = np.where(dt <= 0, 1e-6, dt)
    slopes = np.diff(p) / dt
    slopes = np.clip(slopes, 0.0, None)
    if IsotonicRegression is None:

        slopes_proj = np.sort(slopes)[::-1]
    else:
        try:
            ir = IsotonicRegression(increasing=False, y_min=0.0, out_of_bounds="clip")
            slopes_proj = ir.fit_transform(np.arange(len(slopes)), slopes, sample_weight=dt)
            slopes_proj = np.clip(slopes_proj, 0.0, None)
        except Exception:
            slopes_proj = np.sort(slopes)[::-1]
    reconstructed = p[0] + np.r_[0.0, np.cumsum(slopes_proj * dt)]
    if reconstructed[-1] > 1.0 + 1e-9:
        denom = reconstructed[-1] - reconstructed[0]
        if denom > 1e-12:
            reconstructed = reconstructed[0] + (reconstructed - reconstructed[0]) * ((1.0 - reconstructed[0]) / denom)
    reconstructed = np.maximum.accumulate(clip01(reconstructed))
    return reconstructed


def probability_preprocess_for_all(df: pd.DataFrame, cfg: RCTSConfig) -> pd.DataFrame:
    frames = []
    for pid, g in df.groupby("孕妇代码", sort=False):
        g = g.sort_values("candidate_week").copy()
        weeks = g["candidate_week"].to_numpy(float)
        base = construct_base_success_probability(g, cfg.probability_mode)
        mono = isotonic_monotone_projection(weeks, base) if cfg.enforce_monotone else base
        struct = concave_non_decreasing_projection(weeks, mono) if cfg.enforce_concavity else mono
        g["decision_prob_base"] = clip01(base)
        g["decision_prob_mono"] = clip01(mono)
        g["decision_prob_struct"] = clip01(struct)
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    return out


# -----------------------------------------------------------------------------
# Calibration/uncertainty radius
# -----------------------------------------------------------------------------

def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = clip01(p_pred)
    mask = np.isfinite(y) & np.isfinite(p)
    y = y[mask]
    p = p[mask]
    if len(y) == 0:
        return np.nan
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.digitize(p, bins, right=True) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        if not np.any(m):
            continue
        ece += float(np.mean(m)) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


def estimate_error_radius(df: pd.DataFrame, cfg: RCTSConfig) -> pd.DataFrame:

    out = df.copy()
    eval_df = out[(out["event"] == 1) & out["observed_success"].notna()].copy()
    if len(eval_df) == 0:
        global_ece = 0.03
        cluster_ece = {cl: global_ece for cl in out["cluster"].unique()}
        week_ece = {}
    else:
        global_ece = expected_calibration_error(eval_df["observed_success"], eval_df["decision_prob_struct"])
        if not np.isfinite(global_ece):
            global_ece = 0.03
        cluster_ece = {}
        for cl, gg in eval_df.groupby("cluster"):
            val = expected_calibration_error(gg["observed_success"], gg["decision_prob_struct"])
            cluster_ece[int(cl)] = float(val if np.isfinite(val) else global_ece)
        # Candidate-week local ECE by clinically interpretable week bins.
        bins = [0, 13, 14, 15, 16, 18, 20, 22, 24, 26, 30, 99]
        eval_df["week_bin"] = pd.cut(eval_df["candidate_week"], bins=bins, include_lowest=True)
        week_ece = {}
        for wb, gg in eval_df.groupby("week_bin", observed=False):
            if len(gg) < 8:
                continue
            val = expected_calibration_error(gg["observed_success"], gg["decision_prob_struct"])
            week_ece[str(wb)] = float(val if np.isfinite(val) else global_ece)
        out["week_bin"] = pd.cut(out["candidate_week"], bins=bins, include_lowest=True).astype(str)

    if "week_bin" not in out.columns:
        out["week_bin"] = "global"

    def eps_row(row: pd.Series) -> float:
        cl = int(row.get("cluster", -1))
        e_cl = cluster_ece.get(cl, global_ece)
        e_w = week_ece.get(str(row.get("week_bin", "")), global_ece)
        raw_eps = cfg.epsilon_scale * (0.50 * global_ece + 0.30 * e_cl + 0.20 * e_w)
        return float(np.clip(raw_eps, 0.0, cfg.max_epsilon))

    out["epsilon_radius"] = out.apply(eps_row, axis=1)
    out["decision_prob_lower"] = clip01(out["decision_prob_struct"].to_numpy(float) - out["epsilon_radius"].to_numpy(float))
    out.attrs["global_ece"] = global_ece
    return out


# -----------------------------------------------------------------------------
# Recommendation strategies
# -----------------------------------------------------------------------------

def pick_candidate_at_or_after(g: pd.DataFrame, target_week: float) -> Tuple[float, int]:
    weeks = g["candidate_week"].to_numpy(float)
    idxs = np.where(weeks >= target_week - 1e-9)[0]
    if len(idxs) == 0:
        idx = len(weeks) - 1
    else:
        idx = int(idxs[0])
    return float(weeks[idx]), idx


def nearest_candidate_index(g: pd.DataFrame, week: float) -> int:
    weeks = g["candidate_week"].to_numpy(float)
    if not np.isfinite(week):
        return int(np.argmin(weeks))
    return int(np.argmin(np.abs(weeks - week)))


def rcts_cutoff_index(weeks: np.ndarray, p_lower: np.ndarray, lambda_value: float) -> Tuple[int, np.ndarray]:
    weeks = np.asarray(weeks, dtype=float)
    p_lower = clip01(p_lower)
    if len(weeks) <= 1:
        return 0, np.array([])
    dt = np.diff(weeks)
    dt = np.where(dt <= 0, 1e-6, dt)
    d = np.diff(p_lower) - lambda_value * dt
    idx = len(weeks) - 1
    for k, val in enumerate(d):
        if val <= 0:
            idx = k
            break
    return int(idx), d


def utility_exhaustive_index(weeks: np.ndarray, p_lower: np.ndarray, current_week: float, lambda_value: float) -> int:
    weeks = np.asarray(weeks, dtype=float)
    p_lower = clip01(p_lower)
    utility = p_lower - lambda_value * np.maximum(0.0, weeks - current_week)
    # earliest optimizer is used to preserve the clinical preference for timely sampling.
    best_value = np.nanmax(utility)
    best_idxs = np.where(np.isclose(utility, best_value, atol=1e-10))[0]
    return int(best_idxs[0])


def recommend_for_one_subject(g: pd.DataFrame, cfg: RCTSConfig, variant: str = "full") -> Dict[str, object]:
    """Generate one recommendation for a subject under a named strategy/variant."""
    g = g.sort_values("candidate_week").copy()
    weeks = g["candidate_week"].to_numpy(float)
    current = float(g["current_week"].iloc[0])
    cluster = int(g["cluster"].iloc[0])

    if variant == "full":
        p = g["decision_prob_lower"].to_numpy(float)
        idx, d = rcts_cutoff_index(weeks, p, cfg.lambda_value)
        strategy = "RCTS"
    elif variant == "no_robust":
        p = g["decision_prob_struct"].to_numpy(float)
        idx, d = rcts_cutoff_index(weeks, p, cfg.lambda_value)
        strategy = "RCTS-无鲁棒项"
    elif variant == "utility_enum":
        p = g["decision_prob_lower"].to_numpy(float)
        idx = utility_exhaustive_index(weeks, p, current, cfg.lambda_value)
        d = np.diff(p) - cfg.lambda_value * np.diff(weeks) if len(weeks) > 1 else np.array([])
        strategy = "效用穷举"
    elif variant == "no_structure":
        p = g["decision_prob_base"].to_numpy(float)
        idx, d = rcts_cutoff_index(weeks, p, cfg.lambda_value)
        strategy = "去除单调凹投影"
    elif variant == "direct_success":
        # This is an ablation: use the direct success_prob column, then monotone/concave and robust penalty.
        base = clip01(g["success_prob"].to_numpy(float))
        mono = isotonic_monotone_projection(weeks, base)
        struct = concave_non_decreasing_projection(weeks, mono)
        p = clip01(struct - g["epsilon_radius"].to_numpy(float))
        idx, d = rcts_cutoff_index(weeks, p, cfg.lambda_value)
        strategy = "不用累计分布转换"
    elif variant == "max_prob":
        p = g["decision_prob_struct"].to_numpy(float)
        idxs = np.where(np.isclose(p, np.nanmax(p), atol=1e-12))[0]
        idx = int(idxs[0])
        d = np.array([])
        strategy = "最大概率"
    elif variant == "threshold":
        p = g["decision_prob_struct"].to_numpy(float)
        idxs = np.where(p >= cfg.threshold_value)[0]
        idx = int(idxs[0]) if len(idxs) else len(weeks) - 1
        d = np.array([])
        strategy = f"阈值{int(cfg.threshold_value * 100)}%"
    elif variant == "fixed14":
        p = g["decision_prob_struct"].to_numpy(float)
        week, idx = pick_candidate_at_or_after(g, max(current, 14.0))
        d = np.array([])
        strategy = "固定14周"
    elif variant == "fixed16":
        p = g["decision_prob_struct"].to_numpy(float)
        week, idx = pick_candidate_at_or_after(g, max(current, 16.0))
        d = np.array([])
        strategy = "固定16周"
    elif variant == "original":
        p = g["decision_prob_struct"].to_numpy(float)
        original_week = safe_float(g["recommended_week"].dropna().iloc[0] if g["recommended_week"].notna().any() else np.nan)
        idx = nearest_candidate_index(g, original_week)
        d = np.array([])
        strategy = "原推荐"
    else:
        raise ValueError(f"Unknown strategy/variant: {variant}")

    rec_week = float(weeks[idx])
    rec_prob_struct = float(g["decision_prob_struct"].iloc[idx])
    rec_prob_lower = float(g["decision_prob_lower"].iloc[idx]) if "decision_prob_lower" in g else rec_prob_struct
    rec_prob_used = float(p[idx]) if len(p) > idx else rec_prob_struct
    wait = max(0.0, rec_week - current)
    # For fair strategy comparison, all strategies are evaluated under the same
    # robust conservative probability curve, even if they used a different rule
    # to select the candidate week.
    utility = rec_prob_lower - cfg.lambda_value * wait

    event = safe_float(g["event"].iloc[0], np.nan)
    target_week = safe_float(g["target_week"].iloc[0], np.nan)
    observed_success = np.nan
    if np.isfinite(event) and int(event) == 1 and np.isfinite(target_week):
        observed_success = float(rec_week >= target_week - 1e-9)

    return {
        "孕妇代码": g["孕妇代码"].iloc[0],
        "cluster": cluster,
        "策略": strategy,
        "推荐孕周": rec_week,
        "当前孕周": current,
        "等待周数": wait,
        "预测成功概率": rec_prob_struct,
        "保守成功概率": rec_prob_lower,
        "策略使用概率": rec_prob_used,
        "预测失败风险": 1.0 - rec_prob_lower,
        "效用值": utility,
        "event": event,
        "target_week": target_week,
        "观测成功": observed_success,
        "cutoff_index": idx,
        "边际净收益序列": ";".join([f"{x:.6f}" for x in d]) if len(d) else "",
    }


def generate_recommendations(df: pd.DataFrame, cfg: RCTSConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    variants = ["full", "no_robust", "utility_enum", "original", "threshold", "fixed14", "fixed16", "max_prob"]
    rows = []
    diag_frames = []
    for pid, g in df.groupby("孕妇代码", sort=False):
        g = g.sort_values("candidate_week").copy()
        weeks = g["candidate_week"].to_numpy(float)
        p_lower = g["decision_prob_lower"].to_numpy(float)
        idx_rcts, d = rcts_cutoff_index(weeks, p_lower, cfg.lambda_value)
        g["rcts_marginal_net_benefit"] = np.r_[d, np.nan] if len(d) else np.nan
        g["rcts_is_recommended"] = 0
        g.iloc[idx_rcts, g.columns.get_loc("rcts_is_recommended")] = 1
        diag_frames.append(g)
        for v in variants:
            rows.append(recommend_for_one_subject(g, cfg, variant=v))
    rec_df = pd.DataFrame(rows)
    diag_df = pd.concat(diag_frames, ignore_index=True)
    rec_df["策略"] = pd.Categorical(rec_df["策略"], categories=STRATEGY_ORDER, ordered=True)
    return rec_df, diag_df


# -----------------------------------------------------------------------------
# Tables and metrics
# -----------------------------------------------------------------------------

def strategy_summary_table(rec_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, g in rec_df.groupby("策略", observed=False):
        if len(g) == 0:
            continue
        event_g = g[g["观测成功"].notna()]
        clusters = sorted(g["cluster"].dropna().unique())
        cluster_success = {}
        cluster_wait = {}
        for cl in clusters:
            gg = g[g["cluster"] == cl]
            e_gg = gg[gg["观测成功"].notna()]
            cluster_success[cl] = float(e_gg["观测成功"].mean()) if len(e_gg) else np.nan
            cluster_wait[cl] = float(gg["等待周数"].mean()) if len(gg) else np.nan
        if len(clusters) >= 2:
            cl0, cl1 = clusters[0], clusters[1]
            success_diff = cluster_success.get(cl0, np.nan) - cluster_success.get(cl1, np.nan)
            wait_diff = cluster_wait.get(cl0, np.nan) - cluster_wait.get(cl1, np.nan)
        else:
            success_diff = np.nan
            wait_diff = np.nan

        mean_wait = float(g["等待周数"].mean())
        cv_wait = float(g["等待周数"].std(ddof=0) / mean_wait) if mean_wait > 1e-9 else np.nan
        rows.append({
            "策略": str(strategy),
            "样本数": int(g["孕妇代码"].nunique()),
            "平均推荐孕周": float(g["推荐孕周"].mean()),
            "平均等待周数": mean_wait,
            "预测成功概率": float(g["保守成功概率"].mean()),
            "预测失败风险": float(g["预测失败风险"].mean()),
            "观测成功率": float(event_g["观测成功"].mean()) if len(event_g) else np.nan,
            "可评价样本数": int(len(event_g)),
            "平均效用值": float(g["效用值"].mean()),
            "等待时间CV": cv_wait,
            "C0-C1成功率差异": success_diff,
            "C0-C1等待差异": wait_diff,
        })
    out = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(STRATEGY_ORDER)}
    out["_order"] = out["策略"].map(order).fillna(999)
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def make_module_update_table() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "模块": "异质性识别",
            "输入": "母体基础特征、孕产史、IVF状态",
            "方法": "密度峰值聚类（DPC）",
            "输出": "亚组标签与可部署归组器",
            "决策作用": "为后续概率建模提供同质化结构单元",
            "修改状态": "保留并作为RCTS的分层输入",
        },
        {
            "模块": "亚组感知概率学习",
            "输入": "个体特征、当前孕周、候选孕周、亚组标签",
            "方法": "Cluster-aware XGBoost",
            "输出": "候选孕周预测分布或概率得分",
            "决策作用": "形成个体化候选孕周概率曲线",
            "修改状态": "保留",
        },
        {
            "模块": "概率曲线结构化处理",
            "输入": "XGBoost输出的候选周概率得分",
            "方法": "归一化累计、单调投影、离散凹投影",
            "输出": "单调非减且边际收益递减的成功概率曲线",
            "决策作用": "保证RCTS所需的有序时机结构",
            "修改状态": "新增",
        },
        {
            "模块": "鲁棒校准修正",
            "输入": "结构化成功概率曲线、验证/事件残差信息",
            "方法": "局部误差半径与保守概率构造",
            "输出": "保守成功概率下界",
            "决策作用": "降低概率失准导致的过度乐观推荐",
            "修改状态": "新增",
        },
        {
            "模块": "处方优化决策",
            "输入": "保守概率曲线、当前孕周、等待成本权重",
            "方法": "RCTS cutoff搜索",
            "输出": "个体化推荐采样孕周",
            "决策作用": "在成功率提升与等待成本之间选择最早最优点",
            "修改状态": "替代MOPSO/NSGA类黑箱搜索",
        },
    ])


def make_metric_update_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"层级": "概率模型", "指标": "AUC/Brier/ECE", "含义": "区分能力、概率误差和校准可靠性", "用途": "验证XGBoost概率层是否可进入决策"},
        {"层级": "概率结构", "指标": "单调违反率", "含义": "候选孕周概率曲线中下降片段占比", "用途": "评估是否符合临床先验"},
        {"层级": "概率结构", "指标": "边际收益递减违反率", "含义": "相邻成功概率增量不满足递减的比例", "用途": "支撑cutoff结构"},
        {"层级": "推荐效果", "指标": "平均推荐孕周", "含义": "推荐采样时点的群体均值", "用途": "展示检测时间结果"},
        {"层级": "推荐效果", "指标": "平均等待周数", "含义": "推荐孕周与当前孕周之差", "用途": "衡量及时性"},
        {"层级": "推荐效果", "指标": "预测成功概率/失败风险", "含义": "推荐时点的模型概率收益", "用途": "衡量推荐充分性"},
        {"层级": "推荐效果", "指标": "观测成功率", "含义": "事件样本中推荐孕周不早于目标孕周的比例", "用途": "验证推荐有效性"},
        {"层级": "推荐效果", "指标": "平均效用值", "含义": "保守成功概率减去等待成本", "用途": "比较RCTS与基线策略的处方价值"},
        {"层级": "稳定性/公平性", "指标": "等待时间CV、亚组差异", "含义": "推荐波动和C0/C1差异", "用途": "评价稳定性与跨亚组一致性"},
        {"层级": "计算效率", "指标": "单个体平均运行时间", "含义": "每名孕妇求解推荐的平均耗时", "用途": "证明RCTS相对通用进化算法更轻量"},
    ])


def ablation_experiments(df: pd.DataFrame, cfg: RCTSConfig) -> pd.DataFrame:
    rows = []
    variant_map = {
        "完整RCTS": "full",
        "去除鲁棒校正": "no_robust",
        "去除cutoff结构": "utility_enum",
        "去除单调凹投影": "no_structure",
        "不用累计分布转换": "direct_success",
        "最大概率规则": "max_prob",
        "固定14周": "fixed14",
    }
    for label, variant in variant_map.items():
        start = time.perf_counter()
        recs = []
        for _, g in df.groupby("孕妇代码", sort=False):
            recs.append(recommend_for_one_subject(g, cfg, variant=variant))
        elapsed = time.perf_counter() - start
        rec_df = pd.DataFrame(recs)
        event_g = rec_df[rec_df["观测成功"].notna()]
        rows.append({
            "模型/策略": label,
            "平均推荐孕周": rec_df["推荐孕周"].mean(),
            "平均等待周数": rec_df["等待周数"].mean(),
            "预测成功概率": rec_df["保守成功概率"].mean(),
            "预测失败风险": rec_df["预测失败风险"].mean(),
            "观测成功率": event_g["观测成功"].mean() if len(event_g) else np.nan,
            "平均效用值": rec_df["效用值"].mean(),
            "单个体耗时ms": elapsed / max(1, rec_df["孕妇代码"].nunique()) * 1000.0,
        })
    out = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(ABLATION_ORDER)}
    out["_order"] = out["模型/策略"].map(order).fillna(999)
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def sensitivity_analysis(original_df: pd.DataFrame, cfg: RCTSConfig) -> pd.DataFrame:
    rows = []
    lambda_grid = [0.01, 0.02, 0.03, 0.04, 0.05, 0.08]
    eps_grid = [0.00, 0.10, 0.25, 0.50, 0.75]
    # Lambda sensitivity at baseline epsilon scale.
    for lam in lambda_grid:
        cfg2 = RCTSConfig(**{**cfg.__dict__, "lambda_value": lam})
        df2 = estimate_error_radius(probability_preprocess_for_all(original_df, cfg2), cfg2)
        recs = [recommend_for_one_subject(g, cfg2, "full") for _, g in df2.groupby("孕妇代码", sort=False)]
        rec_df = pd.DataFrame(recs)
        event_g = rec_df[rec_df["观测成功"].notna()]
        rows.append({
            "敏感性类型": "lambda",
            "参数值": lam,
            "平均推荐孕周": rec_df["推荐孕周"].mean(),
            "平均等待周数": rec_df["等待周数"].mean(),
            "预测成功概率": rec_df["保守成功概率"].mean(),
            "观测成功率": event_g["观测成功"].mean() if len(event_g) else np.nan,
            "平均效用值": rec_df["效用值"].mean(),
        })
    # Epsilon sensitivity at baseline lambda.
    for eps in eps_grid:
        cfg2 = RCTSConfig(**{**cfg.__dict__, "epsilon_scale": eps})
        df2 = estimate_error_radius(probability_preprocess_for_all(original_df, cfg2), cfg2)
        recs = [recommend_for_one_subject(g, cfg2, "full") for _, g in df2.groupby("孕妇代码", sort=False)]
        rec_df = pd.DataFrame(recs)
        event_g = rec_df[rec_df["观测成功"].notna()]
        rows.append({
            "敏感性类型": "epsilon_scale",
            "参数值": eps,
            "平均推荐孕周": rec_df["推荐孕周"].mean(),
            "平均等待周数": rec_df["等待周数"].mean(),
            "预测成功概率": rec_df["保守成功概率"].mean(),
            "观测成功率": event_g["观测成功"].mean() if len(event_g) else np.nan,
            "平均效用值": rec_df["效用值"].mean(),
        })
    return pd.DataFrame(rows)


def structural_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, g in df.groupby("孕妇代码", sort=False):
        weeks = g["candidate_week"].to_numpy(float)
        base = g["decision_prob_base"].to_numpy(float)
        struct = g["decision_prob_struct"].to_numpy(float)
        for name, p in [("原始决策概率", base), ("结构化概率", struct)]:
            if len(p) <= 2:
                mono_violation = 0.0
                concave_violation = 0.0
            else:
                dp = np.diff(p)
                mono_violation = float(np.mean(dp < -1e-8))
                dt = np.diff(weeks)
                slopes = dp / np.where(dt <= 0, 1e-6, dt)
                concave_violation = float(np.mean(np.diff(slopes) > 1e-8)) if len(slopes) > 1 else 0.0
            rows.append({
                "孕妇代码": pid,
                "cluster": int(g["cluster"].iloc[0]),
                "曲线类型": name,
                "单调违反率": mono_violation,
                "边际递减违反率": concave_violation,
            })
    return pd.DataFrame(rows)


def representative_cases_table(rec_df: pd.DataFrame, df_diag: pd.DataFrame, n_cases: int = 4) -> pd.DataFrame:
    rcts = rec_df[rec_df["策略"] == "RCTS"].copy()
    # Choose diverse cases by wait quantiles and clusters.
    rcts = rcts.sort_values("等待周数")
    selected = []
    if len(rcts) == 0:
        return pd.DataFrame()
    quantiles = [0.15, 0.40, 0.65, 0.90]
    for q in quantiles:
        idx = int(np.clip(round(q * (len(rcts) - 1)), 0, len(rcts) - 1))
        pid = rcts.iloc[idx]["孕妇代码"]
        if pid not in selected:
            selected.append(pid)
    # ensure both clusters if possible
    for cl in sorted(rcts["cluster"].unique()):
        pids = rcts[rcts["cluster"] == cl]["孕妇代码"].tolist()
        if pids and all(rcts[rcts["孕妇代码"] == p]["cluster"].iloc[0] != cl for p in selected):
            selected.append(pids[len(pids)//2])
    selected = selected[:n_cases]

    rows = []
    for pid in selected:
        r = rcts[rcts["孕妇代码"] == pid].iloc[0]
        g = df_diag[df_diag["孕妇代码"] == pid]
        # Baseline recommendations for the same patient
        strategy_rec = rec_df[rec_df["孕妇代码"] == pid].set_index("策略")
        fixed14 = strategy_rec.loc["固定14周", "推荐孕周"] if "固定14周" in strategy_rec.index else np.nan
        thresh = strategy_rec.loc[f"阈值80%", "推荐孕周"] if f"阈值80%" in strategy_rec.index else np.nan
        maxp = strategy_rec.loc["最大概率", "推荐孕周"] if "最大概率" in strategy_rec.index else np.nan
        explanation = ""
        if r["等待周数"] <= 1.5:
            explanation = "当前或近期待检收益已进入低边际区，RCTS倾向及时采样。"
        elif r["等待周数"] <= 5:
            explanation = "继续等待仍有正收益，但较早出现cutoff，推荐中短期采样。"
        else:
            explanation = "早期成功概率不足，等待带来的保守收益可覆盖时间成本。"
        rows.append({
            "病例": pid,
            "亚组": f"C{int(r['cluster'])}",
            "当前孕周": r["当前孕周"],
            "RCTS推荐孕周": r["推荐孕周"],
            "等待周数": r["等待周数"],
            "保守成功概率": r["保守成功概率"],
            "预测失败风险": r["预测失败风险"],
            "固定14周": fixed14,
            "阈值80%": thresh,
            "最大概率": maxp,
            "target_week": r["target_week"],
            "观测成功": r["观测成功"],
            "临床解释": explanation,
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def strategy_color_map() -> Dict[str, str]:
    return {
        "RCTS": PALETTE["red"],
        "RCTS-无鲁棒项": PALETTE["orange"],
        "效用穷举": PALETTE["green"],
        "原推荐": PALETTE["gray"],
        "阈值80%": PALETTE["blue"],
        "固定14周": PALETTE["purple"],
        "固定16周": PALETTE["gold"],
        "最大概率": PALETTE["dark"],
    }


def select_representative_pid(rec_df: pd.DataFrame) -> str:
    rcts = rec_df[(rec_df["策略"] == "RCTS")].copy()
    if len(rcts) == 0:
        return str(rec_df["孕妇代码"].iloc[0])
    # Prefer non-trivial waiting and evaluable success.
    cand = rcts[(rcts["等待周数"] >= 2) & (rcts["等待周数"] <= 8) & (rcts["观测成功"].notna())]
    if len(cand) == 0:
        cand = rcts[(rcts["等待周数"] >= 1) & (rcts["等待周数"] <= 10)]
    if len(cand) == 0:
        idx = int(np.argsort(np.abs(rcts["等待周数"] - rcts["等待周数"].median())).iloc[0]) if hasattr(np.argsort(np.abs(rcts["等待周数"] - rcts["等待周数"].median())), 'iloc') else 0
        return str(rcts.iloc[idx]["孕妇代码"])
    # pick closest to median wait for stable representation
    med = cand["等待周数"].median()
    idx = (cand["等待周数"] - med).abs().sort_values().index[0]
    return str(cand.loc[idx, "孕妇代码"])


def draw_vertical(ax, x: float, label: str, color: str, y: float = 0.98, linestyle: str = "--") -> None:
    ax.axvline(x, color=color, linestyle=linestyle, linewidth=1.2, alpha=0.9)
    ax.text(x, y, label, color=color, fontsize=8, rotation=90, va="top", ha="right", transform=ax.get_xaxis_transform())


def fig_individual_mechanism(df_diag: pd.DataFrame, rec_df: pd.DataFrame, output_dir: Path) -> None:
    colors = strategy_color_map()
    pid = select_representative_pid(rec_df)
    g = df_diag[df_diag["孕妇代码"] == pid].sort_values("candidate_week")
    sg = rec_df[rec_df["孕妇代码"] == pid].copy()
    weeks = g["candidate_week"].to_numpy(float)
    current = float(g["current_week"].iloc[0])
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.26)

    # (a) probability curves
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(weeks, g["decision_prob_base"], color=PALETTE["light_blue"], linewidth=1.8, linestyle="--", label="累计成功概率（原始）")
    ax.plot(weeks, g["decision_prob_struct"], color=PALETTE["blue"], linewidth=2.2, label="结构化成功概率")
    ax.plot(weeks, g["decision_prob_lower"], color=PALETTE["red"], linewidth=2.2, label="保守成功概率")
    ax.fill_between(weeks, g["decision_prob_lower"], g["decision_prob_struct"], color=PALETTE["red"], alpha=0.12, label="鲁棒修正区间")
    draw_vertical(ax, current, "当前", PALETTE["gray"], y=0.95)
    for strategy in ["RCTS", "固定14周", "阈值80%", "最大概率"]:
        if strategy in sg["策略"].astype(str).values:
            rec_week = float(sg[sg["策略"].astype(str) == strategy]["推荐孕周"].iloc[0])
            draw_vertical(ax, rec_week, strategy, colors.get(strategy, PALETTE["dark"]), y=0.90, linestyle=":" if strategy != "RCTS" else "--")
    ax.set_title("(a) 候选孕周成功概率曲线", loc="left", fontweight="bold")
    ax.set_xlabel("候选孕周")
    ax.set_ylabel("成功概率")
    ax.set_ylim(-0.02, 1.03)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8, ncol=1)

    # (b) marginal net benefit
    ax = fig.add_subplot(gs[0, 1])
    d = g["rcts_marginal_net_benefit"].to_numpy(float)[:-1]
    x_d = weeks[:-1]
    ax.plot(x_d, d, marker="o", color=PALETTE["green"], linewidth=2.0, markersize=4)
    ax.axhline(0, color=PALETTE["dark"], linewidth=1.0)
    rcts_week = float(sg[sg["策略"].astype(str) == "RCTS"]["推荐孕周"].iloc[0])
    ax.axvline(rcts_week, color=PALETTE["red"], linestyle="--", linewidth=1.4)
    ax.text(rcts_week, 0.98, "cutoff", color=PALETTE["red"], fontsize=9, rotation=90,
            va="top", ha="right", transform=ax.get_xaxis_transform())
    ax.fill_between(x_d, d, 0, where=d > 0, color=PALETTE["green"], alpha=0.12, label="继续等待有正净收益")
    ax.fill_between(x_d, d, 0, where=d <= 0, color=PALETTE["red"], alpha=0.10, label="等待收益不足")
    ax.set_title("(b) 边际净收益与cutoff", loc="left", fontweight="bold")
    ax.set_xlabel("候选孕周")
    ax.set_ylabel("边际净收益")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)

    # (c) delay-risk tradeoff
    ax = fig.add_subplot(gs[1, 0])
    delay = np.maximum(0, weeks - current)
    risk = 1.0 - g["decision_prob_lower"].to_numpy(float)
    ax.plot(delay, risk, color=PALETTE["blue"], linewidth=1.4, alpha=0.8)
    ax.scatter(delay, risk, s=28, color=PALETTE["blue"], alpha=0.75, label="候选孕周")
    for strategy in ["RCTS", "原推荐", "固定14周", "阈值80%", "最大概率"]:
        if strategy in sg["策略"].astype(str).values:
            row = sg[sg["策略"].astype(str) == strategy].iloc[0]
            ax.scatter(row["等待周数"], row["预测失败风险"], s=85 if strategy == "RCTS" else 55,
                       marker="*" if strategy == "RCTS" else "o",
                       color=colors.get(strategy, PALETTE["dark"]), edgecolor="white", linewidth=0.6,
                       label=strategy, zorder=4)
    ax.set_title("(c) 等待时间—失败风险权衡", loc="left", fontweight="bold")
    ax.set_xlabel("相对当前孕周的等待时间")
    ax.set_ylabel("预测失败风险")
    ax.set_ylim(-0.02, 1.03)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    # (d) clinical timeline
    ax = fig.add_subplot(gs[1, 1])
    xmin, xmax = min(weeks.min(), current) - 0.5, weeks.max() + 0.5
    ax.hlines(0, xmin, xmax, color=PALETTE["light_gray"], linewidth=6)
    ax.scatter(current, 0, s=120, color=PALETTE["gray"], zorder=3)
    ax.text(current, 0.16, f"当前\n{current:.1f}周", ha="center", fontsize=9, color=PALETTE["gray"])
    ypos = [0.55, 0.32, 0.08, -0.16, -0.40]
    for y, strategy in zip(ypos, ["RCTS", "原推荐", "固定14周", "阈值80%", "最大概率"]):
        if strategy not in sg["策略"].astype(str).values:
            continue
        row = sg[sg["策略"].astype(str) == strategy].iloc[0]
        color = colors.get(strategy, PALETTE["dark"])
        ax.scatter(row["推荐孕周"], 0, s=130 if strategy == "RCTS" else 80,
                   color=color, marker="*" if strategy == "RCTS" else "o", zorder=5,
                   edgecolor="white", linewidth=0.7)
        ax.annotate(f"{strategy}: {row['推荐孕周']:.1f}周\n成功率{row['保守成功概率']:.2f}",
                    xy=(row["推荐孕周"], 0), xytext=(row["推荐孕周"], y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
                    ha="center", va="center", fontsize=8, color=color)
    target = safe_float(g["target_week"].iloc[0], np.nan)
    if np.isfinite(target):
        ax.axvline(target, color=PALETTE["green"], linestyle="--", linewidth=1.0)
        ax.text(target, -0.62, f"观测目标孕周\n{target:.1f}", color=PALETTE["green"], ha="center", fontsize=8)
    ax.set_title("(d) 推荐策略映射到临床时间轴", loc="left", fontweight="bold")
    ax.set_xlabel("孕周")
    ax.set_yticks([])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.75, 0.75)
    ax.grid(axis="x")

    fig.suptitle(f"图5  RCTS个体化推荐机制示例（病例 {pid}）", fontsize=15, fontweight="bold", y=0.99)
    save_figure(fig, output_dir, "图5_RCTS个体化推荐机制四联图")


def fig_representative_patterns(df_diag: pd.DataFrame, rec_df: pd.DataFrame, cases_df: pd.DataFrame, output_dir: Path) -> None:
    colors = strategy_color_map()
    if cases_df.empty:
        return
    pids = cases_df["病例"].tolist()[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharey=True)
    axes = axes.flatten()
    for ax, pid in zip(axes, pids):
        g = df_diag[df_diag["孕妇代码"] == pid].sort_values("candidate_week")
        sg = rec_df[rec_df["孕妇代码"] == pid]
        weeks = g["candidate_week"].to_numpy(float)
        ax.plot(weeks, g["decision_prob_struct"], color=PALETTE["blue"], linewidth=2.0, label="结构化成功概率")
        ax.plot(weeks, g["decision_prob_lower"], color=PALETTE["red"], linewidth=2.0, linestyle="--", label="保守成功概率")
        ax.fill_between(weeks, g["decision_prob_lower"], g["decision_prob_struct"], color=PALETTE["red"], alpha=0.10)
        current = float(g["current_week"].iloc[0])
        ax.axvline(current, color=PALETTE["gray"], linestyle=":", linewidth=1.0)
        for strategy in ["RCTS", "固定14周", "阈值80%"]:
            if strategy in sg["策略"].astype(str).values:
                row = sg[sg["策略"].astype(str) == strategy].iloc[0]
                ax.axvline(row["推荐孕周"], color=colors.get(strategy, PALETTE["dark"]),
                           linestyle="--" if strategy == "RCTS" else ":", linewidth=1.0)
        rcts = sg[sg["策略"].astype(str) == "RCTS"].iloc[0]
        ax.scatter(rcts["推荐孕周"], rcts["保守成功概率"], color=PALETTE["red"], marker="*", s=120, zorder=5)
        ax.set_title(f"病例 {pid}｜C{int(g['cluster'].iloc[0])}｜推荐 {rcts['推荐孕周']:.1f}周", fontsize=10, fontweight="bold")
        ax.set_xlabel("候选孕周")
        ax.set_ylabel("成功概率")
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True)
    # single legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("图6  代表性个体的RCTS推荐模式", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_figure(fig, output_dir, "图6_代表性个体推荐模式")


def fig_distribution(rec_df: pd.DataFrame, output_dir: Path) -> None:
    colors = strategy_color_map()
    strategies = [s for s in ["RCTS", "原推荐", "固定14周", "固定16周", "阈值80%", "最大概率"] if s in rec_df["策略"].astype(str).unique()]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    data_week = [rec_df[rec_df["策略"].astype(str) == s]["推荐孕周"].dropna().to_numpy(float) for s in strategies]
    bp = axes[0].boxplot(data_week, patch_artist=True, widths=0.55, showfliers=False)
    for patch, s in zip(bp["boxes"], strategies):
        patch.set_facecolor(colors.get(s, PALETTE["light_blue"]))
        patch.set_alpha(0.55)
    rng = np.random.default_rng(2026)
    for i, (s, arr) in enumerate(zip(strategies, data_week), start=1):
        jitter = rng.normal(i, 0.035, size=len(arr))
        axes[0].scatter(jitter, arr, s=12, alpha=0.35, color=colors.get(s, PALETTE["dark"]), linewidths=0)
    axes[0].set_xticks(range(1, len(strategies) + 1), strategies, rotation=25, ha="right")
    axes[0].set_ylabel("推荐孕周")
    axes[0].set_title("(a) 不同策略的推荐孕周分布", loc="left", fontweight="bold")
    axes[0].grid(axis="y")

    # Cluster-wise RCTS waiting time
    rcts = rec_df[rec_df["策略"].astype(str) == "RCTS"].copy()
    clusters = sorted(rcts["cluster"].unique())
    data_wait = [rcts[rcts["cluster"] == cl]["等待周数"].to_numpy(float) for cl in clusters]
    bp2 = axes[1].boxplot(data_wait, patch_artist=True, widths=0.45, showfliers=False)
    cluster_cols = [PALETTE["blue"], PALETTE["red"], PALETTE["green"], PALETTE["purple"]]
    for patch, col in zip(bp2["boxes"], cluster_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    for i, (cl, arr) in enumerate(zip(clusters, data_wait), start=1):
        jitter = rng.normal(i, 0.035, size=len(arr))
        axes[1].scatter(jitter, arr, s=16, alpha=0.45, color=cluster_cols[(i - 1) % len(cluster_cols)], linewidths=0)
    axes[1].set_xticks(range(1, len(clusters) + 1), [f"C{int(cl)}" for cl in clusters])
    axes[1].set_ylabel("等待周数")
    axes[1].set_title("(b) RCTS在不同亚组中的等待时间", loc="left", fontweight="bold")
    axes[1].grid(axis="y")

    fig.suptitle("图7  群体层面的推荐时间分布", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, output_dir, "图7_群体推荐时间分布")


def fig_decision_benefit(summary_df: pd.DataFrame, output_dir: Path) -> None:
    colors = strategy_color_map()
    strategies = [s for s in ["RCTS", "原推荐", "固定14周", "固定16周", "阈值80%", "最大概率"] if s in summary_df["策略"].astype(str).unique()]
    sub = summary_df.set_index("策略").loc[strategies].reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
    metrics = [
        ("观测成功率", "越高越好"),
        ("平均等待周数", "越低越及时"),
        ("预测成功概率", "越高越好"),
        ("平均效用值", "越高越好"),
    ]
    for ax, (metric, subtitle) in zip(axes.flatten(), metrics):
        vals = sub[metric].to_numpy(float)
        bars = ax.bar(range(len(strategies)), vals, color=[colors.get(s, PALETTE["light_blue"]) for s in strategies], alpha=0.82)
        ax.set_xticks(range(len(strategies)), strategies, rotation=25, ha="right")
        ax.set_title(f"{metric}（{subtitle}）", loc="left", fontweight="bold")
        ax.grid(axis="y")
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width()/2, b.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        if metric in ["观测成功率", "预测成功概率"]:
            ax.set_ylim(0, 1.05)
    fig.suptitle("图8  不同推荐策略的决策收益比较", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, output_dir, "图8_策略决策收益比较")


def fig_ablation(ablation_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    labels = ablation_df["模型/策略"].tolist()
    short_labels = [s.replace("去除", "-").replace("不用", "-") for s in labels]
    metrics = ["观测成功率", "平均等待周数", "平均效用值"]
    cols = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"]]
    for ax, metric, col in zip(axes, metrics, cols):
        vals = ablation_df[metric].to_numpy(float)
        ax.plot(range(len(labels)), vals, marker="o", linewidth=2.2, color=col)
        ax.set_xticks(range(len(labels)), short_labels, rotation=28, ha="right")
        ax.set_title(metric, loc="left", fontweight="bold")
        ax.grid(True)
        for x, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(x, v, f"{v:.2f}", fontsize=8, ha="center", va="bottom")
        if metric == "观测成功率":
            ax.set_ylim(0, 1.05)
    fig.suptitle("图9  RCTS模块消融实验", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_figure(fig, output_dir, "图9_RCTS消融实验")


def fig_sensitivity(sensitivity_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
    lambda_df = sensitivity_df[sensitivity_df["敏感性类型"] == "lambda"].sort_values("参数值")
    eps_df = sensitivity_df[sensitivity_df["敏感性类型"] == "epsilon_scale"].sort_values("参数值")
    panels = [
        (axes[0, 0], lambda_df, "参数值", "平均等待周数", "(a) 等待成本权重λ对等待时间的影响", PALETTE["blue"]),
        (axes[0, 1], lambda_df, "参数值", "观测成功率", "(b) 等待成本权重λ对观测成功率的影响", PALETTE["red"]),
        (axes[1, 0], eps_df, "参数值", "平均等待周数", "(c) 鲁棒误差系数对等待时间的影响", PALETTE["green"]),
        (axes[1, 1], eps_df, "参数值", "观测成功率", "(d) 鲁棒误差系数对观测成功率的影响", PALETTE["orange"]),
    ]
    for ax, sub, xcol, ycol, title, col in panels:
        ax.plot(sub[xcol], sub[ycol], marker="o", linewidth=2.2, color=col)
        ax.set_xlabel("λ" if "λ" in title else "误差系数")
        ax.set_ylabel(ycol)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(True)
        if "成功率" in ycol:
            ax.set_ylim(0, 1.05)
    fig.suptitle("图10  RCTS关键参数敏感性分析", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, output_dir, "图10_参数敏感性分析")


def fig_subgroup_heterogeneity(df_diag: pd.DataFrame, rec_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    rcts = rec_df[rec_df["策略"].astype(str) == "RCTS"].copy()
    clusters = sorted(rcts["cluster"].unique())
    cluster_cols = {cl: [PALETTE["blue"], PALETTE["red"], PALETTE["green"], PALETTE["purple"]][i % 4] for i, cl in enumerate(clusters)}

    # Mean conservative probability as a function of waiting time, interpolated to common grid.
    grid = np.linspace(0, 15, 80)
    for cl in clusters:
        curves = []
        for _, g in df_diag[df_diag["cluster"] == cl].groupby("孕妇代码"):
            g = g.sort_values("candidate_week")
            wait = np.maximum(0, g["candidate_week"].to_numpy(float) - float(g["current_week"].iloc[0]))
            p = g["decision_prob_lower"].to_numpy(float)
            if len(np.unique(wait)) < 2:
                continue
            curves.append(np.interp(grid, wait, p, left=p[0], right=p[-1]))
        if curves:
            arr = np.vstack(curves)
            mean = arr.mean(axis=0)
            axes[0].plot(grid, mean, color=cluster_cols[cl], linewidth=2.3, label=f"C{int(cl)}")
            axes[0].fill_between(grid, np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0),
                                 color=cluster_cols[cl], alpha=0.12)
    axes[0].set_title("(a) 亚组平均保守成功概率曲线", loc="left", fontweight="bold")
    axes[0].set_xlabel("等待周数")
    axes[0].set_ylabel("保守成功概率")
    axes[0].set_ylim(-0.02, 1.03)
    axes[0].legend()
    axes[0].grid(True)

    # Scatter current week vs recommended week.
    for cl in clusters:
        gg = rcts[rcts["cluster"] == cl]
        axes[1].scatter(gg["当前孕周"], gg["推荐孕周"], s=36, alpha=0.75, color=cluster_cols[cl], label=f"C{int(cl)}")
    minv = min(rcts["当前孕周"].min(), rcts["推荐孕周"].min()) - 0.5
    maxv = max(rcts["当前孕周"].max(), rcts["推荐孕周"].max()) + 0.5
    axes[1].plot([minv, maxv], [minv, maxv], linestyle="--", color=PALETTE["gray"], linewidth=1.0)
    axes[1].set_xlim(minv, maxv)
    axes[1].set_ylim(minv, maxv)
    axes[1].set_title("(b) 当前孕周与RCTS推荐孕周", loc="left", fontweight="bold")
    axes[1].set_xlabel("当前孕周")
    axes[1].set_ylabel("推荐孕周")
    axes[1].legend()
    axes[1].grid(True)

    # Cluster summary bars.
    cluster_summary = []
    for cl in clusters:
        gg = rcts[rcts["cluster"] == cl]
        eg = gg[gg["观测成功"].notna()]
        cluster_summary.append({
            "cluster": cl,
            "平均等待周数": gg["等待周数"].mean(),
            "观测成功率": eg["观测成功"].mean() if len(eg) else np.nan,
        })
    cs = pd.DataFrame(cluster_summary)
    x = np.arange(len(clusters))
    width = 0.35
    ax2 = axes[2]
    ax3 = ax2.twinx()
    ax2.bar(x - width/2, cs["平均等待周数"], width, color=[cluster_cols[cl] for cl in clusters], alpha=0.55, label="平均等待周数")
    ax3.bar(x + width/2, cs["观测成功率"], width, color=PALETTE["green"], alpha=0.55, label="观测成功率")
    ax2.set_xticks(x, [f"C{int(cl)}" for cl in clusters])
    ax2.set_ylabel("平均等待周数")
    ax3.set_ylabel("观测成功率")
    ax3.set_ylim(0, 1.05)
    ax2.set_title("(c) 亚组层面推荐效果", loc="left", fontweight="bold")
    ax2.grid(axis="y")
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=8)

    fig.suptitle("图11  亚组发现到RCTS推荐的决策闭环", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, output_dir, "图11_亚组决策异质性闭环")


def fig_pseudocode(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    ax.axis("off")
    title = "图12  RCTS鲁棒校准型时机搜索算法伪代码"
    ax.text(0.5, 0.96, title, ha="center", va="top", fontsize=15, fontweight="bold")
    pseudo = [
        "输入：候选孕周集合 W_i、预测分布/概率得分、当前孕周 w_i^0、等待成本 λ、误差系数 η",
        "1. 将候选周得分转换为累计成功概率：  p_i(w)=P(T_i≤w)",
        "2. 对成功概率曲线做单调投影，并进一步做离散凹投影，得到结构化曲线 p̃_i(w)",
        "3. 根据局部校准误差构造误差半径 ε_i(w)，形成保守概率下界 p_i^L(w)=max{0,p̃_i(w)-ε_i(w)}",
        "4. 对相邻候选周计算边际净收益：D_i(k)=[p_i^L(w_{k+1})-p_i^L(w_k)]-λ(w_{k+1}-w_k)",
        "5. 若首次出现 D_i(k)≤0，则输出 w_k；若所有 D_i(k)>0，则输出最晚候选周",
        "输出：个体化推荐采样孕周 w_i^RCTS",
    ]
    y = 0.84
    for i, line in enumerate(pseudo):
        if i == 0 or i == len(pseudo) - 1:
            bbox = dict(boxstyle="round,pad=0.35", facecolor="#EEF2FF", edgecolor=PALETTE["blue"], linewidth=1.0)
            ax.text(0.05, y, line, ha="left", va="top", fontsize=11, bbox=bbox)
        else:
            bbox = dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=PALETTE["light_gray"], linewidth=1.0)
            ax.text(0.08, y, line, ha="left", va="top", fontsize=10.5, bbox=bbox)
        y -= 0.105
    ax.text(0.5, 0.07, "核心解释：当继续等待带来的保守成功率提升首次不足以覆盖等待成本时，即推荐采样。",
            ha="center", va="center", fontsize=12, color=PALETTE["red"], fontweight="bold")
    save_figure(fig, output_dir, "图12_RCTS算法伪代码")


def fig_structural_diagnostics(struct_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    metrics = ["单调违反率", "边际递减违反率"]
    for ax, metric in zip(axes, metrics):
        raw = struct_df[struct_df["曲线类型"] == "原始决策概率"][metric]
        st = struct_df[struct_df["曲线类型"] == "结构化概率"][metric]
        data = [raw, st]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5)
        for patch, col in zip(bp["boxes"], [PALETTE["orange"], PALETTE["blue"]]):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
        ax.set_xticks([1, 2], ["原始概率", "结构化概率"])
        ax.set_ylabel(metric)
        ax.set_title(metric, loc="left", fontweight="bold")
        ax.grid(axis="y")
    fig.suptitle("补充图S1  概率曲线结构化处理效果", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, output_dir, "补充图S1_概率结构化诊断")


# -----------------------------------------------------------------------------
# Export and report
# -----------------------------------------------------------------------------

def round_table(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].round(digits)
    return out


def export_tables(
    output_dir: Path,
    module_table: pd.DataFrame,
    metric_table: pd.DataFrame,
    summary_table: pd.DataFrame,
    cases_table: pd.DataFrame,
    ablation_table: pd.DataFrame,
    sensitivity_table: pd.DataFrame,
    struct_table: pd.DataFrame,
    rec_df: pd.DataFrame,
    diag_df: pd.DataFrame,
) -> Path:
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    table_map = {
        "表2_框架模块更新": module_table,
        "表3_推荐策略群体对比": round_table(summary_table),
        "表4_代表病例解释": round_table(cases_table),
        "表5_RCTS消融实验": round_table(ablation_table),
        "表6_参数敏感性分析": round_table(sensitivity_table),
        "补充表S1_评价指标更新": metric_table,
        "补充表S2_结构化诊断": round_table(struct_table),
    }
    for stem, table in table_map.items():
        table.to_csv(tables_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")

    rec_df.to_csv(tables_dir / "patient_level_recommendations_long.csv", index=False, encoding="utf-8-sig")
    diag_df.to_csv(tables_dir / "candidate_level_curves_with_rcts.csv", index=False, encoding="utf-8-sig")

    xlsx_path = output_dir / "RCTS_NIPT_results_tables.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
        for stem, table in table_map.items():
            sheet_name = stem[:31]
            table.to_excel(writer, sheet_name=sheet_name, index=False)
        rec_df.to_excel(writer, sheet_name="个体推荐长表", index=False)
        diag_df.to_excel(writer, sheet_name="候选周曲线诊断", index=False)
        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E79", "border": 1, "align": "center"})
        num_fmt = workbook.add_format({"num_format": "0.000"})
        for sheet_name, worksheet in writer.sheets.items():
            worksheet.freeze_panes(1, 0)
            worksheet.set_row(0, 22, header_fmt)
            worksheet.autofilter(0, 0, 0, max(0, worksheet.dim_colmax or 0))
            for col_idx in range(0, min(worksheet.dim_colmax + 1 if worksheet.dim_colmax is not None else 10, 40)):
                worksheet.set_column(col_idx, col_idx, 14, num_fmt)
            worksheet.set_column(0, 0, 18)
            worksheet.set_column(1, 8, 16)
    return xlsx_path


def make_markdown_report(
    output_dir: Path,
    input_path: Path,
    cfg: RCTSConfig,
    df: pd.DataFrame,
    summary_table: pd.DataFrame,
    ablation_table: pd.DataFrame,
    cases_table: pd.DataFrame,
    global_ece: float,
) -> Path:
    report_path = output_dir / "论文新增与修改内容建议.md"
    rcts_row = summary_table[summary_table["策略"] == "RCTS"].iloc[0]
    best_success = summary_table.sort_values("观测成功率", ascending=False).iloc[0]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# RCTS 结果与论文新增内容建议\n\n")
        f.write(f"数据文件：`{input_path.name}`\n\n")
        f.write("## 1. 运行设置\n\n")
        f.write(f"- 概率模式：`{cfg.probability_mode}`。默认将 `raw_prob` 解释为候选孕周分布得分，并转换为累计成功概率。\n")
        f.write(f"- 临床可行采样区间：`[{cfg.min_week}, {cfg.max_week}]`周。\n")
        f.write(f"- 等待成本权重 λ：`{cfg.lambda_value}`。\n")
        f.write(f"- 阈值规则：`{cfg.threshold_value:.2f}`。\n")
        f.write(f"- 鲁棒误差系数：`{cfg.epsilon_scale}`；误差半径上限：`{cfg.max_epsilon}`。\n")
        f.write(f"- 事件行估计ECE（用于误差半径参考）：`{global_ece:.3f}`。\n\n")
        f.write("## 2. 数据概览\n\n")
        f.write(f"- 孕妇数量：{df['孕妇代码'].nunique()}。\n")
        f.write(f"- 候选孕周记录数：{len(df)}。\n")
        f.write(f"- 亚组数量：{df['cluster'].nunique()}。\n")
        if "event" in df.columns:
            f.write(f"- event=1的候选记录比例：{df['event'].mean():.3f}。\n")
        f.write("\n## 3. 主结果摘要\n\n")
        f.write(f"- RCTS平均推荐孕周为 **{rcts_row['平均推荐孕周']:.2f}周**，平均等待 **{rcts_row['平均等待周数']:.2f}周**。\n")
        f.write(f"- RCTS推荐时点的平均保守/策略成功概率为 **{rcts_row['预测成功概率']:.3f}**，观测成功率为 **{rcts_row['观测成功率']:.3f}**。\n")
        f.write(f"- 观测成功率最高的策略为 **{best_success['策略']}**（{best_success['观测成功率']:.3f}），但需同时比较等待时间和效用。\n")
        f.write("\n## 4. 建议插入位置\n\n")
        f.write("### 2.5 节：基于鲁棒校准概率与cutoff结构的个体化采样时机推荐\n\n")
        f.write("建议在原2.5第一段后补充以下逻辑：XGBoost概率预测只能回答候选孕周的成功概率，临床决策还必须同时权衡及时性、失败风险与概率失准；由于候选孕周是一维有序动作空间，成功概率随孕周推进整体上升、等待成本递增，因此该问题具有cutoff结构，无需MOPSO/NSGA类黑箱随机搜索。\n\n")
        f.write("### 3.4 节：RCTS个体化推荐结果与决策价值分析\n\n")
        f.write("建议依次放置：\n\n")
        f.write("1. **图5 RCTS个体化推荐机制四联图**：展示概率曲线、边际净收益、等待—失败风险权衡和临床时间轴映射。\n")
        f.write("2. **图6 代表性个体推荐模式**：展示不同类型孕妇的概率曲线与推荐点。\n")
        f.write("3. **图7 群体推荐时间分布**：展示RCTS与基线策略的推荐孕周分布，以及亚组等待差异。\n")
        f.write("4. **图8 策略决策收益比较**：从观测成功率、等待时间、预测成功概率和效用四个维度比较策略。\n")
        f.write("5. **表3 推荐策略群体对比**：作为检测时间结果表，是3.4的核心数值表。\n")
        f.write("6. **表4 代表病例解释表**：用于说明不同推荐点的临床含义。\n\n")
        f.write("### 3.6 节：消融实验与鲁棒性分析\n\n")
        f.write("建议依次放置：\n\n")
        f.write("1. **图9 RCTS模块消融实验** 和 **表5 RCTS消融实验**：验证鲁棒校正、cutoff、结构投影、累计概率转换等模块的贡献。\n")
        f.write("2. **图10 参数敏感性分析** 和 **表6 参数敏感性分析**：展示λ与误差系数变化下推荐结果是否稳定。\n")
        f.write("3. **图11 亚组决策异质性闭环**：回收DPC亚组发现，说明亚组差异如何进入最终推荐。\n")
        f.write("4. **图12 RCTS算法伪代码**：可放在2.5或3.6，建议放在2.5作为算法图。\n\n")
        f.write("## 5. 需要在正文中谨慎说明的点\n\n")
        f.write("- 当前脚本默认将 `raw_prob` 转换为累计成功概率。如果后续确认 `success_prob` 已经是校准后的累计成功概率，只需要将参数改为 `--probability_mode direct_success` 重新运行。\n")
        f.write("- event=0样本按删失处理，不纳入观测成功率分母，但仍参与推荐生成和预测概率统计。\n")
        f.write("- RCTS的理论最优性依赖结构化概率曲线的单调性与边际收益递减性；代码已通过单调投影与离散凹投影进行处理，并输出补充图S1验证。\n")
    return report_path


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RCTS optimization for NIPT sampling timing.")
    parser.add_argument("--input", type=str, required=True, help="Path to individual_probability_curves_cluster_aware.xlsx")
    parser.add_argument("--output_dir", type=str, default="rcts_outputs", help="Output directory")
    parser.add_argument("--probability_mode", type=str, default="cdf_from_raw",
                        choices=["cdf_from_raw", "cdf_from_success", "direct_success", "direct_raw"],
                        help="How to construct success probability curves from row-wise predictions")
    parser.add_argument("--lambda_value", type=float, default=0.05, help="Waiting-cost weight λ")
    parser.add_argument("--threshold_value", type=float, default=0.80, help="Threshold rule probability level")
    parser.add_argument("--epsilon_scale", type=float, default=0.25, help="Scale factor for calibration-error radius")
    parser.add_argument("--max_epsilon", type=float, default=0.15, help="Maximum local uncertainty radius")
    parser.add_argument("--min_week", type=float, default=12.0, help="Minimum clinically feasible sampling week")
    parser.add_argument("--max_week", type=float, default=25.0, help="Maximum clinically feasible sampling week")
    parser.add_argument("--no_concavity", action="store_true", help="Disable discrete concavity projection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    set_chinese_matplotlib_style()
    np.random.seed(2026)

    cfg = RCTSConfig(
        probability_mode=args.probability_mode,
        lambda_value=args.lambda_value,
        threshold_value=args.threshold_value,
        epsilon_scale=args.epsilon_scale,
        max_epsilon=args.max_epsilon,
        min_week=args.min_week,
        max_week=args.max_week,
        enforce_concavity=not args.no_concavity,
    )

    print(f"[1/7] Loading data: {input_path}")
    original_df = load_probability_data(input_path)

    before_rows = len(original_df)
    before_subjects = original_df["孕妇代码"].nunique()
    original_df = original_df[(original_df["candidate_week"] >= cfg.min_week - 1e-9) & (original_df["candidate_week"] <= cfg.max_week + 1e-9)].copy()
    after_subjects = original_df["孕妇代码"].nunique()
    if after_subjects < before_subjects:
        raise ValueError("临床可行区间筛选后有孕妇没有候选孕周，请检查 min_week/max_week 设置。")
    print(f"      rows={len(original_df)}, subjects={original_df['孕妇代码'].nunique()}, clusters={original_df['cluster'].nunique()}, clinical_window=[{cfg.min_week}, {cfg.max_week}]")
    if len(original_df) < before_rows:
        print(f"      filtered candidate rows outside clinical window: {before_rows - len(original_df)}")

    print("[2/7] Constructing structured probability curves")
    df_proc = probability_preprocess_for_all(original_df, cfg)
    df_proc = estimate_error_radius(df_proc, cfg)
    global_ece = df_proc.attrs.get("global_ece", np.nan)
    print(f"      estimated ECE for uncertainty radius={global_ece:.4f}")

    print("[3/7] Generating RCTS and baseline recommendations")
    rec_df, diag_df = generate_recommendations(df_proc, cfg)
    summary_table = strategy_summary_table(rec_df)
    module_table = make_module_update_table()
    metric_table = make_metric_update_table()
    ablation_table = ablation_experiments(diag_df, cfg)
    sensitivity_table = sensitivity_analysis(original_df, cfg)
    struct_table = structural_diagnostics(diag_df)
    cases_table = representative_cases_table(rec_df, diag_df)

    print("[4/7] Exporting tables")
    xlsx_path = export_tables(output_dir, module_table, metric_table, summary_table, cases_table,
                              ablation_table, sensitivity_table, struct_table, rec_df, diag_df)

    print("[5/7] Generating publication-style figures")
    fig_individual_mechanism(diag_df, rec_df, figures_dir)
    fig_representative_patterns(diag_df, rec_df, cases_table, figures_dir)
    fig_distribution(rec_df, figures_dir)
    fig_decision_benefit(summary_table, figures_dir)
    fig_ablation(ablation_table, figures_dir)
    fig_sensitivity(sensitivity_table, figures_dir)
    fig_subgroup_heterogeneity(diag_df, rec_df, figures_dir)
    fig_pseudocode(figures_dir)
    fig_structural_diagnostics(struct_table, figures_dir)

    print("[6/7] Writing paper insertion report")
    report_path = make_markdown_report(output_dir, input_path, cfg, original_df, summary_table,
                                       ablation_table, cases_table, global_ece)

    print("[7/7] Done")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Tables workbook: {xlsx_path.resolve()}")
    print(f"Report: {report_path.resolve()}")
    print("\nMain strategy summary:")
    print(round_table(summary_table).to_string(index=False))


if __name__ == "__main__":
    main()
