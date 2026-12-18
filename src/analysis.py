"""Phân tích chủ đề theo thời gian và theo nguồn báo, đối chiếu với chuyên mục. PHẦN CỦA QUÂN (xem HUONG_DAN_Quan.md).

    python -m src.analysis        # chạy sau python -m src.labeling

Đầu vào có sẵn: data/articles_clean.csv (cột month, source, category), results/models/doc_topic_nmf.npy,
                results/tables/topics.csv (tên chủ đề), src.categories.reference_labels (chuyên mục đã gộp),
                src.evaluate.external (NMI, ARI).
Đầu ra bắt buộc (app đọc):
  results/tables/topic_share_by_quarter.csv   hàng = quý, cột = chủ đề theo thứ tự 0..K-1, giá trị = tỷ trọng
  results/figures/topic_share_by_quarter.png, topic_share_by_source.png
Đầu ra nên có cho báo cáo: xu hướng tăng giảm, kiểm định chủ đề có phụ thuộc nguồn báo không,
                           bảng/hình chủ đề x chuyên mục của báo.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, linregress, spearmanr

from src.config import FIGURES, MODELS, TABLES, load_config
from src.categories import reference_labels
from src.evaluate import external
from src.features import load_articles


def _load_topic_names(n_topics: int) -> list[str]:
    """Đọc tên chủ đề từ results/tables/topics.csv theo đúng thứ tự 0..K-1."""
    path = TABLES / "topics.csv"
    names = {t: f"Chủ đề {t:02d}" for t in range(n_topics)}
    if path.exists():
        tdf = pd.read_csv(path, encoding="utf-8-sig")
        if {"topic", "name"}.issubset(tdf.columns):
            for row in tdf.itertuples(index=False):
                t = int(row.topic)
                if 0 <= t < n_topics and pd.notna(row.name) and str(row.name).strip():
                    names[t] = str(row.name).strip()
    return [f"T{t:02d}: {names[t]}" for t in range(n_topics)]


def _month_to_quarter(months: pd.Series) -> pd.Series:
    """Chuyển chuỗi YYYY-MM -> YYYYQ1..YYYYQ4; giá trị lỗi -> None."""
    dt = pd.to_datetime(months.astype(str).str.slice(0, 7), format="%Y-%m", errors="coerce")
    out = pd.Series(index=months.index, dtype=object)
    valid = dt.notna()
    out.loc[valid] = dt.loc[valid].dt.to_period("Q").astype(str)
    return out


def _analyze_time(quarters: pd.Series, M: np.ndarray, col_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tính tỷ trọng chủ đề theo quý và thống kê xu hướng tăng/giảm."""
    n_topics = M.shape[1]
    valid = quarters.notna()
    M_valid = M[valid.values]
    q_valid = quarters.loc[valid].astype(str).values

    q_df = pd.DataFrame(M_valid, columns=col_names)
    q_df["quarter"] = q_valid
    by_quarter = q_df.groupby("quarter", sort=True)[col_names].mean()
    # Chuẩn hóa lại để mỗi hàng quý có tổng đúng bằng 1
    by_quarter = by_quarter.div(by_quarter.sum(axis=1), axis=0)
    by_quarter.index.name = "quarter"

    x = np.arange(len(by_quarter), dtype=float)
    mid = max(1, len(by_quarter) // 2)
    trend_rows = []
    for t, col in enumerate(col_names):
        y = by_quarter[col].to_numpy(dtype=float)
        if len(y) >= 3 and np.std(y) > 0:
            lr = linregress(x, y)
            rho, sp_p = spearmanr(x, y)
            slope, p_lin, r_val = float(lr.slope), float(lr.pvalue), float(lr.rvalue)
            rho, sp_p = float(rho), float(sp_p)
        else:
            slope, p_lin, r_val, rho, sp_p = 0.0, float("nan"), float("nan"), float("nan"), float("nan")

        if not np.isnan(p_lin) and p_lin < 0.05:
            direction = "Tăng" if slope > 0 else "Giảm"
        else:
            direction = "Ổn định"

        first_half = float(y[:mid].mean())
        second_half = float(y[mid:].mean()) if len(y) > mid else first_half
        peak_idx = int(np.argmax(y))
        trend_rows.append({
            "topic": t,
            "topic_label": col,
            "mean_share": round(float(y.mean()), 4),
            "first_half_share": round(first_half, 4),
            "second_half_share": round(second_half, 4),
            "delta_half": round(second_half - first_half, 4),
            "slope_per_quarter": round(slope, 5),
            "r_linear": round(r_val, 4) if not np.isnan(r_val) else np.nan,
            "p_linear": round(p_lin, 4) if not np.isnan(p_lin) else np.nan,
            "spearman_rho": round(rho, 4) if not np.isnan(rho) else np.nan,
            "p_spearman": round(sp_p, 4) if not np.isnan(sp_p) else np.nan,
            "peak_quarter": str(by_quarter.index[peak_idx]),
            "peak_share": round(float(y[peak_idx]), 4),
            "trend": direction,
        })

    trend_df = pd.DataFrame(trend_rows)
    return by_quarter.round(4), trend_df


def _analyze_sources(
    sources: pd.Series,
    M: np.ndarray,
    primary: np.ndarray,
    col_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Phân tích chủ đề theo nguồn báo và kiểm định độc lập Chi-square."""
    n_topics = M.shape[1]
    src_df = pd.DataFrame(M, columns=col_names)
    src_df["source"] = sources.astype(str).values
    by_source = src_df.groupby("source", sort=True)[col_names].mean()
    by_source = by_source.div(by_source.sum(axis=1), axis=0)
    by_source.index.name = "source"

    # Bảng tần số nhãn chính để kiểm định Chi-square
    ct = pd.crosstab(sources.astype(str), pd.Series(primary, name="topic"))
    ct = ct.reindex(columns=range(n_topics), fill_value=0)
    ct.columns = col_names

    # Chỉ giữ cột/hàng có tổng > 0 khi kiểm định
    ct_nz = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct_nz.shape[0] >= 2 and ct_nz.shape[1] >= 2:
        chi2, p_val, dof, expected = chi2_contingency(ct_nz.to_numpy())
        n_total = float(ct_nz.to_numpy().sum())
        min_dim = min(ct_nz.shape[0] - 1, ct_nz.shape[1] - 1)
        cramers_v = float(np.sqrt(chi2 / (n_total * min_dim))) if min_dim > 0 and n_total > 0 else float("nan")
        # Phần dư chuẩn hóa Pearson: (O - E) / sqrt(E)
        resid = pd.DataFrame(
            (ct_nz.to_numpy() - expected) / np.sqrt(np.maximum(expected, 1e-12)),
            index=ct_nz.index,
            columns=ct_nz.columns,
        ).round(3)
    else:
        chi2, p_val, dof, cramers_v = float("nan"), float("nan"), 0, float("nan")
        resid = pd.DataFrame(index=ct.index, columns=ct.columns, dtype=float)

    chi2_summary = {
        "n_docs": int(ct.to_numpy().sum()),
        "n_sources": int(ct_nz.shape[0]),
        "n_topics": int(ct_nz.shape[1]),
        "chi2": round(float(chi2), 4) if not np.isnan(chi2) else np.nan,
        "dof": int(dof),
        "p_value": float(p_val) if not np.isnan(p_val) else np.nan,
        "cramers_v": round(cramers_v, 4) if not np.isnan(cramers_v) else np.nan,
        "dependent_alpha_0_05": bool(not np.isnan(p_val) and p_val < 0.05),
    }
    return by_source.round(4), ct, resid, chi2_summary


def _analyze_categories(
    df: pd.DataFrame,
    primary: np.ndarray,
    col_names: list[str],
    cfg: dict,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict]:
    """Đối chiếu nhãn chủ đề với chuyên mục có sẵn của báo (đã gộp qua configs/category_mapping.csv)."""
    if "category" not in df.columns:
        return None, None, {"nmi": float("nan"), "ari": float("nan"), "n_mapped": 0}
    try:
        ref = reference_labels(df, cfg)
    except Exception as e:
        print(f"   [Chuyên mục] Bỏ qua đối chiếu chuyên mục ({e}).")
        return None, None, {"nmi": float("nan"), "ari": float("nan"), "n_mapped": 0}

    ext = external(primary, ref.values)
    valid = ref.notna().values
    n_mapped = int(valid.sum())
    if n_mapped < 2:
        return None, None, {**ext, "n_mapped": n_mapped}

    ct = pd.crosstab(pd.Series(primary[valid], name="topic"), pd.Series(ref.values[valid].astype(str), name="category"))
    ct = ct.reindex(index=range(len(col_names)), fill_value=0)
    ct.index = col_names
    ct.index.name = "topic"

    # Tỷ trọng chuyên mục trong từng chủ đề (mỗi hàng tổng = 1)
    row_share = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).round(4)

    align_rows = []
    for t, label in enumerate(col_names):
        counts = ct.loc[label]
        total_t = int(counts.sum())
        if total_t > 0:
            dom_cat = str(counts.idxmax())
            purity = round(float(counts.max() / total_t), 4)
        else:
            dom_cat, purity = "", float("nan")
        align_rows.append({
            "topic": t,
            "topic_label": label,
            "n_mapped_docs": total_t,
            "dominant_category": dom_cat,
            "purity": purity,
            "overall_nmi": round(ext["nmi"], 4) if not np.isnan(ext["nmi"]) else np.nan,
            "overall_ari": round(ext["ari"], 4) if not np.isnan(ext["ari"]) else np.nan,
        })

    return row_share, pd.DataFrame(align_rows), {**ext, "n_mapped": n_mapped}


def _plot_by_quarter(by_quarter: pd.DataFrame, trend_df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_topics = by_quarter.shape[1]
    cmap = plt.get_cmap("tab20" if n_topics > 10 else "tab10")
    colors = [cmap(i % cmap.N) for i in range(n_topics)]

    # 1. Biểu đồ miền chồng (bắt buộc cho app: topic_share_by_quarter.png)
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(by_quarter))
    ax.stackplot(
        x,
        (by_quarter.to_numpy().T * 100.0),
        labels=[c[:34] for c in by_quarter.columns],
        colors=colors,
        alpha=0.9,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(by_quarter.index, rotation=35, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Tỷ trọng (%)")
    ax.set_title("Tỷ trọng các chủ đề AI theo quý")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "topic_share_by_quarter.png", dpi=150)
    plt.close(fig)

    # 2. Biểu đồ xu hướng tăng/giảm (hình bổ sung cho báo cáo mục 6.4)
    if len(trend_df) > 0 and trend_df["slope_per_quarter"].notna().any():
        ordered = trend_df.sort_values("slope_per_quarter", ascending=True)
        bar_colors = [
            "#55A868" if d == "Tăng" else ("#C44E52" if d == "Giảm" else "#8C8C8C")
            for d in ordered["trend"]
        ]
        fig, ax = plt.subplots(figsize=(10, max(4.5, 0.42 * len(ordered) + 1.5)))
        ax.barh(ordered["topic_label"].str.slice(0, 40), ordered["slope_per_quarter"] * 100.0, color=bar_colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Độ dốc tuyến tính (% tỷ trọng / quý)")
        ax.set_title("Xu hướng tăng/giảm tỷ trọng chủ đề theo quý (xanh: tăng, đỏ: giảm, p < 0,05)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES / "topic_trend.png", dpi=150)
        plt.close(fig)


def _plot_by_source(by_source: pd.DataFrame, chi2_summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Ma trận % tỷ trọng: hàng = chủ đề, cột = nguồn báo (mỗi cột tổng = 100%)
    mat_pct = by_source.T * 100.0
    mat_pct.index = [idx[:38] for idx in mat_pct.index]

    n_topics, n_sources = mat_pct.shape
    fig, ax = plt.subplots(figsize=(max(7.0, 2.2 * n_sources + 3.5), max(5.0, 0.45 * n_topics + 1.8)))
    sns.heatmap(
        mat_pct,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.4,
        cbar_kws={"label": "Tỷ trọng trong nguồn (%)"},
        ax=ax,
    )
    chi2_val = chi2_summary.get("chi2")
    p_val = chi2_summary.get("p_value")
    v_val = chi2_summary.get("cramers_v")
    if pd.notna(chi2_val) and pd.notna(p_val):
        p_txt = "< 0.001" if p_val < 0.001 else f"= {p_val:.4f}"
        subtitle = f" (χ² = {chi2_val:.1f}, p {p_txt}, Cramér's V = {v_val:.3f})"
    else:
        subtitle = ""
    ax.set_title(f"Phân bố tỷ trọng chủ đề theo nguồn báo (%){subtitle}", fontsize=11)
    ax.set_xlabel("Nguồn báo")
    ax.set_ylabel("")
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "topic_share_by_source.png", dpi=150)
    plt.close(fig)


def _plot_by_category(cat_share: pd.DataFrame, ext_info: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    mat_pct = cat_share * 100.0
    mat_pct.index = [idx[:36] for idx in mat_pct.index]

    n_topics, n_cats = mat_pct.shape
    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * n_cats + 3.5), max(5.0, 0.45 * n_topics + 1.8)))
    sns.heatmap(
        mat_pct,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        linewidths=0.4,
        cbar_kws={"label": "Tỷ trọng chuyên mục trong chủ đề (%)"},
        ax=ax,
    )
    nmi = ext_info.get("nmi", float("nan"))
    ari = ext_info.get("ari", float("nan"))
    n_mapped = ext_info.get("n_mapped", 0)
    title = f"Đối chiếu chủ đề × chuyên mục báo (N={n_mapped}, NMI={nmi:.3f}, ARI={ari:.3f})"
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Chuyên mục tham chiếu (đã gộp)")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "topic_by_category.png", dpi=150)
    plt.close(fig)


def run(cfg: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    final_model = str((cfg.get("labeling") or {}).get("final_model", "nmf"))
    doc_topic_path = MODELS / f"doc_topic_{final_model}.npy"
    if not doc_topic_path.exists():
        raise SystemExit(f"Không tìm thấy {doc_topic_path}. Hãy chạy bước compare_models trước.")

    df = load_articles()
    M = np.asarray(np.load(doc_topic_path), dtype=float)
    if M.shape[0] != len(df):
        raise ValueError(f"Số dòng {doc_topic_path} ({M.shape[0]}) không khớp articles_clean.csv ({len(df)}).")

    row_sums = M.sum(axis=1, keepdims=True)
    M = np.where(row_sums > 0, M / np.maximum(row_sums, 1e-12), 1.0 / M.shape[1])

    n_topics = M.shape[1]
    primary = M.argmax(axis=1).astype(int)
    col_names = _load_topic_names(n_topics)

    # 1. Phân tích theo quý & xu hướng tăng/giảm
    quarters = _month_to_quarter(df["month"])
    by_quarter, trend_df = _analyze_time(quarters, M, col_names)
    by_quarter.to_csv(TABLES / "topic_share_by_quarter.csv", encoding="utf-8-sig")
    trend_df.to_csv(TABLES / "topic_trend.csv", index=False, encoding="utf-8-sig")
    _plot_by_quarter(by_quarter, trend_df)

    # 2. Phân tích theo nguồn báo & kiểm định Chi-square
    by_source, ct_source, resid_source, chi2_summary = _analyze_sources(df["source"], M, primary, col_names)
    by_source.to_csv(TABLES / "topic_share_by_source.csv", encoding="utf-8-sig")
    ct_source.to_csv(TABLES / "topic_counts_by_source.csv", encoding="utf-8-sig")
    resid_source.to_csv(TABLES / "source_residuals.csv", encoding="utf-8-sig")
    pd.DataFrame([chi2_summary]).to_csv(TABLES / "source_chi2.csv", index=False, encoding="utf-8-sig")
    _plot_by_source(by_source, chi2_summary)

    # 3. Đối chiếu với chuyên mục của báo (NMI, ARI)
    cat_share, align_df, ext_info = _analyze_categories(df, primary, col_names, cfg)
    if cat_share is not None:
        cat_share.to_csv(TABLES / "topic_by_category.csv", encoding="utf-8-sig")
        align_df.to_csv(TABLES / "category_alignment.csv", index=False, encoding="utf-8-sig")
        _plot_by_category(cat_share, ext_info)

    print("Xu hướng chủ đề theo quý:")
    print(trend_df[["topic", "mean_share", "slope_per_quarter", "peak_quarter", "trend"]].to_string(index=False))
    print(f"\nKiểm định nguồn báo × chủ đề: χ²={chi2_summary['chi2']}, p={chi2_summary['p_value']}, "
          f"Cramér's V={chi2_summary['cramers_v']}")
    if ext_info.get("n_mapped", 0) >= 2:
        print(f"Đối chiếu chuyên mục (N={ext_info['n_mapped']}): NMI={ext_info['nmi']:.4f}, ARI={ext_info['ari']:.4f}")
    print(f"\nĐã lưu bảng và hình phân tích tại {TABLES} và {FIGURES}.")


if __name__ == "__main__":
    run(load_config())
