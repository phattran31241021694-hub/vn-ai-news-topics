"""Chủ đề theo thời gian, theo nguồn báo, đối chiếu 300 bài đã gán nhãn. Người phụ trách: Quân.

    python -m src.analysis        # chạy sau python -m src.labeling

Tỷ trọng chủ đề tính bằng TỔNG ĐIỂM THÀNH VIÊN (nhãn mờ), không đếm nhãn cứng: một bài nói về cả chip và đầu tư
đóng góp vào cả hai chủ đề theo đúng tỷ lệ của nó.

Đầu ra:
  results/tables/topic_share_by_quarter.csv   hàng = quý, cột = chủ đề theo thứ tự 0..K-1 (app đọc)
  results/tables/topic_trend.csv              tỷ trọng năm đầu, năm cuối, thay đổi (điểm phần trăm)
  results/tables/topic_share_by_source.csv, source_chi2.csv    chủ đề có phụ thuộc nguồn báo không
  results/tables/topic_by_label.csv           chủ đề x nhãn nội dung của 300 bài (số bài), xem src/reference_labels.py
  results/figures/topic_share_by_quarter.png, topic_share_by_source.png, topic_by_label.png
"""
import numpy as np
import pandas as pd

from src.config import FIGURES, TABLES, load_config


def topic_share(M: np.ndarray, groups) -> pd.DataFrame:
    """Nhóm (quý, nguồn...) x chủ đề: tổng điểm thành viên, chuẩn hóa mỗi hàng tổng = 1."""
    S = pd.DataFrame(M).groupby(np.asarray(groups)).sum()
    return S.div(S.sum(axis=1), axis=0)


def source_chi2(primary: np.ndarray, sources: pd.Series) -> dict:
    """Kiểm định chi-bình phương: phân bố chủ đề chính có độc lập với nguồn báo không. Kèm Cramér's V."""
    from scipy.stats import chi2_contingency
    table = pd.crosstab(sources.values, primary)
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"chi2": round(float(chi2), 1), "dof": int(dof), "p_value": float(p), "cramers_v": round(float(v), 3),
            "n_docs": int(n)}


def heatmap(data: pd.DataFrame, path, cbar: str, title: str) -> None:
    """Bảng tỷ lệ (0..1) -> heatmap phần trăm."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * data.shape[1] + 4), 1.5 + 0.5 * len(data)))
    sns.heatmap(data * 100, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": cbar}, ax=ax)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.features import load_articles
    from src.labeling import load_membership, topic_names
    from src.reference_labels import load_reference, reference_scores

    df = load_articles()
    M = load_membership(cfg["labeling"]["final_model"], len(df))
    primary = M.argmax(1)
    labels = [f"{t}. {n}" for t, n in topic_names().items()]

    # Theo thời gian
    quarter = pd.PeriodIndex(df["month"], freq="M").asfreq("Q").astype(str)
    share_q = topic_share(M, quarter)
    share_q.columns = labels
    share_q.to_csv(TABLES / "topic_share_by_quarter.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.stackplot(share_q.index, share_q.T.values, labels=labels, colors=plt.get_cmap("tab20").colors, alpha=0.9)
    ax.set_xlim(share_q.index[0], share_q.index[-1])
    ax.set_ylim(0, 1)
    ax.set(ylabel="Tỷ trọng (tổng điểm thành viên)", title="Tỷ trọng chủ đề theo quý")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "topic_share_by_quarter.png", dpi=150)
    plt.close(fig)

    year = df["month"].str[:4].astype(int)
    y0, y1 = year.min(), year.max()
    trend = pd.DataFrame({"topic": labels, f"share_{y0}": M[year == y0].mean(0), f"share_{y1}": M[year == y1].mean(0)})
    trend["change_pp"] = (trend[f"share_{y1}"] - trend[f"share_{y0}"]) * 100
    trend = trend.sort_values("change_pp", ascending=False).round(4)
    trend.to_csv(TABLES / "topic_trend.csv", index=False, encoding="utf-8-sig")
    print(f"Thay đổi tỷ trọng {y0} -> {y1} (điểm phần trăm):")
    for r in trend.itertuples():
        print(f"   {r.change_pp:+6.1f}  {r.topic}")

    # Theo nguồn báo
    share_s = topic_share(M, df["source"])
    share_s.columns = [str(t) for t in range(len(labels))]
    share_s.to_csv(TABLES / "topic_share_by_source.csv", encoding="utf-8-sig")
    chi = source_chi2(primary, df["source"])
    pd.DataFrame([chi]).to_csv(TABLES / "source_chi2.csv", index=False, encoding="utf-8-sig")
    heatmap(share_s, FIGURES / "topic_share_by_source.png", "% bài của nguồn",
            f"Tỷ trọng chủ đề trong từng nguồn báo (χ² = {chi['chi2']}, p = {chi['p_value']:.2g}, "
            f"Cramér's V = {chi['cramers_v']}); tên chủ đề xem topics.csv")
    print(f"\nTheo nguồn: chi2 = {chi['chi2']}, p = {chi['p_value']:.2g}, Cramér's V = {chi['cramers_v']}")

    # Đối chiếu với 300 bài đã gán nhãn chủ đề
    ref, rows = load_reference(df["url"])
    s = reference_scores(ref["nhan"], primary[rows])
    by_label = pd.crosstab(pd.Series(primary[rows], name="topic"), ref["nhan"].values).rename_axis(columns=None)
    by_label = by_label[by_label.idxmax().sort_values(kind="stable").index]   # nhãn cùng chủ đề chính đứng cạnh nhau
    n_docs = by_label.sum(axis=1)
    by_label.index = [f"{labels[t]} ({n} bài)" for t, n in n_docs.items()]
    by_label.to_csv(TABLES / "topic_by_label.csv", encoding="utf-8-sig")   # số bài
    title = f"NMI = {s['nmi_300']:.3f}, ARI = {s['ari_300']:.3f}, AMI = {s['ami_300']:.3f}"
    heatmap(by_label.div(by_label.sum(axis=1), axis=0), FIGURES / "topic_by_label.png", "% bài của chủ đề",
            f"Chủ đề x nhãn nội dung ({len(ref)} bài đã gán nhãn, {title})")
    print(f"Đối chiếu {len(ref)} bài đã gán nhãn: {title}")


if __name__ == "__main__":
    run(load_config())
