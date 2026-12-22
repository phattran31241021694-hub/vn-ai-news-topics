"""Tính C_v, NPMI khi mọi mô hình cùng lấy từ khóa bằng c-TF-IDF (compare_models tự gọi).

    python -m src.coherence_ctfidf

Thêm cột c_v_ctfidf, c_npmi_ctfidf vào results/tables/comparison.csv, tính trên nhãn đã lưu (seed gốc).
"""
import numpy as np
import pandas as pd

from src.config import TABLES
from src.evaluate import CoherenceScorer, CTfidf
from src.features import load_articles
from src.reference_labels import label_file


def main() -> None:
    texts = load_articles()["text_clean"].tolist()
    ctfidf, scorer = CTfidf(texts), CoherenceScorer([t.split() for t in texts])
    path = TABLES / "comparison.csv"
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rows = []
    for rep, model in zip(table["representation"], table["model"]):
        words = [[w for w, _ in ws] for ws in ctfidf.top_words(np.load(label_file(rep, model))).values()]
        rows.append({f"{k}_ctfidf": round(v, 4) for k, v in scorer.both(words).items()})
    scores = pd.DataFrame(rows)
    table[scores.columns] = scores
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(table[["representation", "model", "c_v_mean", *scores.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
