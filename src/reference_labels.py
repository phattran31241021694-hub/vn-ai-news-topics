"""Chấm mọi mô hình theo 300 bài đã gán nhãn nội dung (compare_models tự gọi).

    python -m src.reference_labels

data/nhan_300_bai.csv: lấy ngẫu nhiên theo tỷ lệ từng báo, 15 nhãn trong configs/reference_labels.csv.
Claude gán lần đầu, không xem kết quả mô hình; thành viên nhóm kiểm tra và chốt.
Thêm cột nmi_300, ari_300, ami_300, n_docs_300 (số bài không bị coi là nhiễu) vào results/tables/comparison.csv.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

from src.config import DATA, MODELS, ROOT, TABLES
from src.features import load_articles

REFERENCE_CSV = DATA / "nhan_300_bai.csv"
LABELS_CSV = ROOT / "configs" / "reference_labels.csv"


def reference_scores(reference, labels) -> dict:
    """Độ khớp giữa nhãn tham chiếu và nhãn mô hình trên cùng các bài; bỏ điểm nhiễu (-1)."""
    reference, labels = np.asarray(reference), np.asarray(labels)
    ref, lab = reference[labels != -1], labels[labels != -1]
    return {"nmi_300": normalized_mutual_info_score(ref, lab), "ari_300": adjusted_rand_score(ref, lab),
            "ami_300": adjusted_mutual_info_score(ref, lab), "n_docs_300": len(ref)}


def label_file(representation: str, model: str):
    """labels_<biểu diễn>_<mô hình>.npy với mô hình phân cụm, labels_<mô hình>.npy với mô hình chủ đề."""
    path = MODELS / f"labels_{representation}_{model}.npy"
    return path if path.exists() else MODELS / f"labels_{model}.npy"


def load_reference(urls: pd.Series):
    """(bảng 300 bài, dòng của từng bài trong articles_clean). urls: cột url của articles_clean."""
    ref = pd.read_csv(REFERENCE_CSV, encoding="utf-8-sig")
    unknown = set(ref["nhan"]) - set(pd.read_csv(LABELS_CSV)["label"])
    if unknown:
        raise SystemExit(f"{REFERENCE_CSV.name}: nhãn không có trong {LABELS_CSV.name}: {unknown}")
    return ref, pd.Series(range(len(urls)), index=urls).loc[ref["url"]].to_numpy()


def main() -> None:
    ref, rows = load_reference(load_articles()["url"])
    path = TABLES / "comparison.csv"
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    scores = pd.DataFrame([reference_scores(ref["nhan"], np.load(label_file(r, m))[rows])
                           for r, m in zip(table["representation"], table["model"])]).round(4)
    table[scores.columns] = scores
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(table[["representation", "model", *scores.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
