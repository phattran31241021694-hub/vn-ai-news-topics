"""Tiền xử lý. Người phụ trách: My.

Chạy:   python -m src.preprocess
Đầu vào: data/articles_raw.csv.gz
Đầu ra:  data/articles_clean.csv.gz   (mọi bước sau đọc file này)
         results/tables/preprocess_steps.csv   (số bài còn lại sau từng bước, dùng cho báo cáo)

Các bước:
  1. Làm sạch từng đoạn: giải mã HTML, chuẩn hóa Unicode NFC và dấu thanh (hoà -> hòa),
     bỏ tiền tố nguồn ("VTV.vn - ", "(Tổ Quốc) - "), dòng chữ ký tác giả, chú thích ảnh, bản quyền.
  2. Bỏ đoạn lặp: đoạn văn xuất hiện nguyên văn ở >= boilerplate_min_docs bài là rác của trang.
  3. Ghép text = tiêu đề + sapo + nội dung; bỏ bài quá ngắn (< min_words chữ).
  4. Bỏ trùng: trùng tiêu đề, rồi gần trùng (cosine TF-IDF > near_duplicate_cosine), giữ bài đăng sớm hơn.
  5. Tách từ tiếng Việt (underthesea), chữ thường, bỏ số/dấu câu/stopword -> cột text_clean.

Cột thêm vào file kết quả:
  text        văn bản sạch, giữ nguyên dấu câu, viết hoa (dùng cho SBERT, hiển thị, Gemini)
  text_clean  đã tách từ (nối bằng "_"), chữ thường, bỏ stopword; các từ cách nhau bằng dấu cách
              (dùng cho TF-IDF, Doc2Vec, LDA...). Danh sách từ = text_clean.split()
  n_words     số từ của text_clean
  month       tháng đăng, dạng 2025-03 (cho phân tích theo thời gian)
"""
import html
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CLEAN_CSV, RAW_CSV, ROOT, TABLES, load_config

STOPWORDS_FILE = ROOT / "configs" / "vietnamese_stopwords.txt"

SOURCE_PREFIX = re.compile(r"^\s*(?:\([^)]{2,30}\)|[\w.]+\.(?:vn|net|com))\s*[-–—]\s+")
JUNK_LINE = re.compile(
    r"^(?:ảnh|nguồn|video|clip|đồ họa|infographic)\s*:|"           # chú thích ảnh / nguồn
    r"tổng hợp\s*$|"                                                 # "Thu Thảo - Nguyễn Thanh tổng hợp"
    r"^(?:theo|nguồn)\s+[\w .,/-]{1,40}$|"                           # "Theo Reuters"
    r"bản quyền thuộc về|mọi tin bài đăng lại|liên kết ra ngoài sẽ được mở",
    re.IGNORECASE,
)
# Cụm thuật ngữ underthesea tách rời, ghép lại thành một từ (so trên chữ thường, trước khi bỏ stopword)
COMPOUNDS = {
    ("trí_tuệ", "nhân_tạo"): "trí_tuệ_nhân_tạo",
    ("mô_hình", "ngôn_ngữ", "lớn"): "mô_hình_ngôn_ngữ_lớn",
    ("học", "máy"): "học_máy",
    ("máy", "học"): "học_máy",
    ("học", "sâu"): "học_sâu",
    ("tạo", "sinh"): "tạo_sinh",
    ("dữ_liệu", "lớn"): "dữ_liệu_lớn",
}
TOKEN_OK = re.compile(r"^[a-zà-ỹđ][a-zà-ỹđ0-9_+#.-]*$")


# ---------------------------------------------------------------- bước 1: làm sạch

def normalize_unicode(text: str) -> str:
    """Giải mã HTML, NFC, chuẩn dấu thanh kiểu mới (hoà -> hòa, thuỷ -> thủy)."""
    from underthesea import text_normalize
    text = html.unescape(html.unescape(str(text)))
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text_normalize(text))
    return re.sub(r" ([,.;:!?%)\]])", r"\1", text).replace("( ", "(").strip()


def clean_paragraph(par: str) -> str:
    par = par.strip()
    if not par or JUNK_LINE.search(par):
        return ""
    return par


def clean_sapo(sapo: str) -> str:
    return SOURCE_PREFIX.sub("", sapo.strip(), count=1)


# ---------------------------------------------------------------- bước 5: tách từ

_STOP: set[str] = set()   # nạp một lần mỗi tiến trình bằng _load_stopwords()


def _load_stopwords() -> None:
    global _STOP
    _STOP = set(STOPWORDS_FILE.read_text(encoding="utf-8").split())


def segment(text: str) -> str:
    """Tách từ, chữ thường, bỏ số/dấu câu/stopword.
    Từ viết tắt in hoa (AI, GPU, LLM) được giữ dù trùng stopword ("ai" = ai/who)."""
    from underthesea import word_tokenize
    toks = word_tokenize(text, format="text").split()
    joined, i = [], 0
    while i < len(toks):
        for k in (3, 2):
            key = tuple(t.lower() for t in toks[i:i + k])
            if key in COMPOUNDS:
                joined.append(COMPOUNDS[key])
                i += k
                break
        else:
            joined.append(toks[i])
            i += 1
    out = []
    for tok in joined:
        acronym = tok.isupper() and len(tok) >= 2 and tok.isalpha()
        low = tok.lower()
        if not TOKEN_OK.match(low) or low.replace("_", "").isdigit():
            continue
        if low in _STOP and not acronym:
            continue
        if len(low) < 2 and not acronym:
            continue
        out.append(low)
    return " ".join(out)


def clean_one(text: str) -> str:
    """Làm sạch + tách từ MỘT văn bản theo đúng các bước trên (dùng cho app khi dự đoán bài mới)."""
    if not _STOP:
        _load_stopwords()
    pars = [clean_paragraph(normalize_unicode(p)) for p in str(text).split("\n")]
    return segment("\n".join(p for p in pars if p))


# ---------------------------------------------------------------- chạy

def near_duplicates(texts: list[str], threshold: float, chunk: int = 2000) -> set[int]:
    """Vị trí các bài gần trùng một bài đứng TRƯỚC nó (texts đã sắp theo ngày đăng tăng dần)."""
    X = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True).fit_transform(texts)
    drop = set()
    for start in range(0, X.shape[0], chunk):
        sims = (X[start:start + chunk] @ X.T).tocoo()
        for i, j, v in zip(sims.row + start, sims.col, sims.data):
            if j < i and v > threshold and j not in drop:
                drop.add(i)
    return drop


def run() -> None:
    cfg = load_config()["preprocess"]
    df = pd.read_csv(RAW_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    steps = [("Dữ liệu thô", len(df))]
    print(f"Đọc {len(df)} bài từ {RAW_CSV}")

    # bước 1: làm sạch từng trường
    for col in ["title", "sapo", "category", "tags"]:
        df[col] = df[col].map(normalize_unicode)
    df["sapo"] = df["sapo"].map(clean_sapo)
    paragraphs = df["body"].map(lambda b: [clean_paragraph(normalize_unicode(p)) for p in str(b).split("\n")])

    # bước 2: bỏ đoạn lặp ở nhiều bài
    counts = Counter(p for pars in paragraphs for p in set(pars) if p)
    boiler = {p for p, c in counts.items() if c >= cfg["boilerplate_min_docs"]}
    print(f"Đoạn lặp ở >= {cfg['boilerplate_min_docs']} bài (bị bỏ): {len(boiler)}")
    df["body"] = paragraphs.map(lambda pars: "\n".join(p for p in pars if p and p not in boiler))
    # sapo thường được lặp lại ở đoạn đầu nội dung: bỏ đoạn đầu nếu trùng sapo
    df["body"] = [b.split("\n", 1)[1] if s and b.startswith(s) and "\n" in b else b
                  for b, s in zip(df["body"], df["sapo"])]

    # bước 3: ghép văn bản, lọc độ dài
    df["text"] = (df["title"] + ". " + df["sapo"] + "\n" + df["body"]).str.strip()
    df = df[df["text"].str.split().str.len() >= cfg["min_words"]].copy()
    steps.append((f"Bỏ bài dưới {cfg['min_words']} chữ", len(df)))

    # bước 4: bỏ trùng
    df = df.sort_values(["published_at", "url"]).reset_index(drop=True)
    df = df[~df["title"].str.lower().duplicated()].reset_index(drop=True)
    steps.append(("Bỏ trùng tiêu đề", len(df)))

    # bước 5: tách từ (song song)
    print(f"Tách từ {len(df)} bài bằng underthesea ({cfg['n_jobs']} tiến trình)...")
    with Pool(cfg["n_jobs"], initializer=_load_stopwords) as pool:
        df["text_clean"] = pool.map(segment, df["text"].tolist(), chunksize=50)

    drop = near_duplicates(df["text_clean"].tolist(), cfg["near_duplicate_cosine"])
    df = df.drop(index=list(drop)).reset_index(drop=True)
    steps.append((f"Bỏ gần trùng (cosine > {cfg['near_duplicate_cosine']})", len(df)))

    df["n_words"] = df["text_clean"].str.split().str.len()
    df["month"] = df["published_at"].str[:7]
    cols = ["url", "source", "title", "sapo", "published_at", "month", "category", "tags",
            "text", "text_clean", "n_words"]
    df[cols].to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")

    TABLES.mkdir(parents=True, exist_ok=True)
    stats = pd.DataFrame(steps, columns=["buoc", "so_bai_con_lai"])
    stats.to_csv(TABLES / "preprocess_steps.csv", index=False, encoding="utf-8-sig")
    print("\n" + stats.to_string(index=False))
    print("\nTheo nguồn:\n" + df.groupby("source")["n_words"].describe()[["count", "mean", "50%", "min", "max"]]
          .round(0).to_string())
    print(f"\nĐã lưu {CLEAN_CSV}")


if __name__ == "__main__":
    run()
