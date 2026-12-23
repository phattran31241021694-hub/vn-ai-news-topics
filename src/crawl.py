"""Bước 0: cào bài báo về AI từ 3 nguồn: VnExpress, VTV, GenK. Người phụ trách: My.

Cài thư viện (một lần):
    pip install requests beautifulsoup4 lxml

Chạy (mất vài giờ):
    python -m src.crawl                   # cả 3 nguồn
    python -m src.crawl --source genk     # một nguồn: vnexpress | vtv | genk
    python -m src.crawl --limit 5         # chạy thử: mỗi nguồn tối đa 5 bài

Kết quả: data/articles_raw.csv (đổi bằng --out), mỗi dòng một bài, các cột:
    url, source, title, sapo, body, published_at, category, tags

Chạy lại lệnh thì bài đã có trong file được bỏ qua, chỉ thêm bài mới (bị ngắt giữa chừng cứ chạy lại).
Cào xong, file được nén thành data/articles_raw.csv.gz (bước tiền xử lý đọc file này) và xóa bản .csv.

Cách lấy link bài:
  - VnExpress: trang chủ đề "Trí tuệ nhân tạo" + trang "Tin theo ngày" (ARCHIVE) từng tháng từ DATE_FROM tới nay
    của các chuyên mục AI, Khoa học công nghệ, Số hóa, Khoa học
  - VTV, GenK: sitemap theo từng 5 ngày từ DATE_FROM tới nay
  Link lấy từ sitemap chỉ giữ khi đường dẫn có chữ liên quan AI (AI_SLUG_KEYWORDS).
Lọc sau khi tải bài:
  - mọi bài: phải đăng từ DATE_FROM trở đi và có nội dung
  - bài lấy từ sitemap: phải có từ khóa AI (AI_KEYWORDS) trong tiêu đề, sapo hoặc tag
  - bài lấy từ trang chủ đề/tag AI của tòa soạn: tin theo phân loại của tòa soạn, không lọc từ khóa
Link đã xét mà bị bỏ được ghi vào articles_skipped.txt để lần chạy sau không tải lại.
"""
import argparse
import csv
import gzip
import html as htmllib
import json
import re
import shutil
import time
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from pathlib import Path


# ---------------------------------------------------------------- cấu hình (sửa ở đây)

DATE_FROM = "2023-01-01"
SOURCES = ['vnexpress', 'vtv', 'genk']   # VnEconomy đã bỏ khỏi đồ án (12/2026)
DELAY_SECONDS = 1.0      # nghỉ giữa 2 lần tải trang, đừng để thấp hơn 1
MAX_LIST_PAGES = 200     # số trang danh sách tối đa (VnExpress)
# Bài được giữ nếu tiêu đề, sapo hoặc tag chứa một trong các từ này (khớp trọn từ; từ viết hoa ngắn
# như "AI", "LLM" phân biệt hoa thường để không nhầm với chữ "ai" trong tiếng Việt)
AI_KEYWORDS = ['AI', 'trí tuệ nhân tạo', 'ChatGPT', 'OpenAI', 'Gemini', 'Copilot', 'Claude', 'LLM', 'học máy', 'học sâu', 'machine learning', 'deep learning', 'chatbot', 'deepfake', 'mô hình ngôn ngữ', 'AI tạo sinh', 'generative', 'robot', 'Nvidia', 'DeepSeek']
# VTV, GenK: chỉ tải bài có đường dẫn chứa trọn một cụm dưới đây (so theo từng chữ nối bằng "-")
AI_SLUG_KEYWORDS = ['ai', 'tri-tue-nhan-tao', 'chatgpt', 'openai', 'gemini', 'copilot', 'claude', 'llm', 'hoc-may', 'hoc-sau', 'chatbot', 'deepfake', 'deepseek', 'nvidia', 'robot', 'mo-hinh-ngon-ngu']
OUT_CSV = Path(__file__).resolve().parents[1] / "data" / "articles_raw.csv"

FIELDS = ["url", "source", "title", "sapo", "body", "published_at", "category", "tags"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) student-nlp-project"}

VNE_ARTICLE = re.compile(r"^https://vnexpress\.net/[a-z0-9-]+-\d{7}\.html$")
# Trang danh sách bài AI do tòa soạn phân loại (mỗi báo có thể có nhiều trang)
LISTING = {
    "vnexpress": [
        {"pages": lambda n: "https://vnexpress.net/khoa-hoc-cong-nghe/ai" + ("" if n == 1 else f"-p{n}"),
         "article": VNE_ARTICLE},
        {"pages": lambda n: "https://vnexpress.net/topic/tri-tue-nhan-tao-23059" + ("" if n == 1 else f"-p{n}"),
         "article": VNE_ARTICLE},
    ],
}
# Sitemap: "5ngay" = mỗi file gồm 5 ngày (1-5, 6-10, ...); "ngay" = mỗi file một ngày
# (VnExpress: sitemap theo ngày chuyển hướng về trang chủ với trình cào (12/2026), nên dùng ARCHIVE bên dưới)
SITEMAP = {
    "vtv": ("5ngay", "https://vtv.vn/sitemaps/sitemaps-{y}-{m}-{d1}-{d2}.xml"),
    "genk": ("5ngay", "https://genk.vn/StaticSitemaps/sitemaps-{y}-{m}-{d1}-{d2}.xml"),
}
# Trang "Tin theo ngày" của VnExpress: danh sách bài của một chuyên mục trong khoảng ngày, có phân trang.
# Chuyên mục: 1006228 AI, 1006219 Khoa học công nghệ (mới, từ 2025), 1002592 Số hóa, 1001009 Khoa học (cũ).
ARCHIVE = {
    "vnexpress": {
        "categories": [1006228, 1006219, 1002592, 1001009],
        "url": "https://vnexpress.net/category/day/cateid/{c}/fromdate/{f}/todate/{t}/allcate/{c}/page/{p}",
        "article": VNE_ARTICLE,
    },
}
MAX_ARCHIVE_PAGES = 40
# Dừng một nguồn khi gặp chừng này bài có thân bài trùng (200 ký tự đầu) với bài đã giữ: gần như chắc chắn
# selector lấy nhầm một khối lặp lại (tin bên lề), không phải nội dung bài
MAX_DUPLICATE_BODIES = 3
# Vùng chứa nội dung bài: thử lần lượt, không thấy thì tự tìm khối có nhiều đoạn văn nhất
BODY_SELECTORS = {
    "vnexpress": ["article.fck_detail"],
    "vtv": ["div#entry-body", "div.detail-content", "div.ta-justify"],
    "genk": ["div.knc-content", "div.detail-content", "div[data-role='content']"],
}
SAPO_SELECTORS = ["p.description", "h2.detail__summary", "h2.sapo", "h2.knc-sapo", "div.sapo", "h2.detail-sapo"]


# ---------------------------------------------------------------- tải trang

session = requests.Session()
session.headers.update(HEADERS)


def fetch(url: str, delay: float, follow_redirects: bool = True) -> str | None:
    """Tải một trang, nghỉ `delay` giây trước mỗi lần tải. Lỗi thì thử lại 2 lần rồi bỏ qua.
    Trang chờ (meta refresh) hoặc 503 khi máy chủ quá tải: nghỉ lâu hơn rồi thử lại."""
    for attempt in range(3):
        time.sleep(delay * (attempt + 1))
        try:
            resp = session.get(url, timeout=20, allow_redirects=follow_redirects)
            if resp.status_code == 404 or (not follow_redirects and resp.is_redirect):
                return None
            if resp.status_code == 503:
                print(f"  máy chủ bận (503): {url}")
                time.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            resp.encoding = "utf-8"
            if len(resp.text) < 1000 and 'http-equiv="refresh"' in resp.text:
                time.sleep(3)          # trang chờ tạo cache, tải lại như trình duyệt
                continue
            return resp.text
        except requests.RequestException as e:
            print(f"  lỗi tải {url}: {e}")
    return None


# ---------------------------------------------------------------- lấy danh sách link

def links_from_listing(source: str, limit: int | None) -> list[str]:
    links = []
    for spec in LISTING[source]:
        print(f"  danh sách: {spec['pages'](1)}")
        links += [u for u in _one_listing(spec, limit) if u not in links]
    return links


def _one_listing(spec: dict, limit: int | None) -> list[str]:
    """Đi qua các trang của một danh sách. Link xuất hiện ở cả trang 1 và trang 2 là menu
    (chuyên mục), không phải bài, nên bị loại."""
    links, menu, first = [], set(), set()
    for n in range(1, MAX_LIST_PAGES + 1):
        html = fetch(spec["pages"](n), DELAY_SECONDS)
        if not html:
            break
        soup = BeautifulSoup(html, "lxml")
        found = [urljoin(spec["pages"](1), a["href"]).split("?")[0].split("#")[0] for a in soup.find_all("a", href=True)]
        page = {u for u in found if spec["article"].match(u)}
        if n == 1:
            first = page
        elif n == 2:
            menu = first & page
            links = [u for u in links if u not in menu]
        new = [u for u in dict.fromkeys(found) if u in page and u not in links and u not in menu]
        if not new:
            break
        links += new
        print(f"  trang {n}: +{len(new)} link (tổng {len(links)})")
        if limit and n >= 2 and len(links) >= limit * 3:   # luôn đọc tới trang 2 để nhận ra link menu
            break
    return links


def sitemap_windows(start: date, end: date):
    """Các đoạn 5 ngày (1-5, 6-10, ..., 26-cuối tháng) từ tháng của `start` tới `end`, mới nhất trước."""
    y, m = end.year, end.month
    while (y, m) >= (start.year, start.month):
        last = (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days
        for d1 in (26, 21, 16, 11, 6, 1):
            if date(y, m, d1) > end:
                continue
            yield y, m, d1, last if d1 == 26 else d1 + 4
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)


def slug_is_ai(url: str, slug_keywords: list[str]) -> bool:
    path = url.split("?")[0].split("#")[0].rstrip("/").rsplit("/", 1)[-1].lower()
    slug = "-" + re.sub(r"\.(htm|html|chn)$", "", path) + "-"
    return any(f"-{kw}-" in slug for kw in slug_keywords)


def sitemap_days(start: date, end: date):
    """Từng ngày từ `end` lùi về `start` (dạng (năm, tháng, ngày, ngày))."""
    d = end
    while d >= start:
        yield d.year, d.month, d.day, d.day
        d = date.fromordinal(d.toordinal() - 1)


def links_from_sitemap(source: str, limit: int | None) -> list[str]:
    kind, pattern = SITEMAP[source]
    start, today = date.fromisoformat(DATE_FROM), date.today()
    periods = sitemap_days(start, today) if kind == "ngay" else sitemap_windows(start, today)
    links, seen, empty_in_a_row = [], set(), 0
    for y, m, d1, d2 in periods:
        url = pattern.format(y=y, m=m, d1=d1, d2=d2)
        xml = fetch(url, DELAY_SECONDS)
        if not xml or "<loc>" not in xml:
            empty_in_a_row += 1
            print(f"  sitemap không đọc được: {url}")
            if empty_in_a_row >= 5:
                print(f"  => 5 sitemap liên tiếp không đọc được, bỏ qua sitemap của {source}")
                break
            continue
        empty_in_a_row = 0
        locs = [htmllib.unescape(u.strip()) for u in re.findall(
            r"<loc>\s*(?:<!\[CDATA\[)?\s*(.*?)\s*(?:\]\]>)?\s*</loc>", xml, flags=re.S)]
        new = [u for u in locs if slug_is_ai(u, AI_SLUG_KEYWORDS) and u not in seen]
        seen.update(new)
        links += new
        label = f"{y}-{m:02d}-{d1:02d}" if kind == "ngay" else f"{y}-{m:02d} ngày {d1}-{d2}"
        print(f"  sitemap {label}: {len(locs)} link, +{len(new)} link AI (tổng {len(links)})")
        if limit and len(links) >= limit * 3:
            break
    return links


def links_from_archive(source: str, limit: int | None) -> list[str]:
    """Trang 'Tin theo ngày': từng tháng (mới nhất trước) x từng chuyên mục x từng trang, tới khi hết bài mới.
    Chỉ giữ link có chữ liên quan AI trong đường dẫn, giống sitemap."""
    spec = ARCHIVE[source]
    vn = timezone(timedelta(hours=7))
    start, today = date.fromisoformat(DATE_FROM), date.today()
    links, seen = [], set()
    y, m = today.year, today.month
    while (y, m) >= (start.year, start.month):
        ny, nm = (y + (m == 12), m % 12 + 1)
        f = int(datetime(y, m, 1, tzinfo=vn).timestamp())
        t = int(datetime(ny, nm, 1, tzinfo=vn).timestamp()) - 1
        month_total, month_ai = 0, 0
        for c in spec["categories"]:
            for p in range(1, MAX_ARCHIVE_PAGES + 1):
                html = fetch(spec["url"].format(c=c, f=f, t=t, p=p), DELAY_SECONDS, follow_redirects=False)
                if not html:
                    break
                found = [u.split("?")[0].split("#")[0] for u in
                         re.findall(r'href="(https://vnexpress\.net/[^"]+)"', html)]
                page = [u for u in dict.fromkeys(found) if spec["article"].match(u)]
                fresh = [u for u in page if u not in seen]
                if not fresh:
                    break
                seen.update(fresh)
                ai = [u for u in fresh if slug_is_ai(u, AI_SLUG_KEYWORDS)]
                links += ai
                month_total += len(fresh)
                month_ai += len(ai)
        print(f"  lưu trữ {y}-{m:02d}: {month_total} link, +{month_ai} link AI (tổng {len(links)})")
        if limit and len(links) >= limit * 3:
            break
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return links


# ---------------------------------------------------------------- đọc một bài

def _meta(soup, *names):
    for n in names:
        tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n}) \
            or soup.find("meta", attrs={"itemprop": n})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return ""


def _json_ld(soup) -> dict:
    """Lấy khối JSON-LD kiểu NewsArticle/Article nếu trang có."""
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data])
        for item in items:
            if isinstance(item, dict) and "Article" in str(item.get("@type", "")):
                return item
    return {}


def _date_from_url(url: str) -> str:
    """VTV, GenK mã hóa ngày trong số cuối link: 20250411153208672 hoặc 100261122093920909 (26-11-22)."""
    m = re.search(r"-(\d{15,18})\.(?:htm|chn)$", url)
    if not m:
        return ""
    num = m.group(1)
    full = re.match(r"(20\d{2})(\d{2})(\d{2})", num)
    if full:
        y, mo, d = full.groups()
    else:
        y, mo, d = "20" + num[3:5], num[5:7], num[7:9]
    try:
        return date(int(y), int(mo), int(d)).isoformat()
    except ValueError:
        return ""


def _normalize_date(text: str) -> str:
    """Đưa các dạng ngày về YYYY-MM-DD."""
    if not text:
        return ""
    m = re.search(r"(20\d{2})-(\d{2})-(\d{2})", text)
    if m:
        return "-".join(m.groups())
    m = re.search(r"(\d{1,2})/(\d{1,2})/(20\d{2})", text)
    if m:
        d, mo, y = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    return ""


def _body_text(soup, source: str, ld_body: str = "") -> str:
    node = None
    for sel in BODY_SELECTORS.get(source, []):
        node = soup.select_one(sel)
        if node:
            break
    if node is None and len(ld_body) > 500:   # dự phòng 1: nội dung bài trong JSON-LD (articleBody)
        return "\n".join(p.strip() for p in re.split(r"\n+", ld_body) if len(p.strip()) > 30)
    if node is None:  # dự phòng 2: khối có nhiều chữ trong thẻ <p> nhất
        candidates = soup.find_all(["article", "div"])
        node = max(candidates, key=lambda c: sum(len(p.get_text()) for p in c.find_all("p", recursive=False)),
                   default=None)
    if node is None:
        return ""
    for bad in node.select("script, style, figure, figcaption, table, .VCSortableInPreviewMode, .box-tinlienquan"):
        bad.decompose()
    paras = [p.get_text(" ", strip=True) for p in node.find_all("p")]
    return "\n".join(p for p in paras if len(p) > 30)


def parse_article(html: str, url: str, source: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    ld = _json_ld(soup)
    h1 = soup.find("h1")
    title = (h1.get_text(" ", strip=True) if h1 else "") or ld.get("headline", "") or _meta(soup, "og:title")
    sapo_node = next((soup.select_one(s) for s in SAPO_SELECTORS if soup.select_one(s)), None)
    sapo = (sapo_node.get_text(" ", strip=True) if sapo_node else "") or ld.get("description", "") \
        or _meta(soup, "og:description", "description")
    published = _normalize_date(ld.get("datePublished", "") or _meta(
        soup, "article:published_time", "datePublished", "pubdate", "publishdate")) or _date_from_url(url)
    category = ld.get("articleSection", "") or _meta(soup, "article:section")
    if isinstance(category, list):
        category = category[0] if category else ""
    tags = ld.get("keywords", "") or _meta(soup, "news_keywords", "keywords")
    if isinstance(tags, list):
        tags = ", ".join(tags)
    tags = tags or ", ".join(t["content"] for t in soup.find_all("meta", attrs={"property": "article:tag"}))
    art = {"url": url, "source": source, "title": title, "sapo": sapo, "body": _body_text(soup, source, str(ld.get("articleBody", "") or "")),
           "published_at": published, "category": category, "tags": tags}
    return {k: _clean(v) if k not in ("url", "source") else v for k, v in art.items()}


def _clean(text) -> str:
    """Giải mã ký tự HTML bị mã hóa (kể cả mã hóa hai lần như &amp;#x111; -> đ), gộp khoảng trắng thừa."""
    text = str(text or "")
    for _ in range(3):
        decoded = htmllib.unescape(text)
        if decoded == text:
            break
        text = decoded
    return re.sub(r"[ \t\xa0]+", " ", text).strip()


# ---------------------------------------------------------------- lọc

def make_ai_filter(keywords: list[str]):
    """Khớp trọn từ. Từ viết hoa ngắn (AI, LLM) phân biệt hoa thường để không nhầm chữ 'ai' tiếng Việt."""
    strict = [k for k in keywords if k.isupper() and len(k) <= 4]
    loose = [k for k in keywords if k not in strict]
    pat_strict = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, strict)) + r")(?!\w)") if strict else None
    pat_loose = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, loose)) + r")(?!\w)", re.I) if loose else None

    def is_ai(article: dict) -> bool:
        text = " ".join([article["title"], article["sapo"], article["tags"]])
        return bool((pat_strict and pat_strict.search(text)) or (pat_loose and pat_loose.search(text)))
    return is_ai


# ---------------------------------------------------------------- lưu

def skipped_path() -> Path:
    return OUT_CSV.with_name("articles_skipped.txt")


def load_done_urls() -> set[str]:
    """Link đã giữ (trong CSV) và link đã bỏ (trong articles_skipped.txt): lần chạy sau không tải lại."""
    done = set()
    if OUT_CSV.exists():
        with open(OUT_CSV, encoding="utf-8-sig", newline="") as f:
            done |= {row["url"] for row in csv.DictReader(f)}
    if skipped_path().exists():
        done |= set(skipped_path().read_text(encoding="utf-8").split())
    return done


def mark_skipped(url: str) -> None:
    with open(skipped_path(), "a", encoding="utf-8") as f:
        f.write(url + "\n")


def append_row(article: dict) -> None:
    new_file = not OUT_CSV.exists()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(article)


# ---------------------------------------------------------------- chạy

def crawl_source(source: str, limit: int | None, done: set[str]) -> int:
    print(f"\n=== {source}: lấy danh sách link")
    trusted = links_from_listing(source, limit) if source in LISTING else []   # từ trang chủ đề/tag AI
    from_sitemap = links_from_sitemap(source, limit) if source in SITEMAP else []
    from_archive = links_from_archive(source, limit) if source in ARCHIVE else []
    links = list(dict.fromkeys(trusted + from_sitemap + from_archive))
    trusted = set(trusted)
    is_ai, kept = make_ai_filter(AI_KEYWORDS), 0
    body_heads, duplicates = {}, 0      # 200 ký tự đầu thân bài -> link, để phát hiện selector lấy nhầm khối lặp
    todo = [u for u in links if u not in done]
    print(f"=== {source}: {len(links)} link, {len(todo)} link chưa xét, bắt đầu tải bài")
    for i, url in enumerate(todo, 1):
        html = fetch(url, DELAY_SECONDS)
        if not html:
            continue
        art = parse_article(html, url, source)
        reason = ("không phải bài báo (không có ngày đăng)" if not art["published_at"] else
                  "thiếu nội dung" if not art["title"] or len(art["body"]) < 200 else
                  "trước DATE_FROM" if art["published_at"] < DATE_FROM else
                  "không về AI" if url not in trusted and not is_ai(art) else "")
        head = art["body"][:200]
        if not reason and head in body_heads:
            duplicates += 1
            print(f"  [{i}/{len(todo)}] CẢNH BÁO: thân bài trùng với {body_heads[head]} ({duplicates}/{MAX_DUPLICATE_BODIES})")
            if duplicates >= MAX_DUPLICATE_BODIES:
                print(f"=== {source}: DỪNG vì {duplicates} bài có thân bài trùng nhau, có thể selector "
                      f"BODY_SELECTORS['{source}'] đã sai. Kiểm tra HTML trước khi chạy lại.")
                break
            continue          # không đánh dấu đã xét, để lần chạy sau (đã sửa selector) tải lại
        done.add(url)
        if reason:
            mark_skipped(url)
            print(f"  [{i}/{len(todo)}] bỏ ({reason}): {url}")
            continue
        append_row(art)
        body_heads[head] = url
        kept += 1
        print(f"  [{i}/{len(todo)}] giữ {art['published_at']} | {art['title'][:70]}")
        if limit and kept >= limit:
            break
    print(f"=== {source}: giữ {kept} bài mới")
    return kept


def main() -> None:
    global OUT_CSV
    parser = argparse.ArgumentParser(description="Cào tin AI từ 3 báo vào articles_raw.csv")
    parser.add_argument("--source", default="all", help="vnexpress | vtv | genk | all")
    parser.add_argument("--limit", type=int, default=None, help="số bài tối đa mỗi nguồn (để chạy thử)")
    parser.add_argument("--out", default=None, help="đường dẫn file CSV kết quả")
    args = parser.parse_args()
    if args.out:
        OUT_CSV = Path(args.out)
    sources = SOURCES if args.source == "all" else [args.source]
    done = load_done_urls()
    total = sum(crawl_source(s, args.limit, done) for s in sources)
    print(f"\nXong: thêm {total} bài. File: {OUT_CSV}")
    with open(OUT_CSV, "rb") as f, gzip.open(OUT_CSV.with_name(OUT_CSV.name + ".gz"), "wb", compresslevel=9) as g:
        shutil.copyfileobj(f, g)   # bản nén để up lên GitHub (giới hạn 25 MB)
    OUT_CSV.unlink()


if __name__ == "__main__":
    main()
