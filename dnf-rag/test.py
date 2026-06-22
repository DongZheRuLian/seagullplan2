import os
import re
import json
import time
import hashlib
import argparse
from typing import Dict, List, Optional, Set, Tuple
from collections import deque
from datetime import datetime
from urllib.parse import urljoin, urlparse, urldefrag

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

try:
    import trafilatura
except ImportError:
    trafilatura = None


DEFAULT_SEED_URLS = [
    # 官网首页很多内容由 JS 渲染，直接请求首页时不一定能抽到正文/链接。
    # 因此默认加入若干官网栏目/活动/版本入口作为种子页，后续仍然只在 mdnf.qq.com 域名内爬取。
    "https://mdnf.qq.com/",
    "https://mdnf.qq.com/web202405/index.html",
    "https://mdnf.qq.com/act/a20240521match_m/index.html",
    "https://mdnf.qq.com/cp/a20240409supply/index.html",
    "https://mdnf.qq.com/cp/a20241122dnf/indexm.html",
]

DEFAULT_ALLOWED_DOMAINS = {
    "mdnf.qq.com",
}

DEFAULT_OUTPUT_DIR = "/Users/lianghaiyu/Desktop/大模型实习/GroundingDINO-main/dnf-rag/data-1"


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36 "
        "DNF-RAG-Crawler/0.1"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
}


def normalize_url(url: str) -> str:
    """
    统一 URL 格式：
    1. 去掉 #fragment
    2. 去掉末尾多余 /
    3. 保留 query，因为腾讯游戏官网可能用 query 区分文章
    """
    url, _ = urldefrag(url)
    url = url.strip()
    # 保留根路径的末尾斜杠，避免 https://mdnf.qq.com/ 被改成 https://mdnf.qq.com
    parsed = urlparse(url)
    if parsed.path not in {"", "/"} and url.endswith("/"):
        url = url[:-1]
    return url


def is_http_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def is_allowed_url(url: str, allowed_domains: Set[str]) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False

    host = parsed.netloc.lower()
    if host not in allowed_domains:
        return False

    # 跳过常见非正文资源
    lower_path = parsed.path.lower()
    blocked_exts = (
        ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg",
        ".css", ".js", ".ico", ".mp4", ".mp3", ".zip", ".rar",
        ".pdf", ".apk", ".ipa", ".dmg", ".exe"
    )
    if lower_path.endswith(blocked_exts):
        return False

    return True


def safe_filename(text: str, max_len: int = 80) -> str:
    text = re.sub(r"[\\/:*?\"<>|]+", "_", text)
    text = re.sub(r"\s+", "_", text).strip("_")
    return text[:max_len] if text else "untitled"


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def fetch_html(session: requests.Session, url: str, timeout: int = 15) -> Optional[str]:
    try:
        resp = session.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            return None

        # requests 通常能自动识别；如果识别失败，给个兜底
        if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding or "utf-8"

        return resp.text
    except requests.RequestException as e:
        print(f"[WARN] fetch failed: {url} | {e}")
        return None


def extract_links(html: str, base_url: str, allowed_domains: Set[str]) -> List[str]:
    soup = BeautifulSoup(html, "lxml")
    links = []

    # 1. 常规 <a href="..."> 链接
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href:
            continue

        full_url = urljoin(base_url, href)
        full_url = normalize_url(full_url)

        if is_allowed_url(full_url, allowed_domains):
            links.append(full_url)

    # 2. 腾讯游戏官网常把链接写在 JS 字符串或 data 字段里，这里额外从全文中提取 URL/相对路径
    raw_candidates = []

    # 绝对链接
    raw_candidates.extend(re.findall(r"https?://mdnf\.qq\.com/[^\s'\"<>\\]+", html))

    # 协议相对链接，例如 //mdnf.qq.com/web202405/index.html
    raw_candidates.extend(re.findall(r"//mdnf\.qq\.com/[^\s'\"<>\\]+", html))

    # 相对路径，例如 /web202405/index.html、/cp/xxx/index.html、/act/xxx/index.html
    raw_candidates.extend(re.findall(r"(?<![A-Za-z0-9_])/(?:web|cp|act|main|m|news)[^\s'\"<>\\]+?\.html", html))

    for candidate in raw_candidates:
        candidate = candidate.strip()
        if candidate.startswith("//"):
            candidate = "https:" + candidate
        full_url = urljoin(base_url, candidate)
        full_url = normalize_url(full_url)
        if is_allowed_url(full_url, allowed_domains):
            links.append(full_url)

    return list(dict.fromkeys(links))


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\xa0", " ")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return text


def extract_title(soup: BeautifulSoup) -> str:
    # 优先 h1
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return h1.get_text(strip=True)

    # 再 title
    if soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(strip=True)
        title = re.sub(r"[_\-|].*?(DNF|地下城与勇士|腾讯游戏).*?$", "", title).strip()
        return title or soup.title.get_text(strip=True)

    return "无标题"


def extract_publish_date(text: str) -> Optional[str]:
    """
    从正文里粗略抽取发布时间候选。
    适配：
    2026-05-22
    2026/05/22
    2026年5月22日
    """
    patterns = [
        r"(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})",
        r"(20\d{2})年\s*(\d{1,2})月\s*(\d{1,2})日",
    ]

    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            y, mo, d = m.groups()
            try:
                return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
            except ValueError:
                return None

    return None


def extract_main_text(html: str, url: str) -> Tuple[str, str, Optional[str]]:
    """
    返回 title, text, publish_date
    """
    soup = BeautifulSoup(html, "lxml")

    # 删除明显无关标签
    for tag in soup(["script", "style", "noscript", "iframe", "canvas"]):
        tag.decompose()

    title = extract_title(soup)

    text = ""

    # trafilatura 对正文抽取更好
    if trafilatura is not None:
        try:
            extracted = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                favor_precision=True,
            )
            if extracted:
                text = extracted
        except Exception:
            text = ""

    # fallback：用 soup 全文
    if not text:
        # 尝试优先抽 article/main/content 区域
        candidates = []

        for selector in [
            "article",
            "main",
            ".article",
            ".content",
            ".news-detail",
            ".detail",
            ".main",
            "#content",
            "#article",
        ]:
            for node in soup.select(selector):
                t = node.get_text("\n", strip=True)
                if len(t) > 100:
                    candidates.append(t)

        if candidates:
            text = max(candidates, key=len)
        else:
            text = soup.get_text("\n", strip=True)

    text = clean_text(text)
    publish_date = extract_publish_date(text)

    return title, text, publish_date


def is_useful_page(title: str, text: str, min_chars: int = 200) -> bool:
    """
    粗筛：太短或明显非内容页不入库。
    注意：官网首页/活动页可能正文较短或主要依赖图片/JS，正文抽取不到时会被跳过，
    但链接发现仍然会继续把站内候选 URL 加入队列。
    """
    if not text or len(text) < min_chars:
        return False

    bad_keywords = [
        "404",
        "页面不存在",
        "请开启JavaScript",
        "您访问的页面不存在",
    ]
    combined = f"{title}\n{text}"
    if any(k in combined for k in bad_keywords):
        return False

    # DNF 手游相关性粗筛
    related_keywords = [
        "地下城与勇士",
        "DNF",
        "勇士",
        "阿拉德",
        "起源",
        "手游",
        "版本",
        "活动",
        "公告",
        "维护",
        "副本",
        "职业",
        "装备",
        "深渊",
        "团本",
        "罗特斯",
    ]
    if not any(k.lower() in combined.lower() for k in related_keywords):
        return False

    return True


def classify_topic(title: str, text: str) -> List[str]:
    combined = f"{title}\n{text}"
    topics = []

    topic_keywords = {
        "版本公告": ["版本", "更新", "维护", "公告", "停机", "不停机"],
        "活动": ["活动", "奖励", "兑换", "签到", "福利", "领取"],
        "职业": ["职业", "转职", "觉醒", "二觉", "技能", "平衡"],
        "装备": ["装备", "史诗", "升星", "强化", "附魔", "武器", "防具", "首饰"],
        "副本": ["副本", "地下城", "深渊", "灾难", "周常"],
        "团本": ["团本", "攻坚", "罗特斯", "安徒恩", "团队模式"],
        "新手回归": ["新手", "萌新", "回归", "成长", "升级", "追赶"],
        "材料": ["材料", "金币", "门票", "疲劳", "道具"],
    }

    for topic, kws in topic_keywords.items():
        if any(k in combined for k in kws):
            topics.append(topic)

    return topics or ["其他"]


def build_doc_record(url: str, title: str, text: str, publish_date: Optional[str]) -> Dict:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    topics = classify_topic(title, text)

    content_hash = sha1_text(text)
    url_hash = sha1_text(url)

    return {
        "doc_id": f"mdnf_{url_hash[:12]}",
        "content_hash": content_hash,
        "url": url,
        "title": title,
        "source_name": "DNF手游官网",
        "source_type": "official",
        "trust_level": "S",
        "publish_date": publish_date,
        "crawl_time": now,
        "game_version": None,
        "valid_from": publish_date,
        "valid_until": None,
        "topic": topics,
        "text": text,
    }


def save_record(record: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    md_dir = os.path.join(output_dir, "markdown")
    os.makedirs(md_dir, exist_ok=True)

    jsonl_path = os.path.join(output_dir, "mdnf_official_docs.jsonl")

    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    filename = f"{record['doc_id']}_{safe_filename(record['title'])}.md"
    md_path = os.path.join(md_dir, filename)

    metadata = {
        k: v for k, v in record.items()
        if k not in {"text"}
    }

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("---\n")
        for k, v in metadata.items():
            f.write(f"{k}: {json.dumps(v, ensure_ascii=False)}\n")
        f.write("---\n\n")
        f.write(f"# {record['title']}\n\n")
        f.write(record["text"])


def crawl(
    seed_urls: List[str],
    allowed_domains: Set[str],
    output_dir: str,
    max_pages: int = 200,
    sleep_sec: float = 1.0,
    min_chars: int = 200,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    visited_path = os.path.join(output_dir, "visited_urls.txt")
    failed_path = os.path.join(output_dir, "failed_urls.txt")
    index_path = os.path.join(output_dir, "crawl_index.json")

    visited = set()
    content_hashes = set()

    # 断点续爬：如果你想从头重爬，删除 output_dir 下的 visited_urls.txt 即可。
    if os.path.exists(visited_path):
        with open(visited_path, "r", encoding="utf-8") as f:
            visited = {line.strip() for line in f if line.strip()}

    queue = deque()
    for u in seed_urls:
        u = normalize_url(u)
        if is_allowed_url(u, allowed_domains):
            queue.append(u)

    saved_count = 0
    crawled_count = 0
    failed_count = 0

    session = requests.Session()

    pbar = tqdm(total=max_pages, desc="Crawling")

    while queue and crawled_count < max_pages:
        url = queue.popleft()
        url = normalize_url(url)

        if url in visited:
            continue

        visited.add(url)
        crawled_count += 1
        pbar.update(1)

        html = fetch_html(session, url)

        with open(visited_path, "a", encoding="utf-8") as f:
            f.write(url + "\n")

        if not html:
            failed_count += 1
            with open(failed_path, "a", encoding="utf-8") as f:
                f.write(url + "\n")
            time.sleep(sleep_sec)
            continue

        # 先抽链接，保证站内继续扩展。即使当前页面正文被跳过，也能继续发现后续 URL。
        links = extract_links(html, url, allowed_domains)
        print(f"[LINKS] found {len(links)} links from {url}")
        for link in links:
            if link not in visited and link not in queue:
                queue.append(link)

        title, text, publish_date = extract_main_text(html, url)

        if is_useful_page(title, text, min_chars=min_chars):
            record = build_doc_record(url, title, text, publish_date)

            if record["content_hash"] not in content_hashes:
                content_hashes.add(record["content_hash"])
                save_record(record, output_dir)
                saved_count += 1
                print(f"[SAVE] {record['title']} | {url}")
            else:
                print(f"[DUP] {title} | {url}")
        else:
            print(f"[SKIP] {title} | {url}")

        time.sleep(sleep_sec)

    pbar.close()

    index = {
        "seed_urls": seed_urls,
        "allowed_domains": list(allowed_domains),
        "output_dir": output_dir,
        "max_pages": max_pages,
        "crawled_count": crawled_count,
        "saved_count": saved_count,
        "failed_count": failed_count,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print("\n========== DONE ==========")
    print(f"Crawled pages: {crawled_count}")
    print(f"Saved docs:    {saved_count}")
    print(f"Failed pages:  {failed_count}")
    print(f"Output dir:    {output_dir}")
    print("==========================\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="保存目录",
    )
    parser.add_argument(
        "--max_pages",
        type=int,
        default=200,
        help="最多爬取页面数",
    )
    parser.add_argument(
        "--sleep_sec",
        type=float,
        default=1.0,
        help="请求间隔，建议不要太小",
    )
    parser.add_argument(
        "--min_chars",
        type=int,
        default=200,
        help="正文最小长度，低于该长度不保存",
    )
    parser.add_argument(
        "--seed_url",
        action="append",
        default=None,
        help="种子 URL，可传多个",
    )
    args = parser.parse_args()

    seed_urls = args.seed_url if args.seed_url else DEFAULT_SEED_URLS

    crawl(
        seed_urls=seed_urls,
        allowed_domains=DEFAULT_ALLOWED_DOMAINS,
        output_dir=args.output_dir,
        max_pages=args.max_pages,
        sleep_sec=args.sleep_sec,
        min_chars=args.min_chars,
    )


if __name__ == "__main__":
    main()