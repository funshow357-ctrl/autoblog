import os, csv, json, re, time, urllib.parse
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
WP = os.environ["WP_URL"].rstrip("/")
AUTH = (os.environ["WP_USER"], os.environ["WP_APP_PASSWORD"])
POST_STATUS = os.getenv("POST_STATUS", "publish")
MAX_PER_RUN = int(os.getenv("MAX_PER_RUN", "3"))
MIN_WORDS = int(os.getenv("MIN_WORDS", "1200"))
CSV_FILE = "keywords.csv"
FIELDS = ["main_keyword", "secondary_keywords", "status", "post_url"]
UA = {"User-Agent": "Mozilla/5.0"}


def parse_json(t):
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    return json.loads(re.search(r"\{.*\}", t, re.S).group(0))


def _openai_style(name, url, key, model):
    def fn(prompt, json_out):
        r = requests.post(url, headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": [{"role": "user", "content": prompt}]},
                          timeout=(15, 300))
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    return name, fn


def _gemini_call(prompt, json_out):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    if json_out:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    r = requests.post(url, params={"key": GEMINI_KEY}, json=body, timeout=(15, 300))
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


PROVIDERS = []
if os.getenv("GROQ_API_KEY"):
    PROVIDERS.append(_openai_style("groq", "https://api.groq.com/openai/v1/chat/completions",
                     os.environ["GROQ_API_KEY"], os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")))
if GEMINI_KEY:
    PROVIDERS.append(("gemini", _gemini_call))
if os.getenv("OPENROUTER_API_KEY"):
    PROVIDERS.append(_openai_style("openrouter", "https://openrouter.ai/api/v1/chat/completions",
                     os.environ["OPENROUTER_API_KEY"],
                     os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")))


def gemini(prompt, json_out=False):
    if json_out:
        prompt += "\n\nChỉ trả về JSON thuần, không giải thích, không bọc ```."
    for round_ in range(3):
        for name, fn in PROVIDERS:
            try:
                out = fn(prompt, json_out)
                time.sleep(3)
                return out
            except Exception as e:
                print(f"{name} lỗi, chuyển nhà cung cấp khác: {e}")
        time.sleep(30 * (round_ + 1))
    raise RuntimeError("Tất cả nhà cung cấp AI đều lỗi hoặc hết hạn mức")


# ---------- 1. Nghiên cứu SERP ----------
def research(kw):
    out = []
    try:
        results = list(DDGS().text(kw, region="vn-vi", max_results=8))
    except Exception as e:
        print("SERP lỗi, bỏ qua:", e)
        return out
    for res in results[:5]:
        try:
            html = requests.get(res["href"], headers=UA, timeout=10).text
            soup = BeautifulSoup(html, "html.parser")
            heads = [h.get_text(" ", strip=True) for h in soup.find_all(["h2", "h3"])][:25]
            out.append({"title": res["title"], "headings": heads})
        except Exception:
            continue
    return out


# ---------- 2. Outline ----------
def make_outline(kw, secs, serp):
    prompt = f"""Bạn là chuyên gia SEO tiếng Việt. Lập outline bài blog cho từ khóa chính "{kw}".
Từ khóa phụ: {secs}.
Dữ liệu top Google (tiêu đề và heading của đối thủ):
{json.dumps(serp, ensure_ascii=False)[:6000]}

Yêu cầu: xác định search intent, outline bao quát hơn đối thủ, 6-8 mục H2, có mục FAQ,
phân bổ từ khóa phụ vào các H2. Trả về JSON đúng dạng:
{{"title": "...(<=60 ký tự, chứa từ khóa chính)", "slug": "khong-dau-gach-noi",
"meta_description": "...(<=155 ký tự)", "intent": "...",
"sections": [{{"h2": "...", "points": ["ý cần viết", "..."], "keywords": ["..."]}}]}}"""
    return parse_json(gemini(prompt, json_out=True))


# ---------- 3. Viết bài từng phần ----------
RULES = """Quy tắc: viết tiếng Việt tự nhiên, giọng gần gũi như người thật. TUYỆT ĐỐI không bịa số liệu,
tên riêng, nghiên cứu hay nguồn; nếu không chắc thì nói chung chung. Không dùng câu sáo rỗng
("trong thời đại ngày nay", "không thể phủ nhận"). Chỉ trả về HTML thuần gồm <p>, <ul>, <li>, <h3>,
<strong>. Không dùng <h2>, không markdown, không bọc ```."""


def clean_html(t):
    return re.sub(r"^```(?:html)?|```$", "", t.strip(), flags=re.M).strip()


def write_intro(o, kw):
    return clean_html(gemini(f"""Viết đoạn mở đầu 100-150 từ cho bài "{o['title']}" (từ khóa chính "{kw}",
search intent: {o['intent']}). Nêu ngay vấn đề người đọc quan tâm và bài sẽ giúp gì. {RULES}"""))


def write_section(o, sec, kw, done):
    return clean_html(gemini(f"""Bài: "{o['title']}". Viết nội dung cho mục "{sec['h2']}" (200-350 từ).
Các ý cần có: {sec['points']}. Từ khóa nên lồng tự nhiên: {sec['keywords']}.
Các mục đã viết (tránh lặp ý): {done}. {RULES}"""))


# ---------- 4. Ảnh ----------
def make_image(desc):
    p = gemini(f"Viết 1 prompt tiếng Anh ngắn (tối đa 30 từ) tạo ảnh minh họa chân thực, không chữ, cho: {desc}")
    url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(p.strip())
           + "?width=1280&height=720&nologo=true")
    for i in range(3):
        try:
            r = requests.get(url, timeout=120)
            if r.ok and r.headers.get("content-type", "").startswith("image"):
                return r.content
        except Exception:
            pass
        time.sleep(10)
    return None


def upload_image(data, slug, alt):
    r = requests.post(f"{WP}/wp-json/wp/v2/media", auth=AUTH, data=data, timeout=120,
                      headers={"Content-Disposition": f'attachment; filename="{slug}.jpg"',
                               "Content-Type": "image/jpeg"})
    r.raise_for_status()
    j = r.json()
    requests.post(f"{WP}/wp-json/wp/v2/media/{j['id']}", auth=AUTH,
                  json={"alt_text": alt, "title": alt}, timeout=60)
    return j["id"], j["source_url"]


# ---------- 5. Kiểm tra chất lượng tự động ----------
def qa(html, kw):
    text = BeautifulSoup(html, "html.parser").get_text(" ")
    words = len(text.split())
    problems = []
    if words < MIN_WORDS:
        problems.append(f"thiếu từ ({words}/{MIN_WORDS})")
    if kw.lower() not in text.lower():
        problems.append("thiếu từ khóa chính")
    if re.search(r"lorem ipsum|mô hình ngôn ngữ|as an ai|\[(chèn|insert)", text, re.I):
        problems.append("có chữ thừa của AI")
    return problems


# ---------- 6. Đăng bài ----------
def build_and_publish(kw, secs):
    serp = research(kw)
    o = make_outline(kw, secs, serp)
    parts, done = [write_intro(o, kw)], []
    first_img_id = None
    for i, sec in enumerate(o["sections"]):
        body = write_section(o, sec, kw, done)
        done.append(sec["h2"])
        block = f"<h2>{sec['h2']}</h2>\n{body}"
        if i in (1, 3, 5):  # chèn ảnh sau vài mục
            img = make_image(sec["h2"])
            if img:
                _, src = upload_image(img, f"{o['slug']}-{i}", f"{sec['h2']} - {kw}")
                block += f'\n<figure><img src="{src}" alt="{sec["h2"]} - {kw}"/></figure>'
        parts.append(block)
    html = "\n".join(parts)

    problems = qa(html, kw)
    if problems:
        raise ValueError("QA không đạt: " + ", ".join(problems))

    hero = make_image(o["title"])
    if hero:
        first_img_id, _ = upload_image(hero, o["slug"], f"{o['title']}")
    payload = {"title": o["title"], "slug": o["slug"], "content": html,
               "excerpt": o["meta_description"], "status": POST_STATUS}
    if first_img_id:
        payload["featured_media"] = first_img_id
    r = requests.post(f"{WP}/wp-json/wp/v2/posts", auth=AUTH, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["link"]


# ---------- Vòng chạy chính ----------
def main():
    with open(CSV_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    count = 0
    for row in rows:
        if count >= MAX_PER_RUN:
            break
        if row["status"].strip().lower() != "pending":
            continue
        kw, secs = row["main_keyword"], row["secondary_keywords"].replace("|", ", ")
        print("Đang xử lý:", kw)
        for attempt in (1, 2):  # tự viết lại 1 lần nếu không qua QA
            try:
                row["post_url"] = build_and_publish(kw, secs)
                row["status"] = "done"
                break
            except Exception as e:
                print(f"Lần {attempt} lỗi:", e)
                row["status"] = "failed: " + str(e)[:120]
        count += 1
        with open(CSV_FILE, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
