"""
مساعد المعرفة — واجهة محادثة بستايل ChatGPT تربط Python مع n8n:
  • أسئلة المستندات (RAG) مع المصادر
  • توليد وتعديل الصور (Nano Banana)

التشغيل:
    pip install -r requirements.txt
    streamlit run app.py
"""
import base64
import html
import io
import mimetypes
import os
import re
import time
import uuid
from urllib.parse import unquote

import requests
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ───────────────────────── الإعدادات ─────────────────────────
def cfg(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


APP_NAME = cfg("APP_NAME", "مساعد المعرفة")
APP_TAGLINE = cfg("APP_TAGLINE", "اسأل مستنداتك، أو خلّي نانو بنانا يرسم فكرتك")
N8N_WEBHOOK_URL = cfg("N8N_WEBHOOK_URL")
N8N_AUTH_HEADER = cfg("N8N_AUTH_HEADER", "X-API-Key")
N8N_AUTH_VALUE = cfg("N8N_AUTH_VALUE")
TIMEOUT = int(cfg("N8N_TIMEOUT", "180"))

st.set_page_config(page_title=APP_NAME, page_icon="✨", layout="centered", initial_sidebar_state="collapsed")

MODES = {"rag": "📄 المستندات", "quiz": "📝 اختبار", "image": "🍌 Nano Banana", "video": "🎬 فيديو"}
QUIZ_COUNTS = [5, 10, 15, 20]
RATIOS = ["1:1", "9:16", "16:9", "3:4", "4:3"]
VIDEO_RATIOS = ["16:9", "9:16"]
VIDEO_MAX_WAIT = int(cfg("VIDEO_MAX_WAIT", "600"))  # أقصى انتظار للفيديو بالثواني
VIDEO_POLL_EVERY = 8
SUGGESTIONS = {
    "rag": [
        ("لخّص لي", "لخّص لي أهم النقاط بآخر تقرير"),
        ("شروط الإلغاء", "شنو مذكور بالعقد عن شروط الإلغاء؟"),
        ("الأرقام المهمة", "طلّع الأرقام والتواريخ الأساسية من الملفات"),
        ("قارن", "قارن بين السياسة القديمة والجديدة"),
    ],
    "image": [
        ("شعار", "شعار عصري لمقهى اسمه «بُن» بألوان دافئة وبسيطة"),
        ("تصوير واقعي", "شارع المتنبي ببغداد وقت الغروب، تصوير سينمائي"),
        ("إعلان", "ملصق إعلاني لخصم 30% على العطور بخلفية فاخرة"),
        ("رسم ثلاثي الأبعاد", "طفل يقرأ كتاب وهو يطفو بالفضاء، أسلوب ثلاثي الأبعاد"),
    ],
    "quiz": [
        ("اختبار سريع", "سوّيلي اختبار عن أهم المفاهيم بالمستندات"),
        ("فصل محدد", "اختبار عن الفصل الأول"),
        ("تعريفات", "أسئلة عن التعريفات والمصطلحات الأساسية"),
        ("تواريخ وأرقام", "أسئلة عن التواريخ والأرقام المهمة بالملفات"),
    ],
    "video": [
        ("إعلان قصير", "كوب قهوة يتصاعد منه البخار على طاولة خشب، والكاميرا تقترب ببطء"),
        ("طبيعة", "شلال وسط غابة خضراء وقت الفجر، لقطة جوية بطيئة"),
        ("مدينة", "شارع بغدادي بالليل تحت المطر وأضواء النيون تنعكس على الأرض"),
        ("كرتون", "قطة صغيرة تطارد فراشة بحديقة، أسلوب أنيميشن ثلاثي الأبعاد"),
    ],
}

# ───────────────────────── الحالة ─────────────────────────
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("session_id", str(uuid.uuid4()))
ss.setdefault("theme", "dark")
ss.setdefault("mode", "rag")
ss.setdefault("ratio", "1:1")
ss.setdefault("qcount", 10)


def new_chat():
    ss.messages = []
    ss.session_id = str(uuid.uuid4())


def toggle_theme():
    ss.theme = "light" if ss.theme == "dark" else "dark"


def use_suggestion(text: str):
    ss.pending = text


# segmented_control يرجع None إذا انضغط الخيار نفسه مرتين؛ نرجّعه للقيمة السابقة
if ss.get("mode") not in MODES:
    ss.mode = ss.get("_last_mode", "rag")
ss._last_mode = ss.mode
if ss.mode == "video" and ss.get("ratio") not in VIDEO_RATIOS:
    ss.ratio = "16:9"
elif ss.get("ratio") not in RATIOS:
    ss.ratio = "1:1"
if ss.get("qcount") not in QUIZ_COUNTS:
    ss.qcount = 10

DARK = ss.theme == "dark"
MODE = ss.mode


# ───────────────────────── التصميم ─────────────────────────
THEMES = {
    "dark": dict(
        bg="#090E11", bg2="#0D1519", surface="rgba(255,255,255,.035)", surface_solid="#111A1F",
        surface2="rgba(255,255,255,.06)", line="rgba(255,255,255,.08)", line2="rgba(255,255,255,.14)",
        ink="#E9F0F2", ink2="#B9C7CC", muted="#7F939B", user="#17252B",
        glow1="rgba(44,197,181,.16)", glow2="rgba(245,184,61,.10)", shadow="0 18px 50px rgba(0,0,0,.45)",
        teal="#2CC5B5", teal_ink="#04201D", gold="#F5B83D", gold_ink="#2A1C00", violet="#A78BFA", violet_ink="#1A0B3D", rose="#FB7185", rose_ink="#3A0712", scheme="dark",
    ),
    "light": dict(
        bg="#F4F6F5", bg2="#ECF1EF", surface="rgba(255,255,255,.75)", surface_solid="#FFFFFF",
        surface2="rgba(18,32,31,.05)", line="rgba(18,32,31,.09)", line2="rgba(18,32,31,.16)",
        ink="#12201F", ink2="#34433F", muted="#6B7B78", user="#E4ECE9",
        glow1="rgba(12,140,127,.13)", glow2="rgba(196,135,0,.10)", shadow="0 18px 50px rgba(18,32,31,.12)",
        teal="#0C8C7F", teal_ink="#FFFFFF", gold="#C48700", gold_ink="#FFFFFF", violet="#7C3AED", violet_ink="#FFFFFF", rose="#E11D48", rose_ink="#FFFFFF", scheme="light",
    ),
}
T = THEMES[ss.theme]
ACCENT, ACCENT_INK = {
    "image": (T["gold"], T["gold_ink"]),
    "video": (T["violet"], T["violet_ink"]),
    "quiz": (T["rose"], T["rose_ink"]),
}.get(MODE, (T["teal"], T["teal_ink"]))

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

:root {
  --bg:%(bg)s; --bg2:%(bg2)s; --surface:%(surface)s; --surface-solid:%(surface_solid)s; --surface2:%(surface2)s;
  --line:%(line)s; --line2:%(line2)s; --ink:%(ink)s; --ink2:%(ink2)s; --muted:%(muted)s; --user:%(user)s;
  --glow1:%(glow1)s; --glow2:%(glow2)s; --shadow:%(shadow)s;
  --teal:%(teal)s; --gold:%(gold)s; --accent:%(accent)s; --accent-ink:%(accent_ink)s;
  --accent-soft:color-mix(in srgb, var(--accent) 14%%, transparent);
  color-scheme:%(scheme)s;
}

/* ── الأساس ── */
html, body, .stApp, [class*="css"], button, input, textarea {
  font-family:'IBM Plex Sans Arabic', system-ui, -apple-system, 'Segoe UI', Tahoma, sans-serif !important;
}
.stApp {
  direction:rtl; color:var(--ink);
  background:
    radial-gradient(900px 520px at 100%% -10%%, var(--glow1), transparent 60%%),
    radial-gradient(800px 500px at -10%% 110%%, var(--glow2), transparent 60%%),
    linear-gradient(180deg, var(--bg), var(--bg2)) fixed;
  transition: background .4s ease;
}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer,
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stStatusWidget"], .stDeployButton { display:none !important; }
.block-container, [data-testid="stMainBlockContainer"] { max-width:820px; padding:5.6rem 1rem 2rem !important; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3,
[data-testid="stCaptionContainer"], label { color:var(--ink) !important; }
::selection { background:var(--accent-soft); }

/* ── الشريط العلوي ── */
.topbar {
  position:fixed; top:0; left:0; right:0; z-index:999990; height:64px;
  background:color-mix(in srgb, var(--bg) 72%%, transparent);
  backdrop-filter:blur(18px) saturate(140%%); -webkit-backdrop-filter:blur(18px) saturate(140%%);
  border-bottom:1px solid var(--line);
}
.topbar-in { max-width:820px; height:100%%; margin:0 auto; padding:0 1rem; display:flex; align-items:center; gap:12px; direction:rtl; }
.logo {
  width:38px; height:38px; border-radius:12px; flex:none; display:grid; place-items:center;
  background:linear-gradient(135deg, var(--accent), color-mix(in srgb, var(--accent) 45%%, #062a36));
  box-shadow:0 6px 20px color-mix(in srgb, var(--accent) 35%%, transparent);
  transition:background .35s ease, box-shadow .35s ease;
}
.logo svg { width:20px; height:20px; }
.brand-name { font-weight:700; font-size:1.05rem; line-height:1.2; color:var(--ink); }
.brand-tag { font-size:.78rem; color:var(--muted); line-height:1.3; }

/* أزرار الشريط العلوي (مظهر + محادثة جديدة) */
.st-key-topactions {
  position:fixed !important; top:12px; left:max(12px, calc(50vw - 410px)); z-index:999999;
  width:auto !important; flex-direction:row !important; gap:6px !important;
}
.st-key-topactions > div { width:auto !important; }
.st-key-topactions button {
  height:40px; min-height:40px; padding:0 12px; border-radius:12px !important;
  background:var(--surface) !important; border:1px solid var(--line) !important; color:var(--ink2) !important;
  backdrop-filter:blur(10px); transition:all .2s ease;
}
.st-key-topactions button:hover { border-color:var(--accent) !important; color:var(--ink) !important; transform:translateY(-1px); }
.st-key-topactions button p { font-size:.85rem; color:inherit !important; }

/* ── الصفحة الفارغة ── */
.hero { text-align:center; margin:9vh 0 1.6rem; animation:rise .5s ease both; }
.orb {
  width:78px; height:78px; margin:0 auto 18px; border-radius:26px; display:grid; place-items:center; font-size:34px;
  background:radial-gradient(circle at 30%% 25%%, color-mix(in srgb, var(--accent) 45%%, transparent), var(--accent-soft));
  border:1px solid color-mix(in srgb, var(--accent) 35%%, transparent);
  box-shadow:0 0 0 10px color-mix(in srgb, var(--accent) 6%%, transparent), 0 20px 60px color-mix(in srgb, var(--accent) 25%%, transparent);
  animation:float 5s ease-in-out infinite;
}
.hero h1 {
  font-size:2rem !important; font-weight:700 !important; margin:0 0 .4rem !important; padding:0 !important; line-height:1.35 !important;
  background:linear-gradient(90deg, var(--ink) 20%%, var(--accent)); -webkit-background-clip:text; background-clip:text; color:transparent !important;
}
.hero p { color:var(--muted) !important; margin:0; font-size:1rem; }

.st-key-suggests [data-testid="stHorizontalBlock"] { gap:10px; }
.st-key-suggests button {
  width:100%%; min-height:74px; height:auto; text-align:right; justify-content:flex-start; align-items:flex-start;
  padding:12px 14px !important; border-radius:16px !important; white-space:normal;
  background:var(--surface) !important; border:1px solid var(--line) !important; color:var(--ink2) !important;
  backdrop-filter:blur(8px); transition:all .2s ease;
}
.st-key-suggests button:hover { border-color:color-mix(in srgb, var(--accent) 55%%, var(--line)) !important; transform:translateY(-2px); box-shadow:var(--shadow); }
.st-key-suggests button p { font-size:.86rem !important; line-height:1.65 !important; text-align:right; color:var(--ink2) !important; }
.st-key-suggests button strong { color:var(--ink) !important; display:block; font-size:.92rem; }

/* ── الرسائل ── */
[data-testid="stChatMessage"] { background:transparent !important; padding:.5rem 0 !important; gap:.8rem; direction:rtl; animation:rise .3s ease both; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { line-height:1.9; font-size:1rem; }
[data-testid="stChatMessage"] pre, [data-testid="stChatMessage"] code { direction:ltr; text-align:left; }
[data-testid="stChatMessage"] pre { background:var(--surface-solid) !important; border:1px solid var(--line); border-radius:12px; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction:row-reverse; }
[data-testid="stChatMessageAvatarUser"] { display:none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  flex:0 1 auto; max-width:82%%; background:var(--user); border:1px solid var(--line);
  border-radius:22px 22px 6px 22px; padding:.55rem 1.05rem;
}
[data-testid="stChatMessageAvatarAssistant"], [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"] {
  width:34px; height:34px; border-radius:11px; background:var(--accent-soft) !important;
  border:1px solid color-mix(in srgb, var(--accent) 30%%, transparent); display:grid; place-items:center;
}
[data-testid="stChatMessage"] video { border-radius:18px; border:1px solid var(--line); box-shadow:var(--shadow); max-width:560px; }
[data-testid="stChatMessage"] img { border-radius:18px; border:1px solid var(--line); box-shadow:var(--shadow); }

.src-title { font-size:.8rem; color:var(--muted); margin:.7rem 0 .3rem; }
.src-item {
  display:inline-block; background:var(--accent-soft); color:var(--accent);
  border-radius:999px; padding:3px 12px; margin:2px 0 2px 6px; font-size:.8rem;
}
.stDownloadButton button, .stLinkButton a {
  border-radius:12px !important; border:1px solid var(--line2) !important; color:var(--ink) !important;
  background:var(--surface) !important; transition:all .2s ease;
}
.stDownloadButton button:hover, .stLinkButton a:hover { border-color:var(--accent) !important; color:var(--accent) !important; }

/* الاختبار */
[data-testid="stForm"] { background:var(--surface); border:1px solid var(--line) !important; border-radius:18px; padding:1rem 1.1rem; }
[data-testid="stForm"] [role="radiogroup"] label { background:var(--surface2); border:1px solid var(--line); border-radius:12px; padding:.35rem .7rem; margin:.2rem 0; width:100%%; }
[data-testid="stForm"] [role="radiogroup"] label:hover { border-color:var(--accent); }
[data-testid="stFormSubmitButton"] button { background:var(--accent) !important; color:var(--accent-ink) !important; border:0 !important; border-radius:12px !important; font-weight:600; }
[data-testid="stFormSubmitButton"] button p { color:var(--accent-ink) !important; }
.score { display:flex; align-items:center; gap:14px; background:var(--accent-soft); border:1px solid color-mix(in srgb, var(--accent) 35%%, transparent); border-radius:16px; padding:.8rem 1rem; margin:.6rem 0; }
.score b { font-size:1.6rem; color:var(--accent); }
.qres { border-inline-start:3px solid var(--line2); padding:.3rem .9rem; margin:.5rem 0; font-size:.93rem; }
.qres.ok { border-color:#22C55E; } .qres.bad { border-color:#EF4444; }
.qres small { color:var(--muted); display:block; }

/* أثناء الانتظار */
.thinking { display:flex; align-items:center; gap:10px; color:var(--muted); font-size:.95rem; padding-top:4px; }
.dots { display:inline-flex; gap:4px; }
.dots i { width:7px; height:7px; border-radius:50%%; background:var(--accent); animation:bounce 1.2s infinite ease-in-out; }
.dots i:nth-child(2) { animation-delay:.15s; } .dots i:nth-child(3) { animation-delay:.3s; }
.canvas {
  position:relative; width:min(100%%, 440px); margin-top:12px; border-radius:18px; overflow:hidden;
  background:var(--surface2); border:1px solid var(--line); display:grid; place-items:center; color:var(--muted); font-size:.9rem;
}
.canvas::before {
  content:""; position:absolute; inset:0;
  background:linear-gradient(110deg, transparent 30%%, color-mix(in srgb, var(--gold) 22%%, transparent) 50%%, transparent 70%%);
  background-size:220%% 100%%; animation:shimmer 1.6s linear infinite;
}
.canvas.v::before { background:linear-gradient(110deg, transparent 30%%, color-mix(in srgb, var(--accent) 25%%, transparent) 50%%, transparent 70%%); background-size:220%% 100%%; }
.canvas small { position:absolute; bottom:10px; font-size:.8rem; color:var(--muted); }
.canvas span { position:relative; font-size:2rem; animation:pulse 1.6s ease-in-out infinite; }

/* ── الأسفل: أزرار الوضع + مربع الكتابة ── */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background:transparent !important; }
[data-testid="stBottom"] {
  background:linear-gradient(to top, var(--bg2) 62%%, transparent) !important;
}
[data-testid="stBottomBlockContainer"] { max-width:820px; padding:.4rem 1rem 1.1rem !important; }
.st-key-modebar { gap:.5rem !important; }
.st-key-modebar [data-testid="stHorizontalBlock"] { gap:.5rem; align-items:center; flex-wrap:wrap; }
.st-key-modebar [data-testid="stColumn"] { width:auto !important; flex:0 0 auto !important; min-width:0 !important; }

[data-testid="stButtonGroup"] { gap:6px; flex-wrap:wrap; }
[data-testid="stButtonGroup"] button {
  height:36px; min-height:36px; padding:0 14px; border-radius:999px !important;
  background:var(--surface) !important; border:1px solid var(--line) !important; color:var(--muted) !important;
  backdrop-filter:blur(10px); transition:all .2s ease;
}
[data-testid="stButtonGroup"] button p { font-size:.85rem !important; color:inherit !important; font-weight:500; }
[data-testid="stButtonGroup"] button:hover { color:var(--ink) !important; border-color:var(--line2) !important; }
[data-testid="stButtonGroup"] button[kind$="Active"], [data-testid="stBaseButton-segmented_controlActive"] {
  background:var(--accent-soft) !important; border-color:color-mix(in srgb, var(--accent) 55%%, transparent) !important; color:var(--accent) !important;
}
.st-key-ratiobar [data-testid="stButtonGroup"] button { height:32px; min-height:32px; padding:0 11px; direction:ltr; }

[data-testid="stChatInput"] {
  background:var(--surface-solid) !important; border:1px solid var(--line2) !important; border-radius:26px !important;
  box-shadow:var(--shadow); transition:border-color .2s ease, box-shadow .2s ease; padding:4px 6px;
}
[data-testid="stChatInput"]:focus-within {
  border-color:color-mix(in srgb, var(--accent) 65%%, transparent) !important;
  box-shadow:0 0 0 4px var(--accent-soft), var(--shadow);
}
[data-testid="stChatInput"] > div { background:transparent !important; border:0 !important; }
[data-testid="stChatInput"] textarea {
  direction:rtl; color:var(--ink) !important; background:transparent !important; font-size:1rem !important; caret-color:var(--accent);
}
[data-testid="stChatInput"] textarea::placeholder { color:var(--muted) !important; }
[data-testid="stChatInputSubmitButton"] {
  background:var(--accent) !important; color:var(--accent-ink) !important; border-radius:50%% !important;
  width:38px; height:38px; transition:transform .15s ease;
}
[data-testid="stChatInputSubmitButton"]:disabled { opacity:.35; }
[data-testid="stChatInputSubmitButton"]:not(:disabled):hover { transform:scale(1.06); }
[data-testid="stChatInputSubmitButton"] svg { fill:currentColor; color:var(--accent-ink) !important; }
[data-testid="stChatInputFileUploadButton"] { color:var(--accent) !important; }

/* ── حركات ── */
@keyframes rise { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }
@keyframes float { 0%%,100%% { transform:translateY(0); } 50%% { transform:translateY(-6px); } }
@keyframes bounce { 0%%,80%%,100%% { transform:scale(.6); opacity:.4; } 40%% { transform:scale(1); opacity:1; } }
@keyframes shimmer { from { background-position:120%% 0; } to { background-position:-120%% 0; } }
@keyframes pulse { 0%%,100%% { transform:scale(1); opacity:.75; } 50%% { transform:scale(1.15); opacity:1; } }

@media (max-width:640px) {
  .brand-tag { display:none; }
  .hero h1 { font-size:1.55rem !important; }
  .hero { margin-top:5vh; }
}
</style>
""" % dict(T, accent=ACCENT, accent_ink=ACCENT_INK)

st.markdown(CSS, unsafe_allow_html=True)

SPARK = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="%s" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8Z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8Z"/></svg>'
) % ACCENT_INK
st.markdown(
    f"""<div class="topbar"><div class="topbar-in">
      <div class="logo">{SPARK}</div>
      <div><div class="brand-name">{html.escape(APP_NAME)}</div><div class="brand-tag">{html.escape(APP_TAGLINE)}</div></div>
    </div></div>""",
    unsafe_allow_html=True,
)

with st.container(key="topactions"):
    st.button("☀️ فاتح" if DARK else "🌙 داكن", key="theme_btn", on_click=toggle_theme, help="تغيير المظهر")
    st.button("✏️ جديدة", key="new_btn", on_click=new_chat, help="محادثة جديدة")


# ───────────────────────── الاتصال بـ n8n ─────────────────────────
ANSWER_KEYS = ("answer", "output", "text", "response", "reply", "message", "result")


def _file_from_dict(d: dict) -> dict | None:
    """يحوّل وصف ملف قادم من n8n إلى {name, data|url, mime}."""
    name = d.get("name") or d.get("filename") or d.get("fileName") or "file"
    mime = d.get("mime") or d.get("mimeType") or mimetypes.guess_type(name)[0] or "application/octet-stream"
    b64 = d.get("base64") or d.get("data")
    if b64:
        if "," in b64[:100] and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            return {"name": name, "data": base64.b64decode(b64), "mime": mime}
        except Exception:
            return None
    if d.get("url"):
        return {"name": name, "url": d["url"], "mime": mime}
    return None


def _parse_json(payload) -> dict:
    if isinstance(payload, list):
        payload = payload[0] if payload else {}
    if isinstance(payload, str):
        return _empty(payload)

    answer = next((str(payload[k]) for k in ANSWER_KEYS if payload.get(k)), "")

    files, images = [], []
    raw_files = payload.get("files") or ([payload["file"]] if payload.get("file") else [])
    for f in raw_files:
        parsed = _file_from_dict(f) if isinstance(f, dict) else None
        if parsed:
            (images if parsed["mime"].startswith("image/") else files).append(parsed)

    raw_images = payload.get("images") or ([payload["image"]] if payload.get("image") else [])
    for i, im in enumerate(raw_images):
        if isinstance(im, str):
            im = {"url": im} if im.startswith("http") else {"base64": im}
        parsed = _file_from_dict({"name": f"image-{i + 1}.png", **im}) if isinstance(im, dict) else None
        if parsed:
            images.append(parsed)

    videos = []
    raw_videos = payload.get("videos") or ([payload["video"]] if payload.get("video") else [])
    for i, v in enumerate(raw_videos):
        if isinstance(v, str):
            v = {"url": v} if v.startswith("http") else {"base64": v}
        parsed = _file_from_dict({"name": f"video-{i + 1}.mp4", "mime": "video/mp4", **v}) if isinstance(v, dict) else None
        if parsed:
            videos.append(parsed)

    status = payload.get("status")
    if not answer and not images and not files and not videos and not status and not payload.get("quiz"):
        answer = "وصلني رد من n8n بدون حقل للجواب. تأكد أن الـ workflow يرجع `answer`."

    sources = []
    for s in payload.get("sources") or []:
        sources.append(s if isinstance(s, str) else (s.get("name") or s.get("title") or s.get("source") or str(s)))

    return {"answer": answer, "files": files, "images": images, "videos": videos, "sources": sources,
            "status": status, "jobId": payload.get("jobId"), "quiz": payload.get("quiz")}


def _empty(answer: str) -> dict:
    return {"answer": answer, "files": [], "images": [], "videos": [], "sources": []}


def ask_n8n(question: str, session_id: str, mode: str = "rag", aspect_ratio: str = "1:1", image=None,
            job_id: str | None = None, timeout: int | None = None, extra: dict | None = None) -> dict:
    """mode: rag (أسئلة المستندات) | image (توليد/تعديل صورة). image = (bytes, mime) اختياري."""
    if not N8N_WEBHOOK_URL:
        return _empty("⚠️ ما تم ضبط `N8N_WEBHOOK_URL`. ضعه في ملف `.env` ثم أعد التشغيل.")

    headers = {"Content-Type": "application/json"}
    if N8N_AUTH_VALUE:
        headers[N8N_AUTH_HEADER] = N8N_AUTH_VALUE

    body = {"mode": mode, "question": question, "sessionId": session_id}
    if job_id:
        body["jobId"] = job_id
    if extra:
        body.update(extra)
    if mode in ("image", "video"):
        body["aspectRatio"] = aspect_ratio
        if image:
            body["image"] = {"mime": image[1], "base64": base64.b64encode(image[0]).decode()}

    try:
        r = requests.post(
            N8N_WEBHOOK_URL,
            json=body,
            headers=headers,
            timeout=timeout or TIMEOUT,
        )
        r.raise_for_status()
    except requests.exceptions.Timeout:
        return _empty("⏱️ انتهت مهلة الانتظار. الـ workflow ياخذ وقت أطول من المتوقع.")
    except requests.exceptions.RequestException as e:
        return _empty(f"❌ تعذّر الاتصال بـ n8n.\n\n`{e}`")

    ctype = r.headers.get("Content-Type", "").lower()

    # رد JSON (الجواب + ملفات/مصادر اختيارية)
    if "json" in ctype:
        try:
            return _parse_json(r.json())
        except ValueError:
            pass

    # رد نصي
    if ctype.startswith("text/"):
        return _empty(r.text)

    # رد ملف مباشر (Respond to Webhook → Binary File)
    cd = r.headers.get("Content-Disposition", "")
    m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)\"?", cd)
    mime = ctype.split(";")[0] or "application/octet-stream"
    name = unquote(m.group(1)) if m else "file" + (mimetypes.guess_extension(mime) or "")
    item = {"name": name, "data": r.content, "mime": mime}
    if mime.startswith("image/"):
        return {**_empty(""), "images": [item]}
    if mime.startswith("video/"):
        return {**_empty(""), "videos": [item], "status": "completed"}
    return {**_empty("تفضل، هذا الملف المطلوب:"), "files": [item]}


def generate_video(question: str, session_id: str, ratio: str, image, on_tick) -> dict:
    """يبدأ مهمة فيديو بـ n8n ثم يسأل عن حالتها كل بضع ثواني لحد ما تخلص."""
    start = ask_n8n(question, session_id, "video", ratio, image)
    job_id = start.get("jobId")
    if not job_id:
        return start if start.get("answer") else _empty("⚠️ ما رجع n8n رقم مهمة للفيديو. تأكد من فرع الفيديو بالـ workflow.")

    t0, fails = time.time(), 0
    while time.time() - t0 < VIDEO_MAX_WAIT:
        time.sleep(VIDEO_POLL_EVERY)
        elapsed = int(time.time() - t0)
        res = ask_n8n("", session_id, "video_status", job_id=job_id, timeout=120)
        status = res.get("status")
        if res.get("videos"):
            res["answer"] = res.get("answer") or "تفضل، هذا الفيديو 🎬"
            return res
        if status in ("failed", "cancelled", "expired"):
            return res if res.get("answer") else _empty(f"⚠️ فشل توليد الفيديو ({status}).")
        if status is None:  # خطأ اتصال مؤقت
            fails += 1
            if fails >= 4:
                return res
        else:
            fails = 0
        on_tick(elapsed, status or "…")
    return _empty("⏱️ الفيديو أخذ وقت أطول من المتوقع. جرّب مرة ثانية بعد شوي.")



# ───────────────────────── العرض ─────────────────────────
def avatar(mode: str) -> str:
    return {"image": "🍌", "video": "🎬", "quiz": "📝"}.get(mode, "✨")


def _rtl_paragraph(doc, text: str, bold: bool = False, size: int | None = None, color=None):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from docx.shared import Pt, RGBColor

    p = doc.add_paragraph()
    p._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
    run = p.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._r.get_or_add_rPr()
    rpr.append(OxmlElement("w:rtl"))
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(attr), "Arial")
    return p


def quiz_docx(quiz: dict, with_answers: bool) -> bytes | None:
    """ينشئ ملف Word للاختبار (ورقة أسئلة أو مع الأجوبة)."""
    try:
        from docx import Document
    except ImportError:
        return None
    letters = "أبجدهوزح"
    doc = Document()
    _rtl_paragraph(doc, quiz.get("title", "اختبار"), bold=True, size=18)
    _rtl_paragraph(doc, "الاسم: ........................    الدرجة: ......", size=11, color=(110, 110, 110))
    for i, q in enumerate(quiz["questions"], 1):
        _rtl_paragraph(doc, f"{i}. {q['question']}", bold=True, size=13)
        for k, opt in enumerate(q["options"]):
            mark = "  ✔" if with_answers and k == q["answer"] else ""
            _rtl_paragraph(doc, f"    {letters[k]}) {opt}{mark}", size=12)
        if with_answers and q.get("explanation"):
            _rtl_paragraph(doc, f"    الشرح: {q['explanation']}", size=10, color=(90, 90, 90))
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def render_quiz(quiz: dict, idx: int):
    questions = quiz.get("questions") or []
    if not questions:
        return
    graded_key = f"graded-{idx}"
    with st.form(key=f"quiz-{idx}"):
        st.markdown(f"#### {quiz.get('title', 'اختبار')}")
        for qi, q in enumerate(questions):
            tag = "صح أو خطأ" if q.get("type") == "tf" else "اختيار من متعدد"
            st.radio(f"**{qi + 1}. {q['question']}**  \n:gray[{tag}]", q["options"], index=None, key=f"q-{idx}-{qi}")
        if st.form_submit_button("✅ صحّح إجاباتي", use_container_width=True):
            ss[graded_key] = True

    if ss.get(graded_key):
        right = sum(1 for qi, q in enumerate(questions) if ss.get(f"q-{idx}-{qi}") == q["options"][q["answer"]])
        pct = round(100 * right / len(questions))
        verdict = "ممتاز 🔥" if pct >= 85 else "جيد جداً 👏" if pct >= 70 else "جيد 👍" if pct >= 50 else "تحتاج مراجعة 📚"
        st.markdown(f'<div class="score"><b>{right}/{len(questions)}</b><div>{pct}% — {verdict}</div></div>', unsafe_allow_html=True)
        for qi, q in enumerate(questions):
            chosen = ss.get(f"q-{idx}-{qi}")
            correct = q["options"][q["answer"]]
            ok = chosen == correct
            your = html.escape(chosen) if chosen else "بدون جواب"
            expl = html.escape(q.get("explanation", ""))
            src = f" · المصدر: {html.escape(q['source'])}" if q.get("source") else ""
            st.markdown(
                f'<div class="qres {"ok" if ok else "bad"}">{"✅" if ok else "❌"} <b>{qi + 1}.</b> '
                f'جوابك: {your}{"" if ok else " · الصحيح: <b>" + html.escape(correct) + "</b>"}'
                f'<small>{expl}{src}</small></div>',
                unsafe_allow_html=True,
            )

    c1, c2 = st.columns(2)
    sheet, key = quiz_docx(quiz, False), quiz_docx(quiz, True)
    if sheet:
        c1.download_button("⬇️ ورقة الأسئلة (Word)", sheet, file_name="quiz.docx", key=f"qs-{idx}",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)
        c2.download_button("⬇️ مع الأجوبة (Word)", key, file_name="quiz-answers.docx", key=f"qa-{idx}",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)


def render_extras(msg: dict, idx: int):
    if msg.get("quiz"):
        render_quiz(msg["quiz"], idx)
    for j, v in enumerate(msg.get("videos", [])):
        st.video(v.get("data") or v.get("url"))
        if "data" in v:
            st.download_button("⬇️ حفظ الفيديو", v["data"], file_name=v.get("name", "video.mp4"), mime=v.get("mime", "video/mp4"), key=f"vid-{idx}-{j}")
    for j, im in enumerate(msg.get("images", [])):
        st.image(im.get("data") or im.get("url"), width=520)
        if "data" in im:
            st.download_button("⬇️ حفظ الصورة", im["data"], file_name=im["name"], mime=im["mime"], key=f"img-{idx}-{j}")
    if msg.get("sources"):
        st.markdown('<div class="src-title">المصادر</div>', unsafe_allow_html=True)
        st.markdown("".join(f'<span class="src-item">{html.escape(str(s))}</span>' for s in msg["sources"]), unsafe_allow_html=True)
    for j, f in enumerate(msg.get("files", [])):
        if "data" in f:
            st.download_button(f"⬇️ تحميل {f['name']}", f["data"], file_name=f["name"], mime=f["mime"], key=f"dl-{idx}-{j}")
        else:
            st.link_button(f"⬇️ فتح {f['name']}", f["url"])


def render_user(msg: dict):
    with st.chat_message("user"):
        if msg.get("attachment"):
            st.image(msg["attachment"], width=180)
        if msg["content"]:
            st.markdown(msg["content"])


# الصفحة الفارغة (داخل empty حتى تختفي فوراً أول ما ينرسل سؤال)
hero_box = st.empty()
if not ss.messages:
    with hero_box.container():
        hero_title, hero_sub = {
            "image": ("خلّينا نرسم فكرتك", "اوصف الصورة بالعربي، أو أرفق صورة وقلّي شنو أعدّل بيها."),
            "video": ("حوّل فكرتك لفيديو", "اوصف المشهد والحركة، أو أرفق صورة حتى أحرّكها."),
            "quiz": ("خلّي نختبر معلوماتك", "حدد الموضوع وعدد الأسئلة، وأسوّيلك اختبار من مستنداتك تصححه فوراً."),
        }.get(MODE, ("شنو تحب تعرف من ملفاتك؟", "اسأل أي سؤال وراح أبحث بمستنداتك وأجاوبك مع ذكر المصدر."))
        st.markdown(
            f'<div class="hero"><div class="orb">{avatar(MODE)}</div><h1>{hero_title}</h1><p>{hero_sub}</p></div>',
            unsafe_allow_html=True,
        )
        with st.container(key="suggests"):
            tips = SUGGESTIONS[MODE]
            for row in (tips[:2], tips[2:]):
                cols = st.columns(2)
                for col, (title, text) in zip(cols, row):
                    col.button(f"**{title}**\n\n{text}", key=f"sug-{MODE}-{title}", on_click=use_suggestion, args=(text,))

# المحادثة
for i, msg in enumerate(ss.messages):
    if msg["role"] == "user":
        render_user(msg)
    else:
        with st.chat_message("assistant", avatar=avatar(msg.get("mode", "rag"))):
            if msg["content"]:
                st.markdown(msg["content"])
            render_extras(msg, i)

# الشريط السفلي: الوضع + الأبعاد (يم مربع الكتابة مثل ChatGPT)
bottom = getattr(st, "bottom", None) or st.container()  # st.bottom (Streamlit الحديث)
with bottom:
    with st.container(key="modebar"):
        cols = st.columns([1, 1]) if MODE in ("image", "video", "quiz") else [st.container()]
        with cols[0]:
            st.segmented_control(
                "الوضع", options=list(MODES), format_func=MODES.get, key="mode", label_visibility="collapsed"
            )
        if MODE == "quiz":
            with cols[1]:
                with st.container(key="ratiobar"):
                    st.segmented_control(
                        "عدد الأسئلة", options=QUIZ_COUNTS, format_func=lambda n: f"{n} أسئلة", key="qcount",
                        label_visibility="collapsed",
                    )
        if MODE in ("image", "video"):
            with cols[1]:
                with st.container(key="ratiobar"):
                    st.segmented_control(
                        "الأبعاد", options=VIDEO_RATIOS if MODE == "video" else RATIOS, key="ratio", label_visibility="collapsed"
                    )

placeholder = {
    "image": "صف الصورة اللي تتخيلها… (تگدر ترفق صورة للتعديل)",
    "video": "صف المشهد والحركة… (تگدر ترفق صورة حتى أحرّكها)",
    "quiz": "عن شنو تريد الاختبار؟ مثلاً: الفصل الثاني…",
}.get(MODE, "اكتب سؤالك عن ملفاتك…")
submitted = st.chat_input(
    placeholder,
    key=f"chat-{MODE}",
    accept_file=MODE in ("image", "video"),
    file_type=["png", "jpg", "jpeg", "webp"] if MODE in ("image", "video") else None,
)

# قراءة الإدخال (نص فقط، أو نص + صورة)
question, edit_image = None, None
if submitted is not None:
    if isinstance(submitted, str):
        question = submitted
    else:
        question = getattr(submitted, "text", None) or (submitted.get("text") if hasattr(submitted, "get") else "") or ""
        files = getattr(submitted, "files", None) or (submitted.get("files") if hasattr(submitted, "get") else []) or []
        if files:
            edit_image = (files[0].getvalue(), files[0].type or "image/png")
if ss.get("pending"):
    question = ss.pop("pending")

if (question and question.strip()) or edit_image:
    question = (question or "").strip() or ("حرّك هذه الصورة" if MODE == "video" else "عدّل هذه الصورة")
    hero_box.empty()
    user_msg = {"role": "user", "content": question, "attachment": edit_image[0] if edit_image else None}
    ss.messages.append(user_msg)
    render_user(user_msg)

    with st.chat_message("assistant", avatar=avatar(MODE)):
        wait = st.empty()
        if MODE == "video":
            w, h = ss.ratio.split(":")

            def show_progress(elapsed: int, status: str):
                label = {"pending": "بالطابور", "in_progress": "جاري التصوير"}.get(status, status)
                wait.markdown(
                    f'<div class="thinking"><span class="dots"><i></i><i></i><i></i></span>جاري صناعة الفيديو… {elapsed}ث</div>'
                    f'<div class="canvas v" style="aspect-ratio:{w}/{h}"><span>🎬</span><small>{label} · ياخذ عادة 1 إلى 4 دقايق</small></div>',
                    unsafe_allow_html=True,
                )

            show_progress(0, "pending")
        elif MODE == "image":
            w, h = ss.ratio.split(":")
            wait.markdown(
                f'<div class="thinking"><span class="dots"><i></i><i></i><i></i></span>نانو بنانا يرسم الآن…</div>'
                f'<div class="canvas" style="aspect-ratio:{w}/{h}"><span>🍌</span></div>',
                unsafe_allow_html=True,
            )
        else:
            wait.markdown(
                '<div class="thinking"><span class="dots"><i></i><i></i><i></i></span>'
                + ("وكيل الاختبارات يقرأ ملفاتك ويكتب الأسئلة…" if MODE == "quiz" else "جاري البحث في الملفات…")
                + "</div>",
                unsafe_allow_html=True,
            )
        if MODE == "video":
            result = generate_video(question, ss.session_id, ss.ratio, edit_image, show_progress)
        else:
            extra = {"count": ss.qcount} if MODE == "quiz" else None
            result = ask_n8n(question, ss.session_id, MODE, ss.ratio, edit_image, extra=extra)
        wait.empty()
        if result["answer"]:
            st.markdown(result["answer"])
        render_extras(result, len(ss.messages))

    ss.messages.append({"role": "assistant", "content": result["answer"], "mode": MODE, **result})
