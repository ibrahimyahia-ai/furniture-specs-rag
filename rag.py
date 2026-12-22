"""
rag.py
=====
القلب المشترك للمشروع.

كل الخطوات الأساسية موجودة هنا في مكان واحد:
١) قراءة ملفات PDF و TXT من فولدر data
٢) تقطيع النص لأجزاء صغيرة
٣) تحويل الأجزاء لأرقام (embeddings) وتخزينها في chroma
٤) استرجاع أقرب الأجزاء لأي سؤال
٥) سؤال الموديل يجاوب من الأجزاء دي بس

الموديلات من Google Gemini (المستوى المجاني من AI Studio)،
والمفتاح بيتقرا من GEMINI_API_KEY في ملف .env.

الملفات التانية (ingest.py و ask.py و app.py) بتستدعي الدوال دي بس.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv

# يقرا ملف .env لو موجود، عشان مفتاح الـ API ميبقاش مكتوب في الكود
load_dotenv()

# ------------------------- الإعدادات -------------------------

DATA_DIR = os.getenv("DATA_DIR", "data")          # فولدر الملفات اللي هيتقرا منها
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")  # مكان قاعدة المتجهات على الديسك
COLLECTION_NAME = "furniture_specs"                # اسم الجدول جوه chroma

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")   # موديل الأرقام
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")    # موديل الإجابة (أرخص واحد على الحد المجاني)

CHUNK_SIZE = 800      # حجم الجزء الواحد بالحروف
CHUNK_OVERLAP = 100   # التداخل بين كل جزء واللي بعده
TOP_K = 4             # عدد الأجزاء اللي هتتبعت للموديل

EMBED_BATCH_SIZE = 32  # عدد الأجزاء في الطلب الواحد (الحد المجاني بيسمح بعدد طلبات قليل في الدقيقة)
MAX_RETRIES = 3        # لو جوجل رد إن الحد اليومي أو الدقيقي خلص، نستنى ونحاول تاني

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

# الكلمات اللي بتظهر في رسالة الخطأ لما نكون عدّينا حد الاستخدام المجاني
BUSY_WORDS = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")


# ------------------------- الاتصال بجوجل -------------------------

def get_client():
    """يرجع عميل Gemini، ويطلع رسالة واضحة لو المفتاح ناقص."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "مفيش GEMINI_API_KEY.\n"
            "انسخ ملف .env.example لملف اسمه .env وحط مفتاحك بعد GEMINI_API_KEY=\n"
            "المفتاح من هنا (مجاني ومن غير كارت): https://aistudio.google.com/apikey"
        )

    from google import genai

    return genai.Client(api_key=key)


def _with_retry(call, what: str):
    """ينفذ طلب لجوجل، ولو رجع حد استخدام (429/503) يستنى شوية ويحاول تاني."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return call()
        except Exception as error:
            message = str(error)
            busy = any(word in message for word in BUSY_WORDS)
            if not busy or attempt == MAX_RETRIES:
                raise
            wait = 15 * attempt
            print(f"  جوجل مشغول ({what}). هستنى {wait} ثانية وأحاول تاني ...")
            time.sleep(wait)


def embed_texts(texts, task_type: str = "RETRIEVAL_DOCUMENT"):
    """
    يحوّل قائمة نصوص لقائمة أرقام (vectors) باستخدام Gemini embeddings.

    task_type بيقول لجوجل النص ده مستند بيتخزن ولا سؤال بيدور،
    وده بيحسّن دقة الاسترجاع.
    """
    from google.genai import types

    client = get_client()
    config = types.EmbedContentConfig(task_type=task_type)

    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = _with_retry(
            lambda batch=batch: client.models.embed_content(
                model=EMBED_MODEL, contents=batch, config=config
            ),
            "embeddings",
        )
        vectors.extend([list(item.values) for item in response.embeddings])

    return vectors


def answer_from_chunks(question, chunks):
    """يبعت السؤال + الأجزاء المسترجعة للموديل ويرجع الإجابة بالعربي."""
    client = get_client()

    context_parts = []
    for n, chunk in enumerate(chunks, start=1):
        page = chunk["page"]
        place = f"{chunk['source']} صفحة {page}" if page else chunk["source"]
        context_parts.append(f"[مقطع {n} - {place}]\n{chunk['text']}")
    context = "\n\n".join(context_parts)

    system_prompt = (
        "انت مساعد متخصص في مواصفات الأثاث، وبتشتغل على ملفات المكتبة بتاعة المهندس إبراهيم.\n"
        "قواعدك:\n"
        "١) جاوب من المقاطع اللي هتوصلك بس. ممنوع تألف أي رقم أو مقاس أو خامة مش مكتوبة فيها.\n"
        "٢) لو الإجابة مش موجودة في المقاطع، قول بصراحة: «المعلومة دي مش موجودة في الملفات اللي عندي» "
        "واقترح لو يحب يضيف الملف المناسب.\n"
        "٣) رد بالمصري وبإيجاز، وبإجابات مباشرة. المقاسات اكتبها زي ما هي في الملف (سم / مم).\n"
        "٤) لو أكتر من مقطع فيه معلومات عن نفس الوحدة، جمّعهم في إجابة واحدة.\n"
        "٥) متقولش انك بتقرا مقاطع ولا تشرح طريقة شغلك، جاوب على طول."
    )

    user_prompt = f"المقاطع:\n{context}\n\nالسؤال: {question}"

    interaction = _with_retry(
        lambda: client.interactions.create(
            model=CHAT_MODEL,
            system_instruction=system_prompt,
            input=user_prompt,
            generation_config={"max_output_tokens": 2048},
        ),
        "الإجابة",
    )

    answer = (interaction.output_text or "").strip()
    if not answer:
        raise RuntimeError(
            "الموديل رجع إجابة فاضية. جرّب تسأل تاني، أو غيّر CHAT_MODEL في .env "
            "(مثلاً gemini-helium)."
        )
    return answer


# ------------------------- قراءة الملفات -------------------------

def read_pdf_pages(path: Path):
    """يقرا ملف PDF ويرجع قائمة (رقم الصفحة, النص) للصفحات اللي فيها كلام."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((number, text))
    return pages


def load_documents(data_dir: str = DATA_DIR):
    """
    يقرا كل ملفات PDF و TXT اللي جوه فولدر data (وحتى جوه فولدرات فرعية).
    يرجع قائمة: {"source": اسم الملف, "page": رقم الصفحة أو 0, "text": النص}
    """
    base = Path(data_dir)
    if not base.exists():
        raise RuntimeError(
            f"مفيش فولدر اسمه {data_dir}.\n"
            "اعمله، وحط جواه ملفات PDF أو TXT (أو انسخ ملفات samples جواه)."
        )

    files = sorted(
        p for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise RuntimeError(
            f"فولدر {data_dir} مفيهوش أي ملف PDF أو TXT.\n"
            "انسخ ملفات samples جواه أو حط ملفاتك انت."
        )

    documents = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            try:
                pages = read_pdf_pages(path)
            except Exception as error:  # ملف تالف أو محمي بكلمة سر
                print(f"  تحذير: مش قادر أقرا {path.name} ({error})، هعديه.")
                continue
            for page_number, text in pages:
                documents.append({"source": path.name, "page": page_number, "text": text})
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
            documents.append({"source": path.name, "page": 0, "text": text})
    return documents


# ------------------------- التقطيع -------------------------

def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    يقطع نص طويل لأجزاء بحجم ~size حرف، بينهم overlap حرف.
    بيحاول يقطع عند نهاية جملة أو مسافة عشان الجزء يبقى مفهوم.
    """
    text = " ".join(text.split())  # ينضف المسافات والأسطر الزايدة
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("؟ "), window.rfind("! "))
            # لو لقى نهاية جملة في النص التاني من الجزء، يقطع عندها
            if cut > size // 2:
                end = start + cut + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # يرجع لورا بمقدار التداخل

    return chunks


def build_chunks(documents):
    """يحوّل قائمة الصفحات لأجزاء جاهزة للتخزين، وكل جزء معاه مصدره."""
    chunks = []
    for doc in documents:
        for piece in split_text(doc["text"]):
            chunks.append(
                {"text": piece, "source": doc["source"], "page": doc["page"]}
            )
    return chunks


# ------------------------- التخزين والاسترجاع -------------------------

def get_collection(reset: bool = False):
    """يفتح (أو ينشئ) جدول chroma اللي فيه الأجزاء والأرقام."""
    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass  # أول مرة مفيش جدول أصلًا، وده طبيعي

    # بنبعت الأرقام بنفسنا في كل مرة، فمش محتاجين chroma يعملها بنفسه
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def index_documents(documents, reset: bool = True):
    """يقطّع الصفحات، يعمل embeddings، ويخزنهم في chroma. يرجع عدد الأجزاء."""
    chunks = build_chunks(documents)
    if not chunks:
        return 0, 0

    vectors = embed_texts([chunk["text"] for chunk in chunks])

    # حماية: لو عدد الأرقام مش مطابق لعدد الأجزاء، التخزين هيبقى غلط
    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"رجعت {len(vectors)} أرقام لـ {len(chunks)} جزء. جرّب تشغّل ingest.py تاني."
        )

    collection = get_collection(reset=reset)
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        embeddings=vectors,
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {"source": chunk["source"], "page": chunk["page"]} for chunk in chunks
        ],
    )
    return len(chunks), collection.count()


def retrieve(question: str, top_k: int = TOP_K):
    """يرجع أقرب top_k أجزاء للسؤال، وكل جزء معاه اسم الملف ورقم الصفحة."""
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError(
            "قاعدة المعرفة فاضية.\nشغّل الأول:  python ingest.py"
        )

    # السؤال بيتحول رقم بنوع RETRIEVAL_QUERY (مختلف عن نوع المستندات)
    question_vector = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    result = collection.query(query_embeddings=[question_vector], n_results=top_k)

    chunks = []
    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    for text, meta in zip(documents[0], metadatas[0]):
        chunks.append(
            {
                "text": text,
                "source": (meta or {}).get("source", "ملف غير معروف"),
                "page": int((meta or {}).get("page", 0) or 0),
            }
        )
    return chunks


def ask(question: str):
    """الدالة اللي بتجمع كل حاجة: استرجاع + إجابة. ترجع dict فيها الإجابة والمصادر."""
    chunks = retrieve(question)
    answer = answer_from_chunks(question, chunks)
    return {"answer": answer, "sources": chunks}
