"""
ingest.py
=========
بيقرا ملفاتك من فولدر data، ويجهزها للسؤال والجواب.

طريقة التشغيل:
    python ingest.py

كل مرة تشغله بيعيد بناء قاعدة المعرفة من الأول،
فلو ضفت ملف جديد شغله تاني وخلاص.
"""

import sys

import rag


def main() -> int:
    print("١) بقرا الملفات من فولدر data ...")
    try:
        documents = rag.load_documents()
    except RuntimeError as error:
        print(f"\n{error}")
        return 1

    sources = sorted({doc["source"] for doc in documents})
    print(f"   لقيت {len(sources)} ملف و {len(documents)} صفحة فيها نص.")
    for name in sources:
        print(f"   - {name}")

    print("\n٢) بقطّع النص وبعمل embeddings ...")
    try:
        chunk_count, stored = rag.index_documents(documents)
    except RuntimeError as error:
        print(f"\n{error}")
        return 1

    if chunk_count == 0:
        print("\nالملفات مفيهاش نص كفاية. لو دي رسومات متصورة، محتاج ملف PDF فيه نص.")
        return 1

    print(f"   طلع {chunk_count} جزء.")

    print(f"\nخلصت. قاعدة المعرفة فيها دلوقتي {stored} جزء في فولدر {rag.CHROMA_DIR}/")
    print("تقدر تسأل دلوقتي:  python ask.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
