"""
ask.py
======
بيسأل من الطرفية ويجاوب من ملفاتك بس، ومع الإجابة بيوريك المصدر.

طريقة التشغيل:
    python ask.py
    python ask.py "السرير اللي فيه عجل مقاسه كام؟"
"""

import sys

import rag


def show_answer(result):
    print("\nالإجابة:")
    print(result["answer"])

    print("\nالمصادر:")
    for n, chunk in enumerate(result["sources"], start=1):
        page = f" صفحة {chunk['page']}" if chunk["page"] else ""
        print(f"  {n}) {chunk['source']}{page}")


def main() -> int:
    # لو المستخدم كتب السؤال مع الأمر، نجاوب عليه ونخرج
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:]).strip()
        if not question:
            print("اكتب سؤال بعد الأمر.")
            return 1
        try:
            show_answer(rag.ask(question))
        except RuntimeError as error:
            print(f"\n{error}")
            return 1
        return 0

    # غير كده، نسأل ونفضل في لوب لحد ما يكتب خروج
    print("اسأل عن أي وحدة في ملفاتك (اكتب خروج عشان توقف).")
    while True:
        try:
            question = input("\nسؤالك: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nسلام.")
            return 0

        if question in {"خروج", "exit", "quit"}:
            print("سلام.")
            return 0
        if not question:
            continue

        try:
            show_answer(rag.ask(question))
        except RuntimeError as error:
            print(f"\n{error}")
            return 1
        except Exception as error:  # مشكلة في الشبكة أو المفتاح
            print(f"\nحصل خطأ: {error}")


if __name__ == "__main__":
    sys.exit(main())
