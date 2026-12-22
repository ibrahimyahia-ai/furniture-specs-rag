"""
tests/test_chunking.py
======================
اختبارات بسيطة لدالة التقطيع (rag.split_text).

التشغيل:
    pytest -q
"""

import pathlib
import sys

import pytest

# عشان نقدر نستورد rag.py من فولدر المشروع
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import rag  # noqa: E402


def test_empty_text_returns_no_chunks():
    assert rag.split_text("") == []
    assert rag.split_text("   \n\t  ") == []


def test_short_text_stays_one_chunk():
    text = "وحدة تلفزيون عرضها ١٨٠ سم وعمقها ٤٥ سم."
    chunks = rag.split_text(text, size=800, overlap=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_text_is_split_into_several_chunks():
    # نص طويل من غير نهايات جمل، عشان القطع يبقى بالحجم بالظبط
    text = "abcdefghij" * 100  # ١٠٠٠ حرف
    chunks = rag.split_text(text, size=200, overlap=25)

    # ١٠٠٠ حرف، كل جزء ٢٠٠ والخطوة ١٧٥ (٢٠٠ - ٢٥) = ٦ أجزاء
    assert len(chunks) == 6
    for chunk in chunks:
        assert len(chunk) <= 200
        assert chunk == chunk.strip()


def test_consecutive_chunks_overlap():
    text = "abcdefghij" * 100
    chunks = rag.split_text(text, size=200, overlap=25)

    for previous, current in zip(chunks, chunks[1:]):
        # آخر ٢٥ حرف من الجزء اللي فات = أول ٢٥ حرف من الجزء اللي بعده
        assert current[:25] == previous[-25:]


def test_overlap_must_be_smaller_than_size():
    # لو التداخل أكبر من الحجم، الدالة لازم تفضل تتقدم ومتلفش في حلقة
    text = "x" * 500
    chunks = rag.split_text(text, size=100, overlap=100)
    assert chunks
    assert "".join(chunks)


def test_default_chunking_covers_all_the_text():
    words = " ".join(f"كلمة{i}" for i in range(600))
    chunks = rag.split_text(words)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= rag.CHUNK_SIZE
        assert chunk in words  # كل جزء مأخوذ من النص نفسه
    assert chunks[0].startswith("كلمة0")
    assert chunks[-1].endswith("كلمة599")
