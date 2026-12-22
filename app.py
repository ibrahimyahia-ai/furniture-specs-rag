"""
app.py
======
واجهة بسيطة في المتصفح بدل الطرفية.

طريقة التشغيل:
    streamlit run app.py
"""

import streamlit as st

import rag

st.set_page_config(page_title="مساعد مواصفات الأثاث", page_icon="🛋️", layout="centered")

st.title("مساعد مواصفات الأثاث")
st.caption("اسأل بالعربي عن أي وحدة في ملفاتك، وهو يجاوب من ملفاتك بس ويقولك المصدر.")

# بنخزن الإجابة في الـ session عشان تفضل ظاهرة بعد ما الصفحة تعيد التحميل
if "result" not in st.session_state:
    st.session_state.result = None

with st.form("ask_form"):
    question = st.text_input(
        "سؤالك",
        placeholder="مثال: السرير اللي فيه عجل مقاسه كام؟",
    )
    submitted = st.form_submit_button("اسأل")

if submitted:
    if not question.strip():
        st.warning("اكتب سؤال الأول.")
    else:
        try:
            with st.spinner("بدور في ملفاتك ..."):
                st.session_state.result = rag.ask(question.strip())
        except RuntimeError as error:
            st.session_state.result = None
            st.error(str(error))
        except Exception as error:
            st.session_state.result = None
            st.error(f"حصل خطأ: {error}")

result = st.session_state.result
if result:
    st.markdown("### الإجابة")
    st.write(result["answer"])

    st.markdown("### المصادر")
    for chunk in result["sources"]:
        page = f" صفحة {chunk['page']}" if chunk["page"] else ""
        with st.expander(f"{chunk['source']}{page}"):
            st.write(chunk["text"])
