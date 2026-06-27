import streamlit as st
import time
from search_gateway import SearchGateway, AVAILABLE_MODELS

# ========================================================
# 🛠️ حماية وحل مشكلة AttributeError الخاصة بـ joblib ونظام الـ Unpickling
import __main__

def ir_identity_preprocessor(text):
    return text

def ir_space_tokenizer(text):
    return text.split()

__main__.ir_identity_preprocessor = ir_identity_preprocessor
__main__.ir_space_tokenizer = ir_space_tokenizer
# ========================================================

st.set_page_config(
    page_title="محرك البحث واسترجاع المعلومات الذكي",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 🚪 تهيئة البوابة المركزية (هي بدورها تُهيّئ المحرك مرة واحدة فقط)
@st.cache_resource
def get_gateway():
    return SearchGateway()

with st.spinner("⏳ جاري تحميل البوابة المركزية والفهارس المليونية... برجاء الانتظار..."):
    gateway = get_gateway()

st.markdown("""
    <style>
    .reportview-container .main .block-container{ max-width: 95%; }
    h1, h2, h3, p, label, .stSelectbox, .stSlider {
        text-align: right;
        direction: rtl;
    }
    .result-card {
        background-color: #f9f9f9;
        padding: 15px;
        border-radius: 10px;
        border-right: 5px solid #4A90E2;
        margin-bottom: 15px;
        direction: rtl;
    }
    .score-badge {
        background-color: #4A90E2;
        color: white;
        padding: 2px 8px;
        border-radius: 5px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🔍 محرك البحث المحترف واسترجاع المعلومات (SOA Architecture)")
st.subheader("لوحة التحكم التفاعلية للمجموعات المليونية - 2026")
st.write("---")

# ── الشريط الجانبي ──
st.sidebar.markdown("<h2 style='text-align: right;'>⚙️ لوحة التحكم والمعاملات</h2>", unsafe_allow_html=True)

dataset_choice = st.sidebar.selectbox(
    "📂 اختر مجموعة البيانات المستهدفة:",
    ("Natural Questions (NQ) - 2.6M Docs", "MS MARCO (Passage Dev)")
)

st.sidebar.write("---")

# معاملات BM25
st.sidebar.markdown("<h4 style='text-align: right;'>🎯 معاملات ضبط BM25</h4>", unsafe_allow_html=True)
k1 = st.sidebar.slider("المعامل k1 (تحكم بتشبع التكرار):", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
b = st.sidebar.slider("المعامل b (عقوبة طول الوثيقة):", min_value=0.1, max_value=1.0, value=0.75, step=0.05)

st.sidebar.write("---")
# أوزان الدمج الهجين المتوازي
st.sidebar.markdown("<h4 style='text-align: right;'>⚖️ أوزان الدمج الهجين المتوازي (Parallel Fusion)</h4>", unsafe_allow_html=True)
bm25_weight = st.sidebar.slider("وزن BM25 في الدمج:", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
bert_weight = st.sidebar.slider("وزن BERT في الدمج:", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
rrf_constant = st.sidebar.slider("ثابت RRF (k):", min_value=10, max_value=100, value=60, step=5)

st.sidebar.write("---")
# تحسين الاستعلام
st.sidebar.markdown("<h4 style='text-align: right;'>🔧 تحسين الاستعلام (Query Refinement)</h4>", unsafe_allow_html=True)
use_spellcheck = st.sidebar.checkbox("✍️ تفعيل التصحيح الإملائي", value=True)
use_expansion = st.sidebar.checkbox("🔭 تفعيل توسيع المرادفات (للنماذج اللفظية)", value=False)
original_weight = st.sidebar.slider(
    "⚖️ وزن تثقيل الكلمة الأصلية مقابل المرادف:",
    min_value=1, max_value=4, value=2, step=1,
    help="كم مرة تتكرر الكلمة الأصلية مقابل المرادف. أعلى = قصد المستخدم أقوى."
)

st.sidebar.write("---")
st.sidebar.info("💡 تم تصميم هذا النظام وفق معيار SOA: الواجهة تتواصل عبر البوابة المركزية فقط، دون معرفة تفاصيل المحرك.")

# تجميع المعاملات في قاموس واحد يُمرّر للبوابة
def build_params():
    return {
        "k1": k1, "b": b,
        "bm25_weight": bm25_weight, "bert_weight": bert_weight,
        "rrf_constant": rrf_constant, "intermediate_k": 100,
        "use_spellcheck": use_spellcheck, "use_expansion": use_expansion,
        "original_weight": original_weight,
    }

# خريطة من الاسم المعروض إلى مفتاح النموذج (نعكس قاموس البوابة)
LABEL_TO_KEY = {label: key for key, label in AVAILABLE_MODELS.items()}

tab1, tab2 = st.tabs(["🎯 بحث مخصص بخوارزمية محددة", "📊 لوحة المقارنة الحية المتوازية"])

# ========== التبويب الأول ==========
with tab1:
    st.markdown("<h3 style='text-align: right;'>🔍 استعلام مخصص ونماذج التمثيل</h3>", unsafe_allow_html=True)

    search_label = st.selectbox(
        "🧠 اختر نموذج التمثيل (Representation Model):",
        list(AVAILABLE_MODELS.values())
    )
    search_model_key = LABEL_TO_KEY[search_label]

    query_text = st.text_input("❓ اكتب استعلامك باللغة الطبيعية هنا:", key="single_query",
                               placeholder="مثال: The creator of Game of Thrones book")
    top_k = st.number_input("🔢 عدد الوثائق المسترجعة المطلوبة (Top-K):", min_value=1, max_value=20, value=5)

    if st.button("🚀 تشغيل محرك الاسترجاع", key="btn_single"):
        if not query_text.strip():
            st.warning("⚠️ فضلاً، أدخل نص الاستعلام أولاً.")
        elif dataset_choice == "MS MARCO (Passage Dev)":
            st.error("❌ تم اقتصار التفعيل حالياً على مجموعة NQ (2.6 مليون وثيقة).")
        else:
            # عرض شفاف لمراحل تحسين الاستعلام (عبر البوابة)
            preview = gateway.refine_preview(query_text, use_spellcheck=use_spellcheck,
                                             use_expansion=use_expansion, original_weight=original_weight)
            with st.expander("🔧 مراحل تحسين الاستعلام (Query Refinement)", expanded=True):
                st.write(f"**الاستعلام الأصلي:** `{preview['original_query']}`")
                if use_spellcheck:
                    st.write(f"**بعد التصحيح الإملائي:** `{preview['corrected_query']}`")
                else:
                    st.caption("التصحيح الإملائي: ❌ مُعطّل")
                if use_expansion:
                    st.write(f"**بعد توسيع المرادفات (تثقيل ×{original_weight}):** `{preview['refined_query']}`")
                else:
                    st.caption("توسيع المرادفات: ❌ مُعطّل")

            # 🚪 كل البحث يمر عبر البوابة المركزية فقط
            response = gateway.search(search_model_key, query_text, top_k=top_k, params=build_params())

            if response["error"]:
                st.error(f"❌ حدث خطأ أثناء البحث: {response['error']}")
            else:
                if search_model_key == "hybrid_parallel":
                    st.info(f"⚖️ أوزان الدمج → BM25: {bm25_weight:.2f} | BERT: {bert_weight:.2f} | ثابت RRF: {rrf_constant}")
                st.success(f"⚡ اكتمل الاسترجاع في {response['elapsed']:.4f} ثانية. عدد النتائج: {response['count']}")

                for idx, res in enumerate(response["results"]):
                    st.markdown(f"""
                    <div class="result-card">
                        <h5>📄 وثيقة مسترجعة رقم {idx+1} | <span class="score-badge">السكور: {res['score']:.4f}</span></h5>
                        <p><b>معرف الوثيقة (Doc ID):</b> <code>{res['doc_id']}</code></p>
                        <p style="text-align: left; direction: ltr; background-color: #fff; padding: 10px; border-radius: 5px;">{res.get('text','(no text)')}</p>
                    </div>
                    """, unsafe_allow_html=True)

# ========== التبويب الثاني ==========
with tab2:
    st.markdown("<h3 style='text-align: right;'>⚖️ لوحة المقارنة الفورية بين المحركات</h3>", unsafe_allow_html=True)
    st.write("اكتب الاستعلام لتشغيل المحركات معاً ومقارنة النتائج:")

    comp_query = st.text_input("❓ استعلام المقارنة الحية:", key="comp_query",
                               placeholder="مثال: The creator of Game of Thrones book")

    if st.button("📊 ابدأ المقارنة الفورية", key="btn_comp"):
        if not comp_query.strip():
            st.warning("⚠️ فضلاً، أدخل نص استعلام المقارنة أولاً.")
        else:
            with st.spinner("⏳ جاري استدعاء المحركات عبر البوابة..."):
                params = build_params()
                # كل المحركات تُستدعى عبر البوابة بنفس الواجهة الموحّدة
                resp_bm25 = gateway.search("bm25", comp_query, top_k=2, params=params)
                resp_bert = gateway.search("bert", comp_query, top_k=2, params=params)
                resp_hybrid = gateway.search("hybrid_parallel", comp_query, top_k=2, params=params)

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown("<h4 style='text-align: center; color: #E67E22;'>1️⃣ BM25 الحرفي</h4>", unsafe_allow_html=True)
                    for r in resp_bm25["results"]:
                        st.markdown(f"""
                        <div class="result-card" style="border-right-color: #E67E22;">
                            <h5>Doc ID: <code>{r['doc_id']}</code> <span class="score-badge" style="background-color: #E67E22;">Score: {r['score']:.2f}</span></h5>
                            <p style="text-align: left; direction: ltr; font-size: 13px;">{r.get('text','(no text)')}</p>
                        </div>
                        """, unsafe_allow_html=True)

                with col2:
                    st.markdown("<h4 style='text-align: center; color: #9B59B6;'>2️⃣ BERT الدلالي</h4>", unsafe_allow_html=True)
                    for r in resp_bert["results"]:
                        st.markdown(f"""
                        <div class="result-card" style="border-right-color: #9B59B6;">
                            <h5>Doc ID: <code>{r['doc_id']}</code> <span class="score-badge" style="background-color: #9B59B6;">Score: {r['score']:.4f}</span></h5>
                            <p style="text-align: left; direction: ltr; font-size: 13px;">{r.get('text','(no text)')}</p>
                        </div>
                        """, unsafe_allow_html=True)

                with col3:
                    st.markdown("<h4 style='text-align: center; color: #2ECC71;'>3️⃣ الهجين المتوازي (RRF)</h4>", unsafe_allow_html=True)
                    st.caption(f"⚖️ BM25: {bm25_weight:.2f} | BERT: {bert_weight:.2f} | RRF k={rrf_constant}")
                    for r in resp_hybrid["results"]:
                        st.markdown(f"""
                        <div class="result-card" style="border-right-color: #2ECC71;">
                            <h5>Doc ID: <code>{r['doc_id']}</code> <span class="score-badge" style="background-color: #2ECC71;">RRF: {r['score']:.5f}</span></h5>
                            <p style="text-align: left; direction: ltr; font-size: 13px;">{r.get('text','(no text)')}</p>
                        </div>
                        """, unsafe_allow_html=True)