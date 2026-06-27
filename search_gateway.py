"""
============================================================
        خدمة البوابة المركزية (Search Gateway Service)
============================================================
الدور (مسؤولية واحدة فقط): تكون البوابة الوحيدة بين الواجهة (app.py)
ومحرك الاسترجاع (RetrievalService).

لماذا هذه الخدمة موجودة (للمقابلة)؟
- تطبيقاً لمبدأ SOA المطلوب في المشروع: فصل واضح للمسؤوليات (Separation of Concerns).
- تحقيق Loose Coupling: الواجهة لا تعرف تفاصيل المحرك الداخلية إطلاقاً،
  بل ترسل "نية البحث" (نوع النموذج + النص + المعاملات) فقط.
- نقطة تحكم مركزية واحدة: أي منطق مشترك (قياس الزمن، توحيد شكل المخرجات،
  معالجة الأخطاء) يُكتب هنا مرة واحدة بدل تكراره في الواجهة.
- قابلية الاستبدال: لو غيّرنا المحرك لاحقاً (مثلاً REST API)، نعدّل البوابة
  فقط دون لمس الواجهة.

كيف تتواصل مع باقي الخدمات (آلية التواصل)؟
- تستدعي RetrievalService عبر استدعاء دوال Python مباشر (in-process call).
- تستقبل من الواجهة طلباً مبسّطاً وتعيد نتيجة موحّدة الشكل دائماً.
============================================================
"""

import time
from retrieval_service import RetrievalService


# الأسماء الموحّدة للنماذج — الواجهة تستخدم هذه الثوابت بدل النصوص الحرفية
MODEL_TFIDF = "tfidf"
MODEL_BM25 = "bm25"
MODEL_BERT = "bert"
MODEL_HYBRID_SERIAL = "hybrid_serial"
MODEL_HYBRID_PARALLEL = "hybrid_parallel"

# قائمة النماذج المتاحة مع تسمياتها العربية للعرض (مصدر واحد للحقيقة)
AVAILABLE_MODELS = {
    MODEL_TFIDF: "TF-IDF (نموذج فضاء المتجهات VSM)",
    MODEL_BM25: "BM25 (النموذج الاحتمالي اللفظي)",
    MODEL_BERT: "BERT Semantic (الذكاء الاصطناعي الدلالي)",
    MODEL_HYBRID_SERIAL: "Serial Hybrid (الهجين التسلسلي: فلترة ثم إعادة ترتيب)",
    MODEL_HYBRID_PARALLEL: "Parallel Hybrid (الهجين المتوازي: دمج نتائج عبر RRF)",
}


class SearchGateway:
    """البوابة المركزية: واجهة موحّدة وبسيطة فوق محرك الاسترجاع."""

    def __init__(self):
        print("🚪 تهيئة البوابة المركزية (Search Gateway)...")
        # البوابة تملك مرجعاً واحداً للمحرك وتديره (تُهيّأ مرة واحدة)
        self.engine = RetrievalService()
        print("✅ البوابة جاهزة لاستقبال طلبات البحث.")

    def list_models(self):
        """ترجع قائمة النماذج المتاحة للعرض في الواجهة."""
        return AVAILABLE_MODELS

    def search(self, model, query_text, top_k=5, params=None):
        """
        نقطة الدخول الموحّدة لكل عمليات البحث.

        model: أحد ثوابت MODEL_* أعلاه.
        query_text: نص استعلام المستخدم.
        top_k: عدد النتائج المطلوبة.
        params: قاموس اختياري للمعاملات الإضافية (k1, b, الأوزان، مفاتيح التحسين...).

        ترجع دائماً قاموساً موحّد الشكل:
        {
          "model": str, "query": str, "elapsed": float,
          "count": int, "results": list, "error": str | None
        }
        """
        params = params or {}
        start = time.time()

        try:
            if not query_text or not query_text.strip():
                return self._wrap(model, query_text, start, [], error="الاستعلام فارغ.")

            results = self._dispatch(model, query_text, top_k, params)
            return self._wrap(model, query_text, start, results)

        except Exception as e:
            # البوابة تمتص الأخطاء وتعيدها بشكل منظّم بدل أن تنهار الواجهة
            return self._wrap(model, query_text, start, [], error=str(e))

    def _dispatch(self, model, query_text, top_k, params):
        """الموجّه الداخلي: يترجم اسم النموذج لاستدعاء الدالة الصحيحة بالمحرك."""
        # مفاتيح تحسين الاستعلام (مشتركة للنماذج اللفظية)
        use_spellcheck = params.get("use_spellcheck", True)
        use_expansion = params.get("use_expansion", False)
        original_weight = params.get("original_weight", 2)
        # fetch_text=False يتخطّى جلب نصوص الوثائق من قاعدة البيانات (يُستخدم في التقييم للتسريع)
        fetch_text = params.get("fetch_text", True)

        if model == MODEL_TFIDF:
            return self.engine.search_tfidf(
                query_text, top_k=top_k, fetch_text=fetch_text,
                use_spellcheck=use_spellcheck, use_expansion=use_expansion,
                original_weight=original_weight
            )

        if model == MODEL_BM25:
            return self.engine.search_bm25(
                query_text, top_k=top_k, fetch_text=fetch_text,
                k1=params.get("k1", 1.5), b=params.get("b", 0.75),
                use_spellcheck=use_spellcheck, use_expansion=use_expansion,
                original_weight=original_weight
            )

        if model == MODEL_BERT:
            res = self.engine.search_semantic_bert(
                query_text, top_k=top_k, fetch_text=fetch_text, use_spellcheck=use_spellcheck
            )
            # BERT قد ترجع tuple عند return_query=True؛ نوحّد الشكل دائماً للقائمة
            return res[0] if isinstance(res, tuple) else res

        if model == MODEL_HYBRID_SERIAL:
            return self.engine.search_hybrid_serial(
                query_text, intermediate_k=params.get("intermediate_k", 100), top_k=top_k
            )

        if model == MODEL_HYBRID_PARALLEL:
            return self.engine.search_hybrid_parallel(
                query_text,
                rrf_constant=params.get("rrf_constant", 60),
                intermediate_k=params.get("intermediate_k", 100),
                top_k=top_k,
                bm25_weight=params.get("bm25_weight", 0.5),
                bert_weight=params.get("bert_weight", 0.5)
            )

        raise ValueError(f"نموذج غير معروف: '{model}'")

    def refine_preview(self, query_text, use_spellcheck=True, use_expansion=False, original_weight=2):
        """تمرير شفاف لمراحل تحسين الاستعلام (لعرضها في الواجهة)."""
        return self.engine.refiner.refine_query(
            query_text, use_spellcheck=use_spellcheck,
            use_expansion=use_expansion, original_weight=original_weight
        )

    @staticmethod
    def _wrap(model, query, start, results, error=None):
        """تغليف موحّد لكل المخرجات — شكل ثابت تعتمد عليه الواجهة دائماً."""
        return {
            "model": model,
            "query": query,
            "elapsed": time.time() - start,
            "count": len(results),
            "results": results,
            "error": error,
        }


# ── تشغيل واختبار الخدمة بشكل مستقل (تحقيقاً لمتطلب: كل خدمة قابلة للاختبار وحدها) ──
if __name__ == "__main__":
    print("=== 🧪 اختبار البوابة المركزية بشكل مستقل ===")
    gateway = SearchGateway()

    test_query = "The creator of Game of Thrones book"
    print(f"\n🔍 استعلام تجريبي: '{test_query}'")

    for model_key in AVAILABLE_MODELS:
        response = gateway.search(model_key, test_query, top_k=1)
        status = f"❌ خطأ: {response['error']}" if response["error"] else f"✅ {response['count']} نتيجة في {response['elapsed']:.3f}s"
        print(f"  [{model_key:16}] {status}")