import sys
from nltk.corpus import wordnet
from spellchecker import SpellChecker

class QueryRefinementService:
    def __init__(self):
        print("⚙️ تهيئة خدمة تحسين الاستعلامات الذكية والديناميكية (Dynamic SOA)...")
        # تهيئة المصحح التلقائي المبني على Levenshtein Distance
        self.spell = SpellChecker()

        # قاموس مصغر للأخطاء الشائعة الخاصة بالمشروع (يعمل كأولوية قصوى)
        self.common_corrections = {
            "creater": "creator",
            "auther": "author",
            "whos": "who is",
            "goverment": "government",
            "befor": "before",
            "histor": "history"
        }

    def correct_spelling(self, query_text):
        """1. تصحيح الاستعلام لغوياً وإملائياً، مع حماية أسماء العلم من التحريف الخاطئ."""
        words = query_text.split()
        corrected_words = []

        for i, w in enumerate(words):
            w_lower = w.lower()

            # أ. القاموس الثابت أولاً (أعلى أولوية)
            if w_lower in self.common_corrections:
                corrected_words.append(self.common_corrections[w_lower])
                continue

            # ب. حماية أسماء العلم المحتملة: كلمة تبدأ بحرف كبير وليست أول الجملة
            # (مثل Targaryen, Westeros, Einstein) — المصحح لا يعرف أسماء العلم فيحرّفها خطأً
            if w[:1].isupper() and i > 0:
                corrected_words.append(w)
                continue

            # ج. إن كانت الكلمة معروفة أصلاً فلا حاجة لتصحيحها
            if not self.spell.unknown([w_lower]):
                corrected_words.append(w)
                continue

            # د. التصحيح الديناميكي فقط للكلمات المجهولة فعلاً (أخطاء إملائية حقيقية)
            correction = self.spell.correction(w_lower)
            corrected_words.append(correction if correction else w)

        return " ".join(corrected_words)

    def expand_with_synonyms(self, query_text, max_synonyms_per_word=1, original_weight=2):
        """2. إضافة مرادفات مع تثقيل الكلمات الأصلية لمنع انحراف الموضوع (query drift).

        original_weight: كم مرة تتكرر الكلمة الأصلية مقابل مرادفها (المرادف يظهر مرة واحدة).
        كلما زاد الوزن، بقي قصد المستخدم الأصلي مهيمناً على المرادفات المُضافة.
        """
        words = query_text.split()
        expanded_query = []

        stop_keywords = {"who", "what", "where", "when", "why", "how",
                         "the", "a", "of", "in", "on", "is", "are"}

        for word in words:
            # تثقيل: نكرّر كل كلمة أصلية بمقدار original_weight لترجح على المرادفات
            expanded_query.extend([word] * original_weight)

            # لا نوسّع كلمات الاستفهام/الوقف أو الكلمات القصيرة جداً
            if word.lower() in stop_keywords or len(word) <= 3:
                continue

            synonyms = []
            for syn in wordnet.synsets(word):
                for lemma in syn.lemmas():
                    syn_name = lemma.name().replace('_', ' ')
                    if syn_name.lower() != word.lower() and syn_name not in synonyms:
                        synonyms.append(syn_name)
                        if len(synonyms) >= max_synonyms_per_word:
                            break
                if len(synonyms) >= max_synonyms_per_word:
                    break

            # المرادف يُضاف مرة واحدة فقط (وزن أقل من الكلمة الأصلية)
            expanded_query.extend(synonyms)

        return " ".join(expanded_query)

    def refine_query(self, query_text, use_spellcheck=True, use_expansion=True,
                     original_weight=2, max_synonyms_per_word=1):
        """الدالة الرئيسية: تدمج التصحيح والتوسيع، مع مفاتيح تحكم قابلة للضبط من الواجهة.

        use_spellcheck: تشغيل/إيقاف التصحيح الإملائي.
        use_expansion: تشغيل/إيقاف توسيع المرادفات.
        ترجع كل المراحل لإتاحة عرضها بشفافية كاملة للمستخدم على الواجهة.
        """
        # المرحلة 1: التصحيح الإملائي (اختياري)
        corrected = self.correct_spelling(query_text) if use_spellcheck else query_text

        # المرحلة 2: توسيع المرادفات مع التثقيل (اختياري)
        if use_expansion:
            refined = self.expand_with_synonyms(
                corrected,
                max_synonyms_per_word=max_synonyms_per_word,
                original_weight=original_weight
            )
        else:
            refined = corrected

        return {
            "original_query": query_text,
            "corrected_query": corrected,
            "refined_query": refined,
            "spellcheck_applied": use_spellcheck,
            "expansion_applied": use_expansion
        }


if __name__ == "__main__":
    refiner = QueryRefinementService()

    print("\n=== 🧪 فحص الخدمة المستقلة (SOA Test) ===")

    r1 = refiner.refine_query("What is prgramming lnguage")
    print(f"\n❓ الأصلي: {r1['original_query']}")
    print(f"🔧 بعد التصحيح: {r1['corrected_query']}")
    print(f"🔭 بعد التوسيع (مع تثقيل): {r1['refined_query']}")

    r2 = refiner.refine_query("who created Targaryen")
    print(f"\n❓ الأصلي: {r2['original_query']}")
    print(f"🔧 بعد التصحيح (اسم العلم محمي): {r2['corrected_query']}")

    r3 = refiner.refine_query("game of thrones", use_expansion=False)
    print(f"\n❓ الأصلي: {r3['original_query']}")
    print(f"🔧 بدون توسيع: {r3['refined_query']}")