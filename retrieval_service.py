import os
import joblib
import sqlite3
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from preprocessing_service import TextPreprocessor
from query_refinement_service import QueryRefinementService

# ✅ دوال مشتركة لتجنب مشاكل joblib
def ir_identity_preprocessor(text):
    """دالة الهوية للمعالجة المسبقة - تعيد النص كما هو"""
    return text

def ir_space_tokenizer(text):
    """تقطيع النص بناءً على الفراغات"""
    return text.split()


class RetrievalService:
    def __init__(self):
        import gc  # 🔥 استيراد موديول التحكم بالذاكرة
        self.indices_dir = "D:/ir_project_indices"
        self.db_path = "D:/ir_project_database/ir_system.db"
        self.preprocessor = TextPreprocessor()
        self.refiner = QueryRefinementService()
        
        print("\n=== 🔍 جاري تشغيل ومحاذاة محرك البحث واسترجاع المعلومات المحترف ===")
        
        # 1. تحديد المعالج المستخدم لنموذج BERT
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚙️ المعالج المستخدم لتشغيل نموذج BERT: [{self.device.upper()}]")
        
        # 2. تحميل نموذج BERT
        print("⏳ جاري تحميل نموذج الذكاء الاصطناعي [all-MiniLM-L6-v2]...")
        self.bert_model = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)
        print("✅ تم تحميل نموذج BERT بنجاح.")

        # 3. تحميل الفهارس التقليدية لمجموعة NQ
        self.dataset_name = "nq"  
        print(f"⏳ جاري تحميل فهرس TF-IDF لمجموعة [{self.dataset_name.upper()}]...")
        
        tfidf_path = os.path.join(self.indices_dir, f"{self.dataset_name}_tfidf.joblib")
        
        tfidf_data = joblib.load(tfidf_path, mmap_mode='r')
        self.vectorizer = tfidf_data["vectorizer"]
        self.tfidf_matrix = tfidf_data["tfidf_matrix"]
        self.doc_ids = tfidf_data["doc_ids"]
        
        # 🔥 تفريغ الذاكرة من كائن TF-IDF المؤقت فوراً
        del tfidf_data
        gc.collect()
        
        print("✅ تم تحميل فهرس TF-IDF بنجاح (عبر مكتبة scikit-learn).")

        # 4. ربط ملف المتجهات الثنائي عبر تقنية Memory Mapping
        print("⏳ جاري ربط ملف المتجهات الثنائي عبر تقنية Memory Mapping...")
        bin_path = os.path.join(self.indices_dir, "nq_embeddings.bin")
        ids_path = os.path.join(self.indices_dir, "nq_ids.txt")
        
        with open(ids_path, 'r', encoding='utf-8') as f:
            self.embedding_doc_ids = [line.strip() for line in f if line.strip()]
            
        self.num_documents = len(self.embedding_doc_ids)
        self.vector_dim = 384
        
        self.embeddings_matrix = np.memmap(
            bin_path, 
            dtype='float32', 
            mode='r', 
            shape=(self.num_documents, self.vector_dim)
        )

        norms_path = os.path.join(self.indices_dir, f"{self.dataset_name}_embedding_norms.npy")
        if os.path.exists(norms_path):
            self.embedding_doc_norms = np.load(norms_path, mmap_mode='r')
        else:
            self.embedding_doc_norms = np.empty(self.num_documents, dtype=np.float32)
            batch_size = 10000
            for start in range(0, self.num_documents, batch_size):
                end = min(start + batch_size, self.num_documents)
                chunk = self.embeddings_matrix[start:end]
                self.embedding_doc_norms[start:end] = np.linalg.norm(chunk, axis=1)
            self.embedding_doc_norms[self.embedding_doc_norms == 0] = 1.0
            try:
                np.save(norms_path, self.embedding_doc_norms)
            except Exception:
                pass
                
        # إنشاء قاموس سريع للبحث عن فهارس الوثائق
        self.doc_id_to_idx = {str(doc_id): idx for idx, doc_id in enumerate(self.embedding_doc_ids)}

        # 5. تحميل مكونات فهرس BM25 الحالي مع حماية الذاكرة العشوائية
        print(f"⏳ جاري تحميل مكونات فهرس BM25 الحالي لمجموعة [{self.dataset_name.upper()}]...")
        bm25_path = os.path.join(self.indices_dir, f"{self.dataset_name}_bm25.joblib")
        
        # 🔥 تنظيف شامل وجبري للـ RAM قبل بدء فك ضغط كائن BM25 الضخم
        gc.collect()
        
        bm25_data = joblib.load(bm25_path, mmap_mode='r')
        self.bm25_tf_matrix = bm25_data["tf_matrix"]
        self.bm25_doc_lengths = bm25_data["doc_lengths"]
        self.bm25_avg_doc_len = bm25_data["avg_doc_len"]
        self.bm25_idf = bm25_data.get("idf", None)
        self.bm25_doc_ids = bm25_data.get("doc_ids", self.doc_ids)
        self.bm25_vectorizer = bm25_data.get("vectorizer", self.vectorizer)
        
        # 🔥 تدمير كائن القاموس المؤقت بالكامل واستدعاء الـ Garbage Collector فوراً
        del bm25_data
        gc.collect()
        
        print(f"✅ تم تحميل مكونات BM25 بنجاح! عدد الوثائق المفهرسة: [{len(self.bm25_doc_ids)}]")
        print("="*60)
        

    def prepare_query(self, query_text, use_spellcheck=True, use_expansion=False, original_weight=2):
        """تجهيز الاستعلام للمسار اللفظي (TF-IDF/BM25) مع تحكم بالتصحيح والتوسيع.

        ملاحظة: use_expansion افتراضياً False هنا لأن التوسيع التلقائي قد يضرّ أحياناً؛
        تشغيله يُترك لاختيار المستخدم من الواجهة ليجرّب أثره بنفسه.
        """
        refinement = self.refiner.refine_query(
            query_text,
            use_spellcheck=use_spellcheck,
            use_expansion=use_expansion,
            original_weight=original_weight
        )
        # نأخذ النص المُوسّع إن فُعّل التوسيع، وإلا المُصحّح فقط
        text_for_ir = refinement["refined_query"] if use_expansion else refinement["corrected_query"]
        return self.preprocessor.clean_text_for_traditional_ir(text_for_ir)

    def _fetch_raw_texts_from_db(self, matched_doc_ids):
        if not matched_doc_ids: 
            return {}
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # تحويل كافة المعرفات المطلوبة لنصوص لضمان مطابقة الـ SQLite
        str_matched_ids = [str(doc_id) for doc_id in matched_doc_ids]
        placeholders = ','.join(['?'] * len(str_matched_ids))
        
        query = f"SELECT doc_id, raw_text FROM nq_documents WHERE doc_id IN ({placeholders})"
        cursor.execute(query, str_matched_ids)
        rows = cursor.fetchall()
        conn.close()
        return {str(row[0]): row[1] for row in rows}

    def search_tfidf(self, query_text, top_k=5, fetch_text=True,
                     use_spellcheck=True, use_expansion=False, original_weight=2):
        """TF-IDF retrieval using a sparse query vector and efficient top-k selection."""
        cleaned_query = self.prepare_query(query_text, use_spellcheck=use_spellcheck,
                                           use_expansion=use_expansion, original_weight=original_weight)
        if not cleaned_query:
            return []

        query_vector = self.vectorizer.transform([cleaned_query])
        if query_vector.nnz == 0:
            return []

        scores = np.asarray(self.tfidf_matrix.dot(query_vector.T).todense()).ravel()
        if not np.any(scores):
            return []

        if top_k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        matched_results = []
        for idx in top_indices:
            if scores[idx] > 0:
                matched_results.append({
                    "doc_id": str(self.doc_ids[idx]),
                    "score": float(scores[idx])
                })

        if fetch_text and matched_results:
            db_texts = self._fetch_raw_texts_from_db([res["doc_id"] for res in matched_results])
            for res in matched_results:
                res["text"] = db_texts.get(str(res["doc_id"]), "النص مفقود")

        return matched_results

    def search_bm25(self, query_text, k1=1.5, b=0.75, top_k=5, fetch_text=True,
                    use_spellcheck=True, use_expansion=False, original_weight=2):
        """
        الخطوة 2: حساب درجات BM25 ديناميكياً عبر المصفوفات (Vectorized BM25)
        تتيح التحكم الكامل بـ k1 و b لحظياً من الواجهة دون المساس بالفهارس الجاهزة.
        """
        cleaned_query = self.prepare_query(query_text, use_spellcheck=use_spellcheck,
                                           use_expansion=use_expansion, original_weight=original_weight)
        if not cleaned_query:
            return []

        # تحويل كويري المستخدم باستخدام محول النصوص لاستخراج الكلمات ومواقعها في القاموس
        query_vector = self.bm25_vectorizer.transform([cleaned_query])
        query_term_indices = query_vector.nonzero()[1]
        
        if len(query_term_indices) == 0:
            return []

        # 1. استخراج مقاطع الأعمدة الخاصة بكلمات الاستعلام الحالية فقط لتسريع الحساب المصفوفي
        tf_subset = self.bm25_tf_matrix[:, query_term_indices].toarray()  # Shape: (num_docs, num_query_terms)
        idf_subset = self.bm25_idf[query_term_indices]                    # Shape: (num_query_terms,)

        # 2. تجهيز أطوال الوثائق كعمود متوافق مع الأبعاد (Broadcasting)
        doc_lengths = np.array(self.bm25_doc_lengths).reshape(-1, 1)      # Shape: (num_docs, 1)

        # 3. تطبيق معادلة BM25 الاحترافية مصفوفياً دفعة واحدة بدلاً من الـ Loops التقليدية
        numerator = tf_subset * (k1 + 1)
        denominator = tf_subset + k1 * (1.0 - b + b * (doc_lengths / self.bm25_avg_doc_len))
        
        # حماية رياضية من القسمة على الصفر
        denominator = np.where(denominator == 0, 1.0, denominator)

        # 4. ضرب المكونات بقيم الـ IDF المقابلة لكل كلمة في الاستعلام وثم الجمع الأفقي لكل وثيقة
        word_scores = (numerator / denominator) * idf_subset
        scores = np.sum(word_scores, axis=1)                              # Shape: (num_docs,)

        if not np.any(scores):
            return []

        # 5. استخراج الـ Top K الأعلى كفاءة وسرعة
        if top_k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        matched_results = []
        for idx in top_indices:
            if scores[idx] > 0:
                matched_results.append({
                    "doc_id": str(self.bm25_doc_ids[idx]),
                    "score": float(scores[idx])
                })

        if fetch_text and matched_results:
            db_texts = self._fetch_raw_texts_from_db([res["doc_id"] for res in matched_results])
            for res in matched_results:
                res["text"] = db_texts.get(str(res["doc_id"]), "النص مفقود")

        return matched_results

    def search_semantic_bert(self, query_text, top_k=5, fetch_text=True, return_query=False,
                             use_spellcheck=True, **kwargs):
        if not query_text.strip():
            return ([], "") if return_query else []

        # ملاحظة: BERT يستخدم النص المُصحّح فقط (لا التوسيع بالمرادفات)، لأن المرادفات
        # المكررة تشوّش المتجه الدلالي بدل أن تفيده — التوسيع مفيد للمسار اللفظي فقط.
        refinement = self.refiner.refine_query(query_text, use_spellcheck=use_spellcheck, use_expansion=False)
        clean_query = refinement["corrected_query"]

        print(f"🔍 BERT Input -> الأصلي: '{query_text}' | المصحح: '{clean_query}'")
        query_embedding = self.bert_model.encode(clean_query, convert_to_numpy=True)
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return ([], clean_query) if return_query else []

        scores = np.dot(self.embeddings_matrix, query_embedding) / (self.embedding_doc_norms * query_norm)
        if not np.any(scores):
            return ([], clean_query) if return_query else []

        if top_k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        matched_results = []
        for idx in top_indices:
            matched_results.append({"doc_id": str(self.embedding_doc_ids[idx]), "score": float(scores[idx])})

        if fetch_text and matched_results:
            db_texts = self._fetch_raw_texts_from_db([res["doc_id"] for res in matched_results])
            for res in matched_results:
                res["text"] = db_texts.get(str(res["doc_id"]), "النص مفقود")

        return (matched_results, clean_query) if return_query else matched_results

    def search_hybrid_parallel(self, query_text, rrf_constant=60, intermediate_k=100,
                                top_k=5, bm25_weight=0.5, bert_weight=0.5):
        """الهجين المتوازي: دمج نتائج BM25 و BERT عبر Weighted RRF، مع أوزان دمج قابلة للتحكم من الواجهة."""
        total_w = bm25_weight + bert_weight
        if total_w <= 0:
            bm25_weight, bert_weight = 0.5, 0.5
        else:
            bm25_weight, bert_weight = bm25_weight / total_w, bert_weight / total_w

        bm25_res = self.search_bm25(query_text, top_k=intermediate_k, fetch_text=False)
        bert_res = self.search_semantic_bert(query_text, top_k=intermediate_k, fetch_text=False)

        rrf_scores = {}

        for rank, res in enumerate(bm25_res):
            doc_id = str(res["doc_id"])
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + bm25_weight * (1.0 / (rrf_constant + rank + 1))

        for rank, res in enumerate(bert_res):
            doc_id = str(res["doc_id"])
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + bert_weight * (1.0 / (rrf_constant + rank + 1))

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        parallel_results = [{"doc_id": doc_id, "score": score} for doc_id, score in sorted_docs]

        if parallel_results:
            db_texts = self._fetch_raw_texts_from_db([res["doc_id"] for res in parallel_results])
            for res in parallel_results:
                res["text"] = db_texts.get(str(res["doc_id"]), "النص مفقود")

        return parallel_results

    def search_hybrid_serial(self, query_text, intermediate_k=100, top_k=5):
        """الهجين التسلسلي: فلترة عبر BM25 ثم إعادة ترتيب عبر BERT"""
        bm25_candidates = self.search_bm25(query_text, top_k=intermediate_k, fetch_text=False)
        if not bm25_candidates:
            return []
        
        refinement = self.refiner.refine_query(query_text)
        clean_query = refinement["corrected_query"]
        query_embedding = self.bert_model.encode(clean_query, convert_to_numpy=True)
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return []
        
        reranked_results = []
        for candidate in bm25_candidates:
            doc_id = str(candidate["doc_id"])
            matrix_idx = self.doc_id_to_idx.get(doc_id)
            if matrix_idx is not None:
                doc_vector = self.embeddings_matrix[matrix_idx]
                doc_norm = self.embedding_doc_norms[matrix_idx]
                bert_score = float(np.dot(doc_vector, query_embedding) / (doc_norm * query_norm))
                reranked_results.append({"doc_id": doc_id, "score": bert_score})
        
        reranked_results.sort(key=lambda x: x["score"], reverse=True)
        top_results = reranked_results[:top_k]
        
        if top_results:
            db_texts = self._fetch_raw_texts_from_db([res["doc_id"] for res in top_results])
            for res in top_results:
                res["text"] = db_texts.get(str(res["doc_id"]), "النص مفقود")
        
        return top_results


if __name__ == "__main__":
    engine = RetrievalService()
    query = "The creator of Game of Thrones book"
    print("\n" + "="*50 + "\n📊 لوحة الفحص التجريبية للمحركات الخمسة \n" + "="*50)
    for i, res in enumerate(engine.search_bm25(query, top_k=1)):
        print(f"📄 النص: {res['text'][:150]}...")