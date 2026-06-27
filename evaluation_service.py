import os
import math
import __main__

# تعريف الدوال التي يحتاجها joblib قبل أي استدعاء للخدمات
def ir_identity_preprocessor(text):
    return text

def ir_space_tokenizer(text):
    return text.split()

__main__.ir_identity_preprocessor = ir_identity_preprocessor
__main__.ir_space_tokenizer = ir_space_tokenizer

from retrieval_service import RetrievalService

os.environ['IR_DATASETS_HOME'] = 'D:/ir_datasets_cache'
import ir_datasets

class EvaluationService:
    def __init__(self, dataset_name="beir/nq"):
        print("\n=== 📊 تهيئة خدمة التقييم الأكاديمي الشامل (All Models) ===")
        self.dataset_name = dataset_name
        self.dataset = ir_datasets.load(dataset_name)
        self.engine = RetrievalService()
        
        print("⏳ جاري تحميل علاقات الملائمة (Qrels) كمرجع مثالي للتقييم...")
        self.qrels = {}
        for qrel in self.dataset.qrels_iter():
            if qrel.query_id not in self.qrels:
                self.qrels[qrel.query_id] = {}
            self.qrels[qrel.query_id][qrel.doc_id] = qrel.relevance
        print(f"✅ تم تحميل الإجابات النموذجية لـ {len(self.qrels)} استعلام.\n")

    def _get_dcg(self, scores):
        return sum([rel / math.log2(idx + 2) for idx, rel in enumerate(scores)])

    def calculate_metrics(self, query_id, retrieved_k, k=10):
        """حساب المقاييس لنتائج أي نموذج"""
        relevant_docs = self.qrels.get(query_id, {})
        if not relevant_docs:
            return None

        # دالة آمنة لاستخراج المعرف
        def get_doc_id(res):
            if isinstance(res, dict):
                return str(res.get("doc_id"))
            elif isinstance(res, (list, tuple)):
                return str(res[0]) if res else None
            return str(res)

        # استخراج المعرفات (نتأكد من أنها ليست None)
        retrieved_ids = []
        for res in retrieved_k[:k]:
            doc_id = get_doc_id(res)
            if doc_id:
                retrieved_ids.append(doc_id)
        
        if not retrieved_ids:
            return None

        # حساب الملائمة
        rels = [1 if doc_id in relevant_docs and relevant_docs[doc_id] > 0 else 0 for doc_id in retrieved_ids]
        
        precision = sum(rels) / len(rels) if rels else 0
        recall = sum(rels) / len(relevant_docs) if relevant_docs else 0
        
        # Average Precision (AP)
        ap = 0.0
        hits = 0
        for i, rel in enumerate(rels):
            if rel == 1:
                hits += 1
                ap += hits / (i + 1)
        total_relevant = min(len(relevant_docs), k)
        ap = ap / total_relevant if total_relevant > 0 else 0

        return {"AP": ap, "R@10": recall, "Precision@10": precision}

    def run_evaluation(self, num_test_queries=20):
        # تهيئة القاموس لجميع النماذج الخمسة
        model_names = ["TF-IDF", "BM25", "BERT", "Serial Hybrid", "Parallel Hybrid"]
        metrics_sum = {model: {"AP": 0.0, "R@10": 0.0, "Precision@10": 0.0} for model in model_names}
        
        valid_queries = 0
        queries = list(self.dataset.queries_iter())[:num_test_queries]

        print(f"🚀 بدء التقييم على عينة من {num_test_queries} استعلام...\n")

        for query in queries:
            print(f"🔄 جاري تقييم الاستعلام: {query.query_id}")
            
            # استدعاء جميع النماذج الخمسة
            res_tfidf = self.engine.search_tfidf(query.text, top_k=10, fetch_text=False)
            res_bm25 = self.engine.search_bm25(query.text, top_k=10, fetch_text=False)
            res_bert = self.engine.search_semantic_bert(query.text, top_k=10, fetch_text=False)
            res_serial = self.engine.search_hybrid_serial(query.text, intermediate_k=100, top_k=10)
            res_parallel = self.engine.search_hybrid_parallel(query.text, top_k=10)

            # حساب المقاييس لكل نموذج
            results_map = {
                "TF-IDF": res_tfidf,
                "BM25": res_bm25,
                "BERT": res_bert,
                "Serial Hybrid": res_serial,
                "Parallel Hybrid": res_parallel
            }

            for model_name, results in results_map.items():
                eval_res = self.calculate_metrics(query.query_id, results, k=10)
                if eval_res:
                    for metric, value in eval_res.items():
                        if metric in metrics_sum[model_name]:
                            metrics_sum[model_name][metric] += value

            valid_queries += 1

        # طباعة النتائج النهائية
        print("\n" + "="*60)
        print("🏆 النتائج النهائية للتقييم (متوسط المقاييس لجميع النماذج):")
        print("="*60)
        
        for model_name in model_names:
            print(f"\n🔹 محرك {model_name}:")
            sums = metrics_sum[model_name]
            for metric, total_value in sums.items():
                avg = total_value / valid_queries if valid_queries > 0 else 0
                print(f"  - {metric}: {avg:.4f}")

        print("\n" + "="*60)
        print("✅ اكتمل التقييم الشامل بنجاح!")

if __name__ == "__main__":
    evaluator = EvaluationService()
    evaluator.run_evaluation(num_test_queries=20)

