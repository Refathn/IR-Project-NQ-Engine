import os
import json
import joblib
import gc
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

# 💡 تم نقل هذه الدوال إلى المستوى العام (Global Level) لكي تتمكن مكتبة joblib من حفظها بنجاح دون أي أخطاء
def ir_identity_preprocessor(text):
    """دالة الهوية للمعالجة المسبقة: تعيد النص كما هو لأننا نظفناه مسبقاً"""
    return text

def ir_space_tokenizer(text):
    """تقطيع النص بناءً على الفراغات فقط، تلبية لشرط المدرسة واعتماَداً على تنظيفنا المسبق"""
    return text.split()


def process_dataset_streaming(dataset_name, processed_filename):
    input_path = os.path.join("D:/ir_project_processed", processed_filename)
    indices_dir = "D:/ir_project_indices"
    os.makedirs(indices_dir, exist_ok=True)
    
    if not os.path.exists(input_path):
        print(f"⚠️ الملف {processed_filename} غير موجود، سيتم التخطي.")
        return

    print(f"\n=== 🚀 بدء فهرسة المجموعة المليونية: {dataset_name} ===")
    
    # 1. استخراج معرفات الوثائق فقط
    print("🆔 جاري جمع معرفات الوثائق (Doc IDs)...")
    doc_ids = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            doc_ids.append(json.loads(line)["doc_id"])
            
    # 2. دالة توليد النصوص (Generator) لقراءة الملف سطر بسطر لحماية الـ RAM
    def stream_clean_text():
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                yield json.loads(line)["cleaned_text"]

    # 3. بناء مصفوفة التكرارات الأساسية (Term Frequency Matrix)
    print("📐 جاري بناء مصفوفة التكرارات (TF) عبر الـ Streaming...")
    vectorizer = CountVectorizer(
        lowercase=False,
        preprocessor=ir_identity_preprocessor, # استخدام الدالة العامة المسمّاة وقابلة للحفظ
        tokenizer=ir_space_tokenizer,         # استخدام الدالة العامة المسمّاة وقابلة للحفظ
        max_features=100000                   # تحديد أفضل 100 ألف كلمة لحماية الـ RAM وضمان الكفاءة
    )
    
    # توليد مصفوفة التكرارات
    tf_matrix = vectorizer.fit_transform(stream_clean_text())
    
    # 4. حساب أطوال الوثائق مباشرة من المصفوفة الرياضية المحسنة
    print("⏱️ جاري حساب إحصائيات أطوال الوثائق لمحرك BM25...")
    doc_lengths = np.array(tf_matrix.sum(axis=1)).flatten().astype(np.int32)
    avg_doc_len = float(np.mean(doc_lengths))

    # 5. بناء وتحويل مصفوفة الـ TF-IDF المشتقة
    print("📐 جاري توليد مصفوفة الـ TF-IDF...")
    transformer = TfidfTransformer()
    tfidf_matrix = transformer.fit_transform(tf_matrix)
    
    # 6. حفظ ملف الـ TF-IDF الجاهز للـ VSM
    tfidf_data = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "doc_ids": doc_ids
    }
    tfidf_output_path = os.path.join(indices_dir, f"{dataset_name}_tfidf.joblib")
    joblib.dump(tfidf_data, tfidf_output_path, compress=3)
    print(f"💾 تم حفظ فهرس TF-IDF بنجاح في: {tfidf_output_path}")
    
    # 7. حفظ ملف الـ BM25 الرياضي (المصفوفة + الإحصائيات اللازمة للحساب الديناميكي لـ k1 و b)
    bm25_data = {
        "tf_matrix": tf_matrix,
        "doc_lengths": doc_lengths,
        "avg_doc_len": avg_doc_len,
        "idf": transformer.idf_,
        "doc_ids": doc_ids
    }
    bm25_output_path = os.path.join(indices_dir, f"{dataset_name}_bm25.joblib")
    joblib.dump(bm25_data, bm25_output_path, compress=3)
    print(f"💾 تم حفظ فهرس BM25 الرياضي بنجاح في: {bm25_output_path}")
    
    # تنظيف الذاكرة العشوائية فوراً بعد الانتهاء
    del tf_matrix, tfidf_matrix, doc_ids, doc_lengths, vectorizer, transformer
    gc.collect()
    print(f"✨ اكتملت عملية الفهرسة الآمنة لمجموعة {dataset_name} وتم تفريغ الذاكرة.")
    print("="*60)

if __name__ == "__main__":
    print("=== 📐 خدمة الفهرسة التقليدية المتقدمة (Big Data Indexing Service) ===")
    
    # تشغيل الفهرسة الآمنة للمجموعة الأولى (MS MARCO)
    process_dataset_streaming("msmarco", "msmarco_processed.jsonl")
    
    # تشغيل الفهرسة الآمنة للمجموعة الثانية (Natural Questions)
    process_dataset_streaming("nq", "nq_processed.jsonl")
    
    print("\n🎉 مبروك! تم بناء وحفظ فهارس TF-IDF و BM25 المليونية بنجاح ساحق وبأمان تّام للذاكرة!")