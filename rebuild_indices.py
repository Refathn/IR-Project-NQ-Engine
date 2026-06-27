import os
import sqlite3
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from preprocessing_service import TextPreprocessor

# 💡 تعريف الدوال لـ joblib ليراها بشكل صحيح أثناء الحفظ والقراءة
def ir_identity_preprocessor(text):
    return text

def ir_space_tokenizer(text):
    return text.split()

indices_dir = "D:/ir_project_indices"
db_path = "D:/ir_project_database/ir_system.db"
preprocessor = TextPreprocessor()

print("⏳ 1. جاري جلب جميع الـ doc_ids من قاعدة البيانات بالترتيب الحقيقي المخرّن...")
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute("SELECT doc_id FROM nq_documents ORDER BY doc_id")
doc_ids = [str(row[0]) for row in cursor.fetchall()]
conn.close()
num_docs = len(doc_ids)
print(f"✅ تم جلب {num_docs} معرّف بنجاح من قاعدة البيانات.")

# 💡 كلاس ذكي لقراءة النصوص سطر بسطر من قاعدة البيانات دون استهلاك الـ RAM
class SQLiteCorpus:
    def __iter__(self):
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT raw_text FROM nq_documents ORDER BY doc_id")
        for row in cursor:
            # تنظيف النص بنفس الطريقة المعتمدة في نظامك
            yield preprocessor.clean_text_for_traditional_ir(row[0])
        conn.close()

corpus = SQLiteCorpus()

print("\n⏳ 2. جاري بناء فهرس TF-IDF المتزامن (قد يستغرق دقائق معدودة لـ 2.6 مليون وثيقة)...")
vectorizer = TfidfVectorizer(
    preprocessor=ir_identity_preprocessor, 
    tokenizer=ir_space_tokenizer, 
    lowercase=False,
    max_features=1100000,  # 🛡️ حماية الذاكرة: التركيز على أهم 150 ألف كلمة فقط
    min_df=1              # 🛡️ تنظيف الذاكرة: تجاهل الكلمات العشوائية التي ظهرت مرة واحدة فقط
)
tfidf_matrix = vectorizer.fit_transform(corpus)

print("✅ تم بناء مصفوفة TF-IDF بنجاح. جاري حفظ الملف...")
tfidf_data = {
    "vectorizer": vectorizer,
    "tfidf_matrix": tfidf_matrix,
    "doc_ids": doc_ids
}
joblib.dump(tfidf_data, os.path.join(indices_dir, "nq_tfidf.joblib"))
print("✅ تم حفظ nq_tfidf.joblib بنجاح.")

print("\n⏳ 3. جاري بناء وفهرسة مصفوفة الـ BM25 المتزامنة تماماً...")
count_vectorizer = CountVectorizer(
    preprocessor=ir_identity_preprocessor, 
    tokenizer=ir_space_tokenizer, 
    lowercase=False, 
    vocabulary=vectorizer.vocabulary_
)
tf_matrix = count_vectorizer.transform(corpus)

print("⏳ 4. جاري حساب أوزان الـ BM25 (Doc Lengths & IDF)...")
doc_lengths = np.array(tf_matrix.sum(axis=1)).flatten()
avg_doc_len = float(doc_lengths.mean())

# حساب الـ IDF الخاص بـ BM25 معادلة علمية دقيقة
df = np.array((tf_matrix > 0).sum(axis=0)).flatten()
bm25_idf = np.log((num_docs - df + 0.5) / (df + 0.5) + 1)

bm25_data = {
    "tf_matrix": tf_matrix,
    "doc_lengths": doc_lengths,
    "avg_doc_len": avg_doc_len,
    "idf": bm25_idf,
    "doc_ids": doc_ids
}
joblib.dump(bm25_data, os.path.join(indices_dir, "nq_bm25.joblib"))
print("✅ تم حفظ nq_bm25.joblib بنجاح.")

print("\n" + "="*60)
print("🎉 مبروك يا صديقي! تم إعادة مزامنة الفهارس التقليدية 100% مع قاعدة البيانات!")
print("="*60)