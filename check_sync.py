import os
import joblib
import sqlite3

# 💡 قمنا بإضافة هذه الدوال هنا لأن ملف الـ .joblib تم بناؤه باستخدامها 
# ويجب أن يراها المترجم في نفس الملف عند عمل Load
def ir_identity_preprocessor(text):
    return text

def ir_space_tokenizer(text):
    return text.split()

# المسارات الخاصة بمشروعك
indices_dir = "D:/ir_project_indices"
db_path = "D:/ir_project_database/ir_system.db"
tfidf_path = os.path.join(indices_dir, "nq_tfidf.joblib")

print("⏳ جاري تحميل ملف الفهرس لتجربة التطابق...")
try:
    tfidf_data = joblib.load(tfidf_path)
    index_doc_ids = [str(uid) for uid in tfidf_data["doc_ids"]]
    print(f"📊 إجمالي عدد الوثائق في الفهرس (.joblib): {len(index_doc_ids)}")
    print(f"🔹 أول 5 معرفات في الفهرس (.joblib): {index_doc_ids[:5]}")
except Exception as e:
    print(f"❌ حدث خطأ أثناء تحميل الفهرس: {e}")
    exit()

print("\n⏳ جاري الاتصال بقاعدة البيانات لجلب المعرفات...")
try:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT doc_id FROM nq_documents LIMIT 5")
    db_doc_ids = [str(row[0]) for row in cursor.fetchall()]
    conn.close()
    print(f"🔸 أول 5 معرفات في قاعدة البيانات (.db): {db_doc_ids}")
except Exception as e:
    print(f"❌ حدث خطأ أثناء الاتصال بقاعدة البيانات: {e}")
    exit()

print("\n" + "="*50)
if index_doc_ids[:5] == db_doc_ids:
    print("✅ النتيجة: المعرفات متطابقة تماماً في الترتيب! المشكلة ليست هنا.")
else:
    print("❌ النتيجة: تحذير خطير! الفهرس وقاعدة البيانات غير متطابقتين في الترتيب.")
    print("هذا هو السبب في أنك تبحث عن نص ولا يظهر لك، لأن الفهرس يرى أرقاماً تختلف عن قاعدة البيانات!")
print("="*50)