import os
import json
import sqlite3

DB_PATH = "D:/ir_project_database/ir_system.db"

def setup_database():
    """إنشاء مجلد وملف قاعدة البيانات والجداول اللازمة للمجموعتين"""
    print("⏳ جاري تهيئة قاعدة البيانات وإنشاء الجداول المفهرسة...")
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # جدول مجموعة MS MARCO (الـ PRIMARY KEY يقوم بعمل Index تلقائي سريع جداً للـ doc_id)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS msmarco_documents (
            doc_id TEXT PRIMARY KEY,
            raw_text TEXT
        )
    ''')
    
    # جدول مجموعة Natural Questions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS nq_documents (
            doc_id TEXT PRIMARY KEY,
            raw_text TEXT
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ تم إنشاء قاعدة البيانات بنجاح.")

def import_jsonl_to_db(jsonl_path, table_name, batch_size=50000):
    """دالة احترافية لقراءة ملف الـ JSONL الضخم وحفظه في قاعدة البيانات على دفعات"""
    if not os.path.exists(jsonl_path):
        print(f"⚠️ تنبيه: الملف {jsonl_path} غير موجود، سيتم تخطي هذا الجدول.")
        return

    print(f"\n📥 بدء استيراد النصوص الأصلية إلى جدول [{table_name}]...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    batch = []
    count = 0

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            batch.append((data["doc_id"], data["raw_text"]))
            count += 1

            # عند الوصول لحجم الدفعة، نقوم بالإدخال الجماعي لضمان السرعة
            if len(batch) >= batch_size:
                cursor.executemany(f"INSERT OR REPLACE INTO {table_name} (doc_id, raw_text) VALUES (?, ?)", batch)
                conn.commit()
                print(f"🔄 تم حفظ {count} وثيقة في قاعدة البيانات...")
                batch = []

        # إدخال المتبقي من الوثائق
        if batch:
            cursor.executemany(f"INSERT OR REPLACE INTO {table_name} (doc_id, raw_text) VALUES (?, ?)", batch)
            conn.commit()

    print(f"🌟 اكتمل بنجاح! إجمالي الوثائق المحفوظة في [{table_name}]: {count}")
    conn.close()

if __name__ == "__main__":
    print("=== 🗄️ خدمة بناء وتغذية قاعدة البيانات (Database Service) ===")
    
    # 1. تهيئة قاعدة البيانات
    setup_database()
    
    # 2. استيراد نصوص MS MARCO الأصلية
    import_jsonl_to_db("D:/ir_project_processed/msmarco_processed.jsonl", "msmarco_documents")
    
    # 3. استيراد نصوص Natural Questions الأصلية
    import_jsonl_to_db("D:/ir_project_processed/nq_processed.jsonl", "nq_documents")
    
    print("\n🎉 مبروك! قاعدة البيانات جاهزة ومفهرسة تماماً لتلبية طلبات البحث الفورية.")