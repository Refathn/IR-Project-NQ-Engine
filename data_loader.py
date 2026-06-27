import os

# 💡 حل مشكلة المساحة: نخبر بايسون أن يجعل مجلد التحميل والكاش في قرص D فوراً!
# هذا السطر يجب أن يكون في أعلى الملف تماماً قبل استيراد مكتبة ir_datasets
os.environ['IR_DATASETS_HOME'] = 'D:/ir_datasets_cache'

# الآن نستورد المكتبة بأمان، وسوف تتوجه لقرص D تلقائياً
import ir_datasets

def load_first_dataset():
    print("\n=== 1️⃣ تحميل المجموعة الأولى: MS MARCO (نسخة التقييم) ===")
    
    # سنحمل النسخة الفرعية المخصصة للتقييم (dev) لنجد فيها الاستعلامات والتقييم جاهزاً
    dataset1 = ir_datasets.load("msmarco-passage/dev/small")
    
    print(f"📊 عدد الوثائق الإجمالي للمجموعة: {dataset1.docs_count()}")
    print(f"📊 عدد الاستعلامات (Queries): {dataset1.queries_count()}")
    print(f"📊 عدد علاقات الملائمة (Qrels): {dataset1.qrels_count()}")
    
    # طباعة أول استعلام كعينة
    print("\n🎯 عينة من الاستعلامات (Queries Sample):")
    for i, query in enumerate(dataset1.queries_iter()):
        if i >= 2: break
        print(f"🆔 رقم الاستعلام: {query.query_id} | ❓ النص: {query.text}")


def load_second_dataset():
    print("\n=== 2️⃣ تحميل المجموعة الثانية: BEIR / Natural Questions ===")
    
    # تحميل المجموعة الثانية التي اتفقنا عليها
    dataset2 = ir_datasets.load("beir/nq")
    
    print(f"📊 عدد الوثائق (Documents): {dataset2.docs_count()}")
    print(f"📊 عدد الاستعلامات (Queries): {dataset2.queries_count()}")
    
    # طباعة أول وثيقة كعينة من المجموعة الثانية
    print("\n📄 عينة من وثائق المجموعة الثانية:")
    for i, doc in enumerate(dataset2.docs_iter()):
        if i >= 1: break
        print(f"🆔 رقم الوثيقة: {doc.doc_id} | 📝 النص: {doc.text[:150]}...") # طبعنا أول 150 حرف فقط


if __name__ == "__main__":
    # تشغيل الدالتين
    load_first_dataset()
    load_second_dataset()
    print("\n✅ مبروك يا صديقي! المرحلة الأولى انتهت بنجاح كامل والمجموعات جاهزة في قرص D.")