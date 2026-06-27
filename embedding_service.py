import os
import json
import gc
import torch
import numpy as np
from sentence_transformers import SentenceTransformer

def build_dense_embeddings_nq_resumable(chunk_size=50000, batch_size=64):
    """بناء فهرس متجهات NQ مع ميزة الإصلاح الذكي والاستئناف بعد امتلاء القرص"""
    input_path = os.path.join("D:/ir_project_processed", "nq_processed.jsonl")
    indices_dir = "D:/ir_project_indices"
    os.makedirs(indices_dir, exist_ok=True)
    
    bin_path = os.path.join(indices_dir, "nq_embeddings.bin")
    ids_path = os.path.join(indices_dir, "nq_ids.txt")
    
    if not os.path.exists(input_path):
        print(f"⚠️ خطأ: الملف nq_processed.jsonl غير موجود!")
        return

    print(f"\n=== 🧠 خدمة توليد المتجهات ذاتية الإصلاح (Self-Healing Embedding) ===")
    
    # 1. حساب عدد الوثائق السليمة تماماً من ملف المعرفات
    processed_count = 0
    if os.path.exists(ids_path):
        with open(ids_path, 'r', encoding='utf-8') as f_ids:
            processed_count = sum(1 for _ in f_ids)
            
    if processed_count > 0:
        print(f"🔄 تم كشف جلسة سابقة! تم تأمين [{processed_count}] وثيقة بنجاح مسبقاً.")
        
        # 🛠️ حماية الذكاء الاصطناعي: إصلاح ومحاذاة الملف الثنائي في حال حدوث تحطم سابق
        if os.path.exists(bin_path):
            expected_size = processed_count * 384 * 4  # كل وثيقة تستهلك 384 فلتر * 4 بايت
            current_size = os.path.getsize(bin_path)
            
            if current_size != expected_size:
                print(f"🛠️ تنبيه: تم رصد بايتات غير مكتملة بسبب امتلاء القرص ({current_size} بايت).")
                print(f"⏳ جاري إصلاح الملف وقص الزيادات ليعود للمحاذاة السليمة ({expected_size} بايت)...")
                with open(bin_path, 'r+b') as f_bin_fix:
                    f_bin_fix.truncate(expected_size)
                print("✅ تم إصلاح الملف الثنائي وتطهيره بنجاح!")
                
        print(f"🚀 سيتم استئناف العمل فوراً من الوثيقة رقم [{processed_count + 1}]...")
    else:
        print("🆕 بدء جلسة معالجة جديدة بالكامل لكامل الـ 2.6 مليون وثيقة.")

    # 2. إعدادات المعالج
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(os.cpu_count())
    
    print(f"🖥️ الجهاز المستخدم: [{device.upper()}] | حجم الدفعة: {batch_size}")
    print("⏳ جاري تحميل نموذج Sentence-BERT...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    
    # 3. الاستئناف والقراءة بطريقة التدفق السريع
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(bin_path, 'ab') as f_bin, \
         open(ids_path, 'a', encoding='utf-8') as f_ids:
        
        # تخطي الأسطر المنجزة سابقاً
        for _ in range(processed_count):
            next(f_in, None)
            
        chunk_texts = []
        chunk_ids = []
        global_counter = processed_count
        
        print("📖 جاري متابعة معالجة وثائق المجموعة الشاملة...")
        for line in f_in:
            data = json.loads(line)
            chunk_texts.append(data["raw_text"])
            chunk_ids.append(data["doc_id"])
            
            if len(chunk_texts) == chunk_size:
                global_counter += len(chunk_texts)
                
                embeddings = model.encode(chunk_texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
                f_bin.write(embeddings.tobytes())
                f_ids.write("\n".join(chunk_ids) + "\n")
                
                print(f"💾 تم حفظ وتأمين الدفعة بنجاح. الإجمالي المنجز الآن: {global_counter} وثيقة.")
                
                chunk_texts.clear()
                chunk_ids.clear()
                del embeddings
                gc.collect()

        # الدفعة الأخيرة المتبقية
        if chunk_texts:
            global_counter += len(chunk_texts)
            embeddings = model.encode(chunk_texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
            f_bin.write(embeddings.tobytes())
            f_ids.write("\n".join(chunk_ids) + "\n")
            print(f"💾 تم حفظ الدفعة الأخيرة بنجاح. إجمالي المشروع المكتمل: {global_counter} وثيقة.")
            del embeddings
            gc.collect()

    print(f"\n🌟 نجاح ساحق! تم اكتمال بناء وتأمين فهرس الذكاء الاصطناعي لكامل مجموعة NQ!")
    print("="*60)

if __name__ == "__main__":
    build_dense_embeddings_nq_resumable()