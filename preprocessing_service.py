import os
import json
import re
import sys
import logging

# إجبار بايسون والمكتبة على طباعة تفاصيل التحميل وفك الضغط فوراً في الـ Terminal
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# التأكيد على بايسون لاستخدام مجلد الكاش في قرص D
os.environ['IR_DATASETS_HOME'] = 'D:/ir_datasets_cache'

import ir_datasets
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

print("⏳ 1. جاري تحميل حزم المعالجة اللغوية (NLTK)...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text_for_traditional_ir(self, text):
        text = text.lower()
        # أضفنا 0-9 داخل القوسين لكي لا يتم حذف الأرقام والتواريخ المهمة
        text = re.sub(re.compile(r'[^a-z0-9\s]'), '', text)
        tokens = word_tokenize(text)
        cleaned_tokens = [
            self.lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in self.stop_words
        ]
        return " ".join(cleaned_tokens)

def process_and_save_dataset_fully(dataset_name, output_filename):
    print(f"\n🚀 [بدء] جاري تحميل وتجهيز مجموعة: {dataset_name} بالكامل")
    
    try:
        dataset = ir_datasets.load(dataset_name)
        preprocessor = TextPreprocessor()
        
        output_dir = "D:/ir_project_processed"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"📂 تم إنشاء/فتح الملف: {output_path}")
        print("⏳ تنبيه: جاري تهيئة وقراءة ملفات المجموعة من الكاش بالكامل...")
        
        count = 0
        
        # استخدام buffering=1 لضمان الكتابة الفورية سطر بسطر لحماية الذاكرة العشوائية RAM
        with open(output_path, 'w', encoding='utf-8', buffering=1) as f:
            
            for doc in dataset.docs_iter():
                if count == 0:
                    print("\n🔥 رائع! بدأت عملية معالجة وحفظ الوثائق في قرص D الآن.")
                
                raw_text = doc.text if hasattr(doc, 'text') else getattr(doc, 'title', '') + " " + getattr(doc, 'body', '')
                cleaned_text = preprocessor.clean_text_for_traditional_ir(raw_text)
                
                record = {
                    "doc_id": doc.doc_id,
                    "raw_text": raw_text,
                    "cleaned_text": cleaned_text
                }
                
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                
                count += 1
                # طباعة التحديث كل 20 ألف وثيقة لتقليل الضغط على الـ Terminal نظراً لضخامة الداتا
                if count % 20000 == 0:
                    print(f"🔄 تم تنظيف وحفظ {count} وثيقة بنجاح...")
                    
        print(f"✅ تم الانتهاء بنجاح! إجمالي الوثائق المعالجة والمحفوظة لـ {dataset_name}: {count}")
        
    except Exception as e:
        print(f"❌ حدث خطأ غير متوقع أثناء المعالجة: {str(e)}")

if __name__ == "__main__":
    print("=== 🛠️ مرحلة معالجة وتنظيف النصوص الكاملة (إصلاح MS MARCO) ===")
    
    # 1. معالجة المجموعة الأولى بالكامل (MS MARCO ~ 8.8 مليون وثيقة)
    process_and_save_dataset_fully("msmarco-passage/dev/small", "msmarco_processed.jsonl")
    
    # 2. معالجة المجموعة الثانية (تم إيقافها لأنها اكتملت بنجاح 100% سابقاً ووفرنا وقتها)
    # process_and_save_dataset_fully("beir/nq", "nq_processed.jsonl")
    
    print("\n🎉 انتهت خدمة المعالجة الكاملة لكافة البيانات بنجاح وبأمان!")