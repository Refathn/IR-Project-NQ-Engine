"""
============================================================
   خدمة بناء عناقيد الوثائق (Clustering Service - Build)
============================================================
الطلب الإضافي: Documents Clustering.

الفكرة: نأخذ متجهات BERT الجاهزة (nq_embeddings.bin) ونجمّع الوثائق
المتشابهة في عناقيد (clusters) عبر خوارزمية MiniBatchKMeans.

لماذا MiniBatchKMeans وليس KMeans العادي؟
- KMeans العادي يحمّل كل المتجهات (2.6 مليون × 384) في الذاكرة دفعة واحدة
  ويعالجها كاملة في كل تكرار → بطيء جداً وقد يفجّر الذاكرة.
- MiniBatchKMeans يعالج دفعات صغيرة (batches) في كل خطوة → سريع وآمن
  على الذاكرة، ومصمّم خصيصاً للبيانات الضخمة. (نفس مبدأ batch الذي
  استخدمناه في توليد المتجهات والتقييم).

المخرجات (تُحفظ في مجلد الفهارس، مضغوطة):
- nq_cluster_labels.npy : رقم العنقود لكل وثيقة (بنفس ترتيب nq_ids.txt).
- nq_cluster_centers.npy : مركز كل عنقود (متجه 384 بُعد) — يُستخدم وقت البحث.
- nq_clustering_model.joblib : النموذج كاملاً (لإعادة الاستخدام/التقييم).

طريقة التشغيل (مرة واحدة فقط، بعد بناء متجهات BERT):
    python clustering_build_service.py
============================================================
"""

import os
import time
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans

# ── الإعدادات (نفس مسارات وأبعاد مشروعك) ──
INDICES_DIR = "D:/ir_project_indices"
DATASET_NAME = "nq"
VECTOR_DIM = 384
N_CLUSTERS = 100        # عدد العناقيد (متوازن لـ 2.6 مليون وثيقة)
BATCH_SIZE = 10000      # حجم الدفعة لـ MiniBatchKMeans (آمن على الذاكرة)
RANDOM_STATE = 42       # لضمان نتائج قابلة للتكرار


def build_clusters():
    print("=" * 60)
    print(f"🧩 بناء عناقيد الوثائق عبر MiniBatchKMeans (K={N_CLUSTERS})")
    print("=" * 60)

    bin_path = os.path.join(INDICES_DIR, "nq_embeddings.bin")
    ids_path = os.path.join(INDICES_DIR, "nq_ids.txt")

    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"❌ ملف المتجهات غير موجود: {bin_path}")

    # 1. حساب عدد الوثائق من ملف المعرفات
    with open(ids_path, "r", encoding="utf-8") as f:
        num_docs = sum(1 for line in f if line.strip())
    print(f"📊 عدد الوثائق: {num_docs}")

    # 2. ربط ملف المتجهات عبر Memory-Mapping (لا نحمّله كاملاً في الذاكرة)
    embeddings = np.memmap(bin_path, dtype="float32", mode="r", shape=(num_docs, VECTOR_DIM))
    print("✅ تم ربط ملف المتجهات (Memory-Mapped) — لا ضغط على الذاكرة.")

    # 3. تهيئة النموذج
    model = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=BATCH_SIZE,
        random_state=RANDOM_STATE,
        n_init=3,           # عدد محاولات التهيئة لاختيار الأفضل
        max_iter=100,
        verbose=0
    )

    # 4. التدريب على دفعات (partial_fit) لتجنّب تحميل كل البيانات دفعة واحدة
    print(f"\n⏳ بدء التدريب على دفعات بحجم {BATCH_SIZE}...")
    t0 = time.time()
    n_batches = (num_docs + BATCH_SIZE - 1) // BATCH_SIZE
    for bi, start in enumerate(range(0, num_docs, BATCH_SIZE)):
        end = min(start + BATCH_SIZE, num_docs)
        # ننسخ الدفعة لمصفوفة عادية (np.array) لأن partial_fit لا يقبل memmap مباشرة بكفاءة
        batch = np.array(embeddings[start:end])
        model.partial_fit(batch)
        if (bi + 1) % 20 == 0 or (bi + 1) == n_batches:
            print(f"   🔄 دفعة {bi+1}/{n_batches} ({end}/{num_docs} وثيقة)")
    print(f"✅ اكتمل التدريب في {time.time()-t0:.1f} ثانية.")

    # 5. إسناد كل وثيقة لعنقودها (predict على دفعات أيضاً)
    print("\n⏳ إسناد كل وثيقة لعنقودها...")
    labels = np.empty(num_docs, dtype=np.int32)
    for start in range(0, num_docs, BATCH_SIZE):
        end = min(start + BATCH_SIZE, num_docs)
        batch = np.array(embeddings[start:end])
        labels[start:end] = model.predict(batch)
    print("✅ تم الإسناد.")

    # 6. حفظ المخرجات (مضغوطة)
    os.makedirs(INDICES_DIR, exist_ok=True)
    labels_path = os.path.join(INDICES_DIR, f"{DATASET_NAME}_cluster_labels.npy")
    centers_path = os.path.join(INDICES_DIR, f"{DATASET_NAME}_cluster_centers.npy")
    model_path = os.path.join(INDICES_DIR, f"{DATASET_NAME}_clustering_model.joblib")

    np.save(labels_path, labels)
    np.save(centers_path, model.cluster_centers_.astype("float32"))
    joblib.dump(model, model_path, compress=3)

    # 7. إحصائيات سريعة (توزيع أحجام العناقيد)
    unique, counts = np.unique(labels, return_counts=True)
    print("\n" + "=" * 60)
    print(f"🎉 اكتمل بناء العناقيد بنجاح!")
    print(f"   عدد العناقيد: {len(unique)}")
    print(f"   أكبر عنقود: {counts.max()} وثيقة | أصغر عنقود: {counts.min()} وثيقة")
    print(f"   متوسط حجم العنقود: {counts.mean():.0f} وثيقة")
    print(f"💾 حُفظت الملفات في: {INDICES_DIR}")
    print(f"   - {DATASET_NAME}_cluster_labels.npy")
    print(f"   - {DATASET_NAME}_cluster_centers.npy")
    print(f"   - {DATASET_NAME}_clustering_model.joblib")
    print("=" * 60)


if __name__ == "__main__":
    build_clusters()
