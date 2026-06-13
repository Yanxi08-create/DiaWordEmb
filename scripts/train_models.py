import os

from gensim.models import Word2Vec

# =====================================
# 数据目录
# =====================================

DATA_DIR = "data"

# =====================================
# 模型保存目录
# =====================================

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================
# 遍历所有疾病目录
# =====================================

diseases = os.listdir(DATA_DIR)

print("发现疾病：")
print(diseases)

# =====================================
# 开始训练
# =====================================

for disease in diseases:

    print("\n==========================")
    print(f"🚀 开始训练：{disease}")
    print("==========================")

    clean_file = os.path.join(
        DATA_DIR,
        disease,
        "clean_sentences.txt"
    )

    # 文件不存在
    if not os.path.exists(clean_file):

        print("❌ clean_sentences.txt 不存在")
        continue

    # =====================================
    # 读取语料
    # =====================================

    sentences = []

    with open(
        clean_file,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            words = line.strip().split()

            if len(words) > 0:
                sentences.append(words)

    print(f"✅ 读取句子数：{len(sentences)}")

    # =====================================
    # 开始训练 Word2Vec
    # =====================================

    model = Word2Vec(

        sentences=sentences,

        vector_size=200,     # 词向量维度

        window=5,            # 上下文窗口

        min_count=3,         # 最低词频

        workers=4,           # CPU线程

        sg=1,                # 1=SkipGram

        epochs=15            # 训练轮数
    )

    print("✅ 模型训练完成")

    # =====================================
    # 保存模型
    # =====================================

    model_path = os.path.join(
        MODEL_DIR,
        f"{disease}.model"
    )

    vector_path = os.path.join(
        MODEL_DIR,
        f"{disease}.vector"
    )

    model.save(model_path)

    model.wv.save_word2vec_format(
        vector_path,
        binary=False
    )

    print(f"📁 模型已保存：{model_path}")
    print(f"📁 词向量已保存：{vector_path}")

print("\n🎉 所有疾病训练完成")