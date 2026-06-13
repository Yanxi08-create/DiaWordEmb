import os
import re
import nltk

from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from config import DISEASES

# ====================================
# 下载资源
# ====================================

nltk.download('stopwords')
nltk.download('wordnet')

# ====================================
# 停用词
# ====================================

stop_words = set(stopwords.words('english'))

medical_stopwords = {

    'background',
    'objective',
    'objectives',

    'method',
    'methods',

    'result',
    'results',

    'conclusion',
    'conclusions',

    'study',
    'studies',

    'patient',
    'patients',

    'group',
    'groups',

    'using',
    'used',

    'among',

    'however',

    'may',
    'also',

    'within',

    'analysis',
    'data',

    'finding',
    'findings',

    'included',
    'including',

    'compared',

    'based',

    'significant',
    'significantly',

    'association',
    'associated',

    'effect',

    'higher',
    'high',

    'lower',

    'level',

    'outcome',

    'factor',

    'rate',

    'model',

    'clinical',

    'care',

    'management',

    'potential',

    'related',

    'intervention',

    'individual',

    'sup',
    'sub',
    'non',

    'showed',
    'review',
    'conducted',

    'participant',
    'participants',

    'year',

    'case',
    'use',

    'mean',

    'score',

    'ratio',

    'population',

    'identified',

    'across',

    'regression',

    'change',

    'evidence',

    'strategy',

    'primary',

    'role',

    'total'
}
extra_noise_words = {

    # 作者/机构
    "author",
    "authors",
    "university",
    "department",
    "hospital",
    "college",
    "institute",
    "center",
    "centre",
    "school",

    # 国家/地区
    "china",
    "usa",
    "united",
    "state",

    # 论文结构
    "background",
    "objective",
    "method",
    "methods",
    "result",
    "results",
    "conclusion",
    "conclusions",

    # 学术模板
    "study",
    "studies",
    "analysis",
    "data",
    "information",
    "research",

    # 出版信息
    "doi",
    "pmid",
    "copyright",
    "license",

    # 学术垃圾
    "conflict",
    "interest",
    "statement",

    # 医学泛词
    "patient",
    "patients",
    "clinical",
    "group",
    "case",

    # 弱语义词
    "high",
    "low",
    "increase",
    "decrease",
    "significant",

    # 无意义词
    "used",
    "using",
    "based",
    "associated",
    "related",

}

stop_words.update(medical_stopwords)
stop_words.update(extra_noise_words)
# ====================================
# 词形还原器
# ====================================

lemmatizer = WordNetLemmatizer()

# ====================================
# 遍历所有疾病
# ====================================

for disease in DISEASES.keys():

    print(f"\n🚀 正在清洗：{disease}")

    input_path = f"data/{disease}/abstracts.txt"

    if not os.path.exists(input_path):

        print(f"❌ 文件不存在：{input_path}")
        continue

    # ====================================
    # 读取文本
    # ====================================

    with open(input_path, "r", encoding="utf-8") as f:

        text = f.read()

    print("原始字符数：", len(text))

    # ====================================
    # 分句
    # ====================================

    sentences = re.split(r'[.!?]\s+', text)

    print("句子数量：", len(sentences))

    # ====================================
    # 清洗
    # ====================================

    processed_sentences = []

    for sentence in sentences:

        # 小写化
        sentence = sentence.lower()

        # 删除数字
        sentence = re.sub(r'\d+', ' ', sentence)

        # 删除标点
        sentence = re.sub(r'[^a-z\s]', ' ', sentence)

        # 分词
        words = sentence.split()

        # 去停用词
        words = [
            w for w in words
            if w not in stop_words
        ]

        # 去短词
        words = [
            w for w in words
            if len(w) > 2
        ]

        # 词形还原
        words = [
            lemmatizer.lemmatize(w)
            for w in words
        ]

        # 删除过短句子
        if len(words) >= 3:

            processed_sentences.append(words)

    # ====================================
    # 输出示例
    # ====================================

    print("\n预处理后的句子示例：\n")

    for s in processed_sentences[:3]:
        print(s)

    # ====================================
    # 高频词统计
    # ====================================

    all_words = []

    for s in processed_sentences:
        all_words.extend(s)

    counter = Counter(all_words)

    print("\n高频词 TOP20：\n")

    for word, freq in counter.most_common(20):
        print(word, freq)

    # ====================================
    # 保存
    # ====================================

    output_path = f"data/{disease}/clean_sentences.txt"

    with open(output_path, "w", encoding="utf-8") as f:

        for sentence in processed_sentences:

            line = " ".join(sentence)

            f.write(line + "\n")

    print(f"\n✅ 已保存：{output_path}")

print("\n🎉 所有疾病清洗完成")