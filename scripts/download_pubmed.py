from Bio import Entrez
import os
import time
import re

from config import DISEASES

# =====================================
# PubMed 配置
# =====================================

Entrez.email = "2890103831@qq.com"

START_YEAR = 2018
END_YEAR = 2025

PAPER_NUM = 3000
BATCH_SIZE = 200

# =====================================
# 创建 data 目录
# =====================================

os.makedirs("data", exist_ok=True)

# =====================================
# 开始循环下载
# =====================================

for folder_name, keyword in DISEASES.items():

    print("\n==============================")
    print(f"🚀 开始下载：{folder_name}")
    print("==============================")

    # ---------------------------------
    # 创建疾病目录
    # ---------------------------------

    disease_dir = f"data/{folder_name}"

    os.makedirs(disease_dir, exist_ok=True)

    # ---------------------------------
    # PubMed 查询
    # ---------------------------------

    query = (
        f"{keyword}[Title/Abstract] "
        f"AND {START_YEAR}:{END_YEAR}[dp]"
    )

    print("🔍 搜索 PubMed...")

    try:

        handle = Entrez.esearch(
            db="pubmed",
            term=query,
            retmax=PAPER_NUM
        )

        record = Entrez.read(handle)

        ids = record["IdList"]

        handle.close()

        print(f"✅ 找到 {len(ids)} 篇文献")

    except Exception as e:

        print(f"❌ 搜索失败：{e}")
        continue

    # ---------------------------------
    # 下载摘要
    # ---------------------------------

    all_abstracts = []

    for i in range(0, len(ids), BATCH_SIZE):

        batch_ids = ids[i:i + BATCH_SIZE]

        print(
            f"📥 下载第 {i // BATCH_SIZE + 1} 批"
        )

        success = False

        # 重试机制
        for retry in range(3):

            try:

                handle = Entrez.efetch(
                    db="pubmed",
                    id=batch_ids,
                    rettype="xml",
                    retmode="xml"
                )

                papers = Entrez.read(handle)

                handle.close()

                # 提取 abstract
                for article in papers["PubmedArticle"]:

                    try:

                        abstract_list = article[
                            "MedlineCitation"
                        ]["Article"]["Abstract"]["AbstractText"]

                        abstract = " ".join(
                            str(x)
                            for x in abstract_list
                        )

                        # 清理多余空格
                        abstract = re.sub(
                            r"\s+",
                            " ",
                            abstract
                        ).strip()

                        if len(abstract) > 50:

                            all_abstracts.append(
                                abstract
                            )

                    except:
                        continue

                success = True
                break

            except Exception as e:

                print(
                    f"⚠️ 第 {retry+1} 次失败：{e}"
                )

                time.sleep(5)

        if not success:

            print("❌ 本批下载失败，跳过")

        # 防止限流
        time.sleep(1)

    # ---------------------------------
    # 保存摘要
    # ---------------------------------

    save_path = (
        f"{disease_dir}/abstracts.txt"
    )

    with open(
        save_path,
        "w",
        encoding="utf-8"
    ) as f:

        for abs_text in all_abstracts:

            f.write(abs_text + "\n")

    print(
        f"\n✅ {folder_name} 下载完成"
    )

    print(
        f"📄 共保存 {len(all_abstracts)} 篇摘要"
    )

    print(
        f"📁 文件位置：{save_path}"
    )

print("\n🎉 所有疾病下载完成")