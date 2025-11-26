import psycopg2
import json
from dashscope import TextEmbedding, Generation
from http import HTTPStatus

import os
from dotenv import load_dotenv

load_dotenv()

# 配置 (与入库脚本保持一致)
DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT")
}
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

class KnowledgeCalculator:
    def __init__(self):
        self.conn = psycopg2.connect(**DB_CONFIG)
        # 权重配置：语义向量占 60%，关键词匹配占 40%
        # 对于医疗场景，需要平衡语义相似性和精确关键词匹配
        # 特别是对于治疗方案等专有名词，关键词匹配更重要
        self.VECTOR_WEIGHT = 0.6
        self.KEYWORD_WEIGHT = 0.4

    def _get_embedding(self, text):
        """生成查询向量 (Text-Embedding-v4)"""
        try:
            resp = TextEmbedding.call(
                model="text-embedding-v4",
                api_key=DASHSCOPE_API_KEY,
                input=text,
                dimension=1536
            )
            if resp.status_code == HTTPStatus.OK:
                return resp.output['embeddings'][0]['embedding']
        except Exception as e:
            print(f"Embedding Error: {e}")
        return None



    def search_related_knowledge(self, query_entity, top_k=15):
        """
        核心计算函数：输入实体，返回关联知识 (经典排序模式)
        """
        # 1. 准备向量
        query_vec = self._get_embedding(query_entity)
        if not query_vec:
            return []

        # 2. 执行混合检索 SQL
        # 逻辑：
        # - 从数据库召回200个候选，确保召回率
        # - 使用混合分数（向量+关键词）和奖励分进行排序
        candidate_limit = 200 

        sql = """
        WITH vector_search AS (
            SELECT "ID", title, abstract, knowledge_type,
                   1 - (embedding <=> %s::vector) AS v_score
            FROM knowledge_info_course_test
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        ),
        keyword_search AS (
            SELECT "ID",
                   ts_rank(search_tsv, to_tsquery('simple', %s)) AS k_score
            FROM knowledge_info_course_test
            WHERE search_tsv @@ to_tsquery('simple', %s)
        )
        SELECT
            v."ID",
            v.title,
            v.knowledge_type,
            v.abstract,
            v.v_score,
            COALESCE(k.k_score, 0) as k_score,
            (v.v_score * 0.6 + COALESCE(k.k_score, 0) * 0.4) as base_score,
            CASE
                WHEN v.knowledge_type ILIKE '%%治疗%%' OR v.knowledge_type ILIKE '%%手术%%' OR
                     v.knowledge_type ILIKE '%%疗法%%' OR v.knowledge_type ILIKE '%%处置%%' THEN 0.2
                WHEN v.title ILIKE '%%治疗%%' OR v.title ILIKE '%%手术%%' OR
                     v.title ILIKE '%%止血%%' OR v.title ILIKE '%%术%%' THEN 0.1
                ELSE 0
            END as bonus_score
        FROM vector_search v
        LEFT JOIN keyword_search k ON v."ID" = k."ID"
        ORDER BY (v.v_score * 0.6 + COALESCE(k.k_score, 0) * 0.4) + -- base_score
                 CASE
                    WHEN v.knowledge_type ILIKE '%%治疗%%' OR v.knowledge_type ILIKE '%%手术%%' OR
                         v.knowledge_type ILIKE '%%疗法%%' OR v.knowledge_type ILIKE '%%处置%%' THEN 0.2
                    WHEN v.title ILIKE '%%治疗%%' OR v.title ILIKE '%%手术%%' OR
                         v.title ILIKE '%%止血%%' OR v.title ILIKE '%%术%%' THEN 0.1
                    ELSE 0
                 END DESC -- bonus_score
        LIMIT %s;
        """

        # 将查询词按空格分割，并过滤掉空字符串
        words = [word for word in query_entity.strip().split() if word]
        # 使用 | (OR) 连接词语，提高召回率
        ts_query = " | ".join(words)

        with self.conn.cursor() as cur:
            # 从数据库获取200个候选，但最终只返回top_k个
            cur.execute(sql, (query_vec, query_vec, candidate_limit, ts_query, ts_query, top_k))
            results = cur.fetchall()

        # 3. 格式化输出
        data = []
        for row in results:
            # 计算最终分数
            vector_score = float(row[4])  # 向量分数
            keyword_score = float(row[5]) if row[5] else 0  # 关键词分数
            base_score = float(row[6])  # 基础分数
            bonus_score = float(row[7])  # 奖励分数
            final_score = base_score + bonus_score

            # 记录详细的匹配度日志
            match_percentage = final_score * 100
            print(f"[详细匹配度] '{query_entity}' -> '{row[1]}'")
            print(f"  向量匹配: {vector_score:.4f} ({vector_score*100:.2f}%)")
            print(f"  关键词匹配: {keyword_score:.4f} ({keyword_score*100:.2f}%)")
            print(f"  基础分数: {base_score:.4f}")
            print(f"  奖励分数: {bonus_score:.4f}")
            print(f"  最终匹配度: {final_score:.4f} ({match_percentage:.2f}%)")
            print("-" * 60)

            data.append({
                "id": row[0],
                "source_entity": query_entity, # 起点
                "target_entity": f"[{row[2]}:{row[1]}]", # 终点 [科室:标题]
                "relation_score": round(final_score, 4),
                "abstract_snippet": row[3]
            })

        return data

    def close(self):
        self.conn.close()

# --- 本地测试代码 ---
if __name__ == "__main__":
    kg = KnowledgeCalculator()
    
    # 测试案例 1: 解剖学 -> 寻找手术
    input_word = "鼻尖" 
    print(f"\n>>> 正在计算 [{input_word}] 的关联知识...")
    links = kg.search_related_knowledge(input_word)
    for link in links:
        print(f"🔗 {link['target_entity']} (置信度: {link['relation_score']})")

    # 测试案例 2: 症状 -> 寻找疾病 (模糊语义)
    input_word = "眼睛看不清" 
    print(f"\n>>> 正在计算 [{input_word}] 的关联知识...")
    links = kg.search_related_knowledge(input_word)
    for link in links:
        print(f"🔗 {link['target_entity']} (置信度: {link['relation_score']})")
        
    kg.close()