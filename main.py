import psycopg2
from dashscope import TextEmbedding, Generation
from http import HTTPStatus
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import os
from dotenv import load_dotenv

load_dotenv()

# --- 配置区域 ---

# 数据库连接配置 (你的环境)
DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT")
}

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

# 模型配置
LLM_MODEL = "qwen-max" 
EMBEDDING_MODEL = "text-embedding-v4"
EMBEDDING_DIM = 1536  # 黄金标准维度

# 并发线程数 (根据你的阿里云配额调整，Qwen-Max通常支持较高并发)
# 建议从 5 开始，如果没有 429 报错，可以加到 10 或 20
MAX_WORKERS = 5

def get_db_connection():
    """每个线程独立的数据库连接"""
    return psycopg2.connect(**DB_CONFIG)

def analyze_with_qwen_max(title, abstract):
    """
    使用 Qwen-Max 进行深度医学知识提取 (含重试机制)
    """
    prompt = f"""
    作为一名资深的医学知识图谱专家，请分析以下数据。
    
    【输入数据】
    标题：{title}
    摘要：{abstract}
    
    【任务要求】
    请提取并推理出以下三类信息，并以严格的 JSON 格式输出：
    1. core_entities (核心实体): 文本中明确提到的解剖部位、疾病、手术、药物。
    2. synonyms (同义词扩展): 为上述生僻术语提供1-2个通俗说法（如 '股骨'->'大腿', ' epistaxis'->'流鼻血'）。
    3. inferred_anatomy (隐性解剖推理): 文中未直接提及，但该疾病或手术所属的器官/部位（例如：看到'透析'推理出'肾脏'，看到'白内障'推理出'晶状体'）。
    
    【输出格式】
    不要包含Markdown标记，直接返回JSON字符串：
    {{
        "core_entities": ["词1", "词2"],
        "synonyms": ["词3", "词4"],
        "inferred_anatomy": ["词5"]
    }}
    """
    
    # 简单的重试逻辑，防止网络抖动
    for attempt in range(3):
        try:
            response = Generation.call(
                model=LLM_MODEL,
                api_key=DASHSCOPE_API_KEY,
                prompt=prompt,
                result_format='message',
                temperature=0.01,
            )
            
            if response.status_code == HTTPStatus.OK:
                content = response.output.choices[0]['message']['content']
                content = content.replace('```json', '').replace('```', '').strip()
                data = json.loads(content)
                
                all_keywords = set(
                    data.get("core_entities", []) + 
                    data.get("synonyms", []) + 
                    data.get("inferred_anatomy", [])
                )
                return " ".join([k for k in all_keywords if k])
            elif response.status_code == 429:
                print(f"限流警告 (429)，休眠 2 秒重试...")
                time.sleep(2)
                continue
            else:
                print(f"LLM Error: {response.code} - {response.message}")
                
        except Exception:
            pass # 继续重试
            
    # 如果重试3次都失败，返回原始文本兜底
    return f"{title} {abstract}"

def generate_embedding(text):
    """生成向量 (含重试机制)"""
    for attempt in range(3):
        try:
            response = TextEmbedding.call(
                model=EMBEDDING_MODEL,
                api_key=DASHSCOPE_API_KEY,
                input=text,
                dimension=EMBEDDING_DIM
            )
            if response.status_code == HTTPStatus.OK:
                return response.output['embeddings'][0]['embedding']
            elif response.status_code == 429:
                time.sleep(1)
                continue
        except Exception:
            pass
    return None

def process_one_row(row):
    """
    单个任务的处理逻辑 (将在线程池中运行)
    """
    doc_id, title, abstract = row
    conn = None
    try:
        start_t = time.time()
        
        # 1. AI 任务 (耗时操作，不占用数据库连接)
        keywords = analyze_with_qwen_max(title, abstract)
        text_to_embed = f"{title}: {abstract}"
        vec = generate_embedding(text_to_embed)
        
        if not vec:
            return False, doc_id, 0

        # 2. 数据库更新 (快速操作，建立短连接)
        conn = get_db_connection()
        with conn.cursor() as cur:
            sql = """
                UPDATE knowledge_info_course_test 
                SET 
                    embedding = %s::vector,
                    search_tsv = to_tsvector('simple', %s)
                WHERE "ID" = %s
            """
            cur.execute(sql, (vec, keywords, doc_id))
            conn.commit()
            
        duration = time.time() - start_t
        return True, doc_id, duration

    except Exception as e:
        print(f"ID {doc_id} 异常: {e}")
        return False, doc_id, 0
    finally:
        if conn:
            conn.close()

def main():
    print(f"=== 启动知识向量化服务 ===")
    print(f"模型: {LLM_MODEL} + {EMBEDDING_MODEL}")
    print(f"并发数: {MAX_WORKERS}")
    
    # 1. 获取任务列表 (一次性取出所有 ID)
    try:
        main_conn = get_db_connection()
        with main_conn.cursor() as cur:
            # 这里的 LIMIT 可以去掉，或者设大一点，比如 10000
            print("正在从数据库拉取任务清单...")
            cur.execute('SELECT "ID", title, abstract FROM knowledge_info_course_test WHERE embedding IS NULL')
            rows = cur.fetchall()
        main_conn.close()
    except Exception as e:
        print(f"数据库连接失败: {e}")
        return

    total = len(rows)
    if total == 0:
        print("没有需要处理的数据。")
        return

    print(f"待处理条数: {total}")

    # 2. 线程池并发处理
    success_count = 0
    start_time_all = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_id = {executor.submit(process_one_row, row): row[0] for row in rows}
        
        for i, future in enumerate(as_completed(future_to_id)):
            success, doc_id, duration = future.result()
            
            if success:
                success_count += 1
                if success_count % 10 == 0:
                    elapsed = time.time() - start_time_all
                    avg_speed = success_count / elapsed
                    print(f"进度: {success_count}/{total} | 耗时: {duration:.2f}s | 速度: {avg_speed:.2f} 条/秒")
            else:
                print(f"ID {doc_id} 处理失败")

    total_time = time.time() - start_time_all
    print(f"\n全部完成！")
    print(f"总耗时: {total_time:.2f}s")
    print(f"平均速度: {total / total_time:.2f} 条/秒")

if __name__ == "__main__":
    main()