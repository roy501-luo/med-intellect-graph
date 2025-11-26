from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from knowledge_service import KnowledgeCalculator # 导入你刚才写的类
import os
from dotenv import load_dotenv
from dashscope import Generation

load_dotenv()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
from http import HTTPStatus
import uvicorn
from fastapi.responses import StreamingResponse
import asyncio

app = FastAPI(title="医疗知识计算服务 API")

app.mount("/static", StaticFiles(directory="static"), name="static")

# --- 配置 CORS 中间件 ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法
    allow_headers=["*"],  # 允许所有头
)

# 初始化核心计算引擎 (全局单例)
calculator = KnowledgeCalculator()

# --- 定义请求/响应模型 ---
class RelationResult(BaseModel):
    id: int
    source: str
    target: str
    score: float
    snippet: str

class ExplainRequest(BaseModel):
    source_entity: str
    target_entity: str
    target_abstract: str

# --- 核心接口 ---

@app.get("/", include_in_schema=False)
async def read_index():
    return FileResponse('index.html')

@app.get("/search", response_model=List[RelationResult])
def search_knowledge(q: str, top_k: int = 5):
    """
    知识检索接口
    输入: "眼睛看不清"
    输出: 关联的疾病/手术列表
    智能模式: top_k=0 启用大模型智能重排序
    """
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        # 智能模式：top_k=0 时让后端自动判断最相关的结果数量
        if top_k == 0:
            results = calculator.search_related_knowledge(q, top_k=-1)  # -1表示智能模式
        else:
            results = calculator.search_related_knowledge(q, top_k)

        # 转换格式以符合 Pydantic 模型
        response = []
        for item in results:
            # 计算匹配百分比用于日志记录
            match_percentage = item['relation_score'] * 100
            print(f"[匹配度日志] 查询: '{q}' -> 目标: '{item['target_entity']}' | 匹配度: {match_percentage:.2f}%")

            response.append(RelationResult(
                id=item['id'],
                source=item['source_entity'],
                target=item['target_entity'],
                score=item['relation_score'],
                snippet=item['abstract_snippet']
            ))
        return response
    except Exception as e:
        print(f"Search Error: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

@app.post("/explain")
async def explain_relation(req: ExplainRequest):
    """
    RAG 解释接口 (让 Qwen-Max 解释关联原因) - 流式版本
    """
    prompt = f"""
    你是一个医学专家。系统发现用户查询的 [{req.source_entity}] 与知识库中的 [{req.target_entity}] 存在关联。
    
    知识库摘要内容：
    "{req.target_abstract}"
    
    请用一句话简明扼要地阐述推理依据：为什么这两个概念是相关的？（例如：因果关系、包含关系、治疗关系等）
    """

    async def event_generator():
        try:
            responses = Generation.call(
                model="qwen-max",
                api_key=DASHSCOPE_API_KEY, # 建议换成环境变量
                prompt=prompt,
                stream=True,
                result_format='message'
            )
            for resp in responses:
                if resp.status_code == HTTPStatus.OK:
                    content = resp.output.choices[0]['message']['content']
                    yield content
                    await asyncio.sleep(0.01) # Small delay to allow chunks to be sent
                else:
                    error_message = f"Error: {resp.code} - {resp.message}"
                    yield error_message
                    break
        except Exception as e:
            yield f"解释生成出错: {str(e)}"

    return StreamingResponse(event_generator(), media_type="text/plain")

@app.get("/graph/init")
def get_graph_init():
    """
    获取图谱初始化数据：随机返回 50-100 个节点，用于展示“星空簇”
    """
    conn = calculator.conn
    with conn.cursor() as cur:
        cur.execute("""
            SELECT "ID", title, knowledge_type, abstract, title_english, title_other 
            FROM knowledge_info_course_test
            WHERE embedding IS NOT NULL 
            ORDER BY RANDOM() 
            LIMIT 300
        """)
        rows = cur.fetchall()
    
    nodes = []
    for row in rows:
        nodes.append({
            "id": str(row[0]),
            "name": row[1],
            "category": row[2], # 用于分组/颜色
            "abstract": row[3]
        })
    return {"nodes": nodes}

# --- 启动入口 ---
if __name__ == "__main__":
    print("🚀 服务正在启动，访问地址: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)