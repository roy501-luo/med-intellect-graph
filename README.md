# 医疗知识图谱检索与分析系统

本项目是一个基于大型语言模型（LLM）和向量数据库的智能医疗知识检索与分析系统。它能够将非结构化的医学文本转化为结构化的知识，并提供强大的语义检索、关联分析和可解释性推理功能。
![alt text](image-2.png)
![alt text](image.png)
![alt text](image-1.png)
## 主要功能

- **智能知识向量化**：使用 `Qwen-Max` 模型对医学文本（标题、摘要）进行深度分析，提取核心实体、同义词和隐含概念，并生成高质量的向量索引。
- **混合检索**：结合 `pgvector` 的向量语义检索和 `PostgreSQL` 的全文检索（Full-Text Search），实现快速、精准的混合查询，确保召回率和准确性。
- **动态权重与奖励机制**：在排序算法中为“治疗”、“手术”等关键概念设置了动态奖励分数，使检索结果更符合医疗场景的需求。
- **RAG 可解释性**：提供基于检索增强生成（RAG）的解释功能，调用大模型阐述知识点之间的关联依据，让结果更可信。
- **知识图谱可视化**：通过 `ECharts` 将知识节点及其关联进行可视化展示，帮助用户直观地探索和发现知识。

## 技术架构

- **后端框架**: `FastAPI`
- **数据处理**: `Python` 脚本，并发处理
- **LLM 与 Embedding**: 阿里云灵积平台 `Dashscope` (Qwen-Max, Text-Embedding-v4)
- **数据库**: `PostgreSQL` + `pgvector` 扩展
- **前端**: `HTML` + `ECharts`

## 项目结构

```
.env.example         # 环境变量示例文件
knowledge_service.py # 核心知识计算服务
main.py              # 数据向量化主程序
requirements.txt     # Python 依赖
server.py            # FastAPI 服务端
index.html           # 前端展示页面
static/
└── echarts.min.js   # ECharts 库
```

## 部署与使用

### 1. 环境准备

- **数据库**: 安装 `PostgreSQL` 并准备数据库。

- **第一步：开启所需扩展**
  在数据库中执行以下命令，以开启向量和模糊匹配功能。

  ```sql
  -- 开启向量插件 (如果未安装 pgvector，需先在服务器安装)
  CREATE EXTENSION IF NOT EXISTS vector;
  -- 开启模糊匹配插件 (优化 LIKE 查询和相似度)
  CREATE EXTENSION IF NOT EXISTS pg_trgm;
  ```

- **第二步：创建数据表**
  创建用于存储知识的表。

  ```sql
  CREATE TABLE knowledge_info_course_test (
      "ID" SERIAL PRIMARY KEY,
      title TEXT,
      abstract TEXT,
      knowledge_type VARCHAR(255),
      title_english VARCHAR(255),
      title_other VARCHAR(255),
      embedding vector(1536), -- 向量维度需与 embedding 模型 (text-embedding-v4) 匹配
      search_tsv tsvector       -- 用于全文检索
  );
  ```

- **第三步：创建高性能索引**
  为向量列、全文检索列和标题列创建索引，以加速查询。

  ```sql
  -- 1. 为向量列创建 HNSW 索引 (语义搜索神器)
  -- vector_cosine_ops 表示使用余弦相似度，适合大多数 NLP 场景
  CREATE INDEX idx_knowledge_embedding 
  ON knowledge_info_course_test 
  USING hnsw (embedding vector_cosine_ops);

  -- 2. 为全文检索创建 GIN 索引 (关键词搜索)
  CREATE INDEX idx_knowledge_search_tsv 
  ON knowledge_info_course_test 
  USING GIN (search_tsv);

  -- 3. (推荐) 为 title 字段创建 Trigram 索引
  -- 这可以让 LIKE '%股骨%' 这样的模糊查询非常快
  CREATE INDEX idx_knowledge_title_trgm 
  ON knowledge_info_course_test 
  USING GIN (title gin_trgm_ops);
  ```

### 2. 安装依赖

创建并激活 Python 虚拟环境，然后安装所需依赖。

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 文件为 `.env`，并填入您的配置信息。

```
# .env

# 数据库连接字符串 (PostgreSQL)
DB_CONNECT_STRING="postgresql://user:password@host:port/dbname"

# 阿里云 Dashscope API Key
DASHSCOPE_API_KEY="sk-xxxxxxxxxxxxxxxxxxxx"
```

### 4. 运行程序

- **第一步：数据处理与向量化**

  首先，将您的原始医学知识数据导入到 `knowledge_info_course_test` 表中（确保 `title` 和 `abstract` 字段有内容）。然后运行 `main.py` 脚本，它会自动为 `embedding` 为 `NULL` 的数据进行向量化。

  ```bash
  python main.py
  ```

- **第二步：启动 API 服务**

  数据处理完成后，启动 `FastAPI` 服务。

  ```bash
  python server.py
  ```

  服务启动后，您可以访问 `http://localhost:8000` 查看前端界面，或访问 `http://localhost:8000/docs` 查看和测试 API。

## API 接口说明

- `GET /search?q={query}&top_k={k}`
  - **功能**: 知识检索接口。
  - **参数**:
    - `q`: 查询的关键词，例如“眼睛看不清”。
    - `top_k`: 返回最相关的结果数量。

- `POST /explain`
  - **功能**: 对两个关联实体进行解释。
  - **请求体**: `{"source_entity": "实体A", "target_entity": "实体B", "target_abstract": "摘要"}`
  - **返回**: 流式返回大模型生成的解释文本。

- `GET /graph/init`
  - **功能**: 获取知识图谱的初始化数据，用于前端可视化。