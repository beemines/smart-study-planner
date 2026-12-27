# 智能日程与学习计划规划器（Smart Study Planner）

> 《深度学习》课程期末小组作业 · 方向 7：AI Agent 与智能体  
> 核心范式：**神经-符号反思规划 Agent（LangGraph） + 本地考纲 RAG（BGE + FAISS） + 自训 PyTorch 估时小模型**

## 技术栈与运行环境

### 1. 技术栈（Tech Stack）
- **前端**：`Vue 3` + `Vite` + `TypeScript` + `Tailwind CSS v4` + `@schedule-x/vue` + `ECharts`
- **后端**：`FastAPI` + `Pydantic v2` + `SQLAlchemy 2.0` + `PyMySQL` + `cryptography`
- **数据库**：`MySQL 8.0`（`InnoDB` 引擎、`utf8mb4_unicode_ci` 编码，兼容 MySQL 5.7 / 8.0 / 8.4）
- **Agent 与深度学习**：`LangGraph` + `PyTorch` + `BAAI/bge-small-zh-v1.5` + `FAISS` + `DeepSeek / Qwen`（支持 OpenAI 兼容接口及开源模型）

### 2. 算力与运行环境（Compute & Runtime Environment）
- **离线训练与对比评测平台**：Google Colab Pro（云端 T4 / L4 / A100 GPU，用于 PyTorch 估时模型训练、开源 LLM LoRA 微调及 30 场景批量评测）
- **本地开发与答辩演示环境**：Windows + NVIDIA RTX 4060 8GB（全栈前后端、MySQL 8.0、LangGraph 编排与轻量本地推理）

## 目录结构

```text
smart-study-planner/
├── backend/                     # FastAPI + LangGraph 7节点反思闭环 + 硬约束校验器 + MySQL 8.0
│   ├── app/
│   │   ├── main.py              # REST + SSE (/api/plan/stream) + /api/validate + /api/export/ics
│   │   ├── schemas.py           # Pydantic v2 核心数据契约
│   │   ├── db.py                # SQLAlchemy 2.0 + PyMySQL 持久层（自动建库建表）
│   │   ├── agent/
│   │   │   ├── validator.py     # 纯 Python 5 项零容忍硬约束校验器
│   │   │   ├── nodes.py         # 7 节点核心实现（支持无 Key 演示 + 真实 LLM 切换）
│   │   │   └── graph.py         # LangGraph StateGraph 条件边反思闭环
│   │   ├── rag/vector_store.py  # 本地考纲切片与向量检索（支持 BAAI/bge-small-zh-v1.5 + FAISS）
│   │   └── ml/estimator.py      # 加载 task_estimator.pth 预测任务难度与工时
│   ├── sql/init_mysql.sql       # MySQL 8.0 建库建表脚本
│   ├── requirements.txt
│   └── .env.example
├── frontend/                    # Vue 3 + Vite + TypeScript + Tailwind + @schedule-x/vue + ECharts
│   ├── src/
│   │   ├── App.vue              # 双栏工作台（Big Calendar + Plane + Atomic 融合视觉）
│   │   ├── components/
│   │   │   ├── ScheduleCalendar.vue  # Schedule-X v4 拖拽/日周月视图日历
│   │   │   ├── WorkloadChart.vue     # ECharts 每日学习负荷与红线警戒图
│   │   │   ├── AgentTracePanel.vue   # Atomic 风格 SSE 校验证据流
│   │   │   └── TaskDetailModal.vue   # RAG 考纲溯源 + PyTorch 估时微调弹窗
│   │   └── api.ts               # FastAPI REST & SSE 客户端封装
│   └── package.json
├── ml_training/                 # PyTorch 任务难度与耗时预测模型训练
│   ├── train_estimator.py       # 480 条学习任务生成 + 双头 MLP 训练脚本
│   └── train_estimator_colab.ipynb
└── eval/                        # 课程 30 场景对比评测
    ├── test_cases_30.json
    └── run_benchmark_colab.ipynb
```

## 快速启动

### 1. 配置 MySQL 8.0 并启动后端

```powershell
cd backend
copy .env.example .env
# 编辑 .env，将 DATABASE_URL 改成你本机 MySQL 8.0 账号密码；API Key 可先留空用于零依赖演示
conda activate langgraph
uvicorn app.main:app --reload --port 8000
```

> 后端启动时会自动创建 `smart_study_planner` 数据库及 `syllabus_docs`、`schedule_versions` 两张表；也可以手动执行 `backend/sql/init_mysql.sql`。

### 2. 启动 Vue 3 前端

```powershell
cd frontend
npm install
npm run dev
```

浏览器访问 `http://localhost:5173`，Vite 会自动将 `/api/*` 代理至 `http://127.0.0.1:8000`。

### 3. 云端训练与对比评测（Google Colab Pro）

1. 将 `ml_training/train_estimator_colab.ipynb` 上传至 Google Colab Pro（GPU 运行时）运行，下载生成的 `task_estimator.pth` 放入 `ml_training/artifacts/`，重启后端即自动切换为真实 PyTorch 估时推理。
2. 将 `eval/run_benchmark_colab.ipynb` 与 `eval/test_cases_30.json` 上传至 Colab Pro 运行，自动产出 4 组对比实验柱状图用于答辩 PPT。
