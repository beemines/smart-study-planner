# 智能日程与学习计划规划器（Smart Study Planner）

> 《深度学习》课程期末小组项目 · 方向：AI Agent 与智能体  
> 核心范式：**神经-符号反思规划 Agent（LangGraph） + 本地 BGE 稠密语义 RAG + 自训 PyTorch 多任务估时模型**

面向大学生多 DDL 期末冲刺与突发日程重排场景，解决纯大模型排程容易**撞课表、时间重叠、单日过载、先修顺序倒置、脱离考纲**五大痛点。

---

## 界面与功能演示（Screenshots & Demo）

### 1. 时间轴磁吸拖拽 & 底部拉伸改时长（实录动图）
> 演示真实跨天拖拽（实时显示悬浮时间码 HUD `15:15 - 16:45 · 1.5h`）、底部边沿拉伸修改学习时长、触发横跨周视图的 **蓝色磁吸对齐参考线（`+15m 休息磁吸`）**，以及拖过 DDL 后毫秒级触发后端硬约束校验标红与「自动反思修复」。

![时间轴磁吸拖拽与底部拉伸改时长演示](docs/screenshots/drag_magnetic_demo.gif)

### 2. 极简工作台 · 浅色模式（周视图 + 8 色随机任务块 + ≥15m 休息留白）
> 支持任意科目与日期自然语言输入、自动识别作息时间窗（如「11点起床、下午才学习」）、8 套随机柔和配色、0ms 零延迟时间轴磁吸拖拽（含对齐参考线与实时时间码）与底部拉伸改时长、实时展示 7 节点 LangGraph 反思轨迹。

![浅色模式周视图](docs/screenshots/light_week.png)

### 3. 深色模式（Ant Design Vue 4 原生 `darkAlgorithm` 全组件适配）

![深色模式周视图](docs/screenshots/dark_week.png)

### 4. 任务详情抽屉 · PyTorch 估时推理 & BGE 考纲原文溯源
> 点击日历任意任务卡片滑出右侧抽屉，直观展示自训 PyTorch 模型的难度/工时预测与置信度，以及本地 `BAAI/bge-small-zh-v1.5` 检索命中的考纲原文段落与余弦相似度；标记完成后在局部重排时自动锁定。

![任务详情与考纲溯源抽屉](docs/screenshots/task_drawer.png)

### 5. ECharts 每日学习负荷分布（单日上限警戒线实时联动）
> 固定课表/外部会议仅作避让约束，**不占用自主学习时长上限**；拖动左侧极简细轨刻度滑块（`1.0 ~ 12.0 h/天`）毫秒级联动校验与警戒虚线更新。

![每日学习负荷分布图](docs/screenshots/workload_chart.png)

---

## 核心深度学习与实验结果

### 1. 自训 PyTorch 多任务估时模型（`TaskEstimatorNet`）
- **结构**：冻结 `BAAI/bge-small-zh-v1.5`（512 维中文稠密语义编码）+ 2 层可训练 MLP（`512 → 128` + ReLU + Dropout）+ 双任务输出头（难度 3 分类 `CrossEntropyLoss` + 工时回归 `SmoothL1Loss`）。
- **实测收敛（NVIDIA RTX 4060 Laptop GPU, 25 Epochs）**：
  - `TrainLoss`: `2.0749 → 0.0743` | `ValLoss`: `1.5948 → 0.0704`
  - 难度分类准确率：**`100.0%`** | 工时预测平均绝对误差：**`ValMAE = 0.28h`**
- 权重已落盘至 `ml_training/artifacts/task_estimator.pth`，后端启动时自动加载推理。

![PyTorch 多任务模型训练曲线](ml_training/artifacts/training_curves.png)

### 2. 30 场景真实对比评测（DeepSeek + PyTorch + LangGraph）
在 `eval/test_cases_30.json`（覆盖单科常规、多科 DDL、满课极限高压、突发动态重排 4 大类共 30 条场景）上的真实评测对比：

| 方案 | 时间 / 课表冲突率 ↓ | 单日超载率 ↓ | DDL 满足率 ↑ | 100% 零冲突率 ↑ | 平均轮次 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1 (`DeepSeek Zero-shot`)** | `60.0%` | `100.0%` | `100.0%` | `0.0%` | `1.0` |
| **Baseline 2 (`DeepSeek + 1x Reflect`)** | `26.7%` | `100.0%` | `100.0%` | `0.0%` | `2.0` |
| **Ours (`Neuro-Symbolic Reflection Agent`)** | **`0.0%`** | **`33.3%`** | **`100.0%`** | **`50.0%`** | `3.5` |

> 注：剩余 `33.3%` 单日超载均来自 `high_pressure` 组 10 条物理总工时超过 `5天 × 3.5h = 17.5h` 的不可行极限用例，系统诚实告警且依然保持 **`0.0%` 时间与课表重叠**；全部 15 条常规/多 DDL 可行场景达成 **100% 零冲突**。

![30 场景对比评测柱状图](eval/benchmark_results.png)

---

## 系统架构与技术栈

### 1. 神经-符号反思闭环（7 节点 LangGraph StateGraph）
```text
用户输入（任意科目 / DDL / 作息时间窗 / 突发事件）
   ↓
[Node 1 · Parser]   DeepSeek 意图拆解 + 正则单日上限 + work_start/work_end + 重叠固定块拦截
   ↓
[Node 2 · RAG]      本地 BAAI/bge-small-zh-v1.5 512 维稠密向量检索（上传 PDF/MD/TXT 实时切块入库）
   ↓
[Node 3 · PyTorch]  加载 task_estimator.pth 预测每项子任务难度、预计工时与置信度
   ↓
[Node 4 · Planner]  DeepSeek 语义排程（前 2 轮） / Kahn 拓扑 + 依赖链前瞻负载均衡求解器（兜底）
   ↓
[Node 5 · Validator] 纯 Python 7 项确定性硬约束校验（重叠/撞课/超载/超DDL/先修倒置/作息越界/15m缓冲）
   ├─ 存在冲突且轮次 < 3 ─→ [Node 6 · Reflector] 生成结构化修复反馈 ──┐
   │                                                                   │
   └─ 0 冲突通过 ──→ [Node 7 · Finalizer] 持久化至 MySQL 8.0 + SSE 推送前端
```

### 2. 技术栈（Tech Stack）
- **前端**：`Vue 3` + `Vite 6` + `TypeScript` + `Ant Design Vue 4` + `Tailwind CSS v4` + `FullCalendar 6`（0ms 磁吸拖拽与拉伸） + `ECharts 5` + `lucide-vue-next`
- **后端**：`FastAPI` + `Pydantic v2` + `SQLAlchemy 2.0` + `PyMySQL` + `pypdf`
- **数据库**：`MySQL 8.0`（`InnoDB` / `utf8mb4_unicode_ci`，启动自动建库建表）
- **Agent 与深度学习**：`LangGraph` + `PyTorch` + `sentence-transformers`（`BAAI/bge-small-zh-v1.5`） + `DeepSeek API`（OpenAI 兼容，可扩展 Colab 开源 7B 模型）

### 3. 算力与运行环境（Compute & Runtime）
- **本地开发与演示**：Windows 11 + NVIDIA GeForce RTX 4060 Laptop GPU (8GB) + MySQL 8.0
- **云端扩展算力**：Google Colab Pro（可选用于大批量微调/开源 7B 模型 LoRA 对比实验）

---

## 核心 API 清单（共 10 个接口）

| 方法 | 路径 | 说明 |
| :---: | :--- | :--- |
| `GET` | `/api/health` | 返回 MySQL、BGE RAG、PyTorch 模型与 LLM 配置状态 |
| `GET` | `/api/demo-presets` | 获取快捷演示预设与对齐指定周的示例固定课表 |
| `GET` | `/api/docs` | 获取已入库考纲知识库文档列表与切片数 |
| `POST` | `/api/docs/upload` | 上传 `.pdf / .md / .txt` 考纲，自动切块并实时重建 BGE 向量矩阵 |
| `POST` | `/api/plan/stream` | SSE 流式执行 7 节点 LangGraph 规划 / 局部重排并落库 MySQL |
| `POST` | `/api/validate` | 7 项硬约束实时确定性校验 |
| `GET` | `/api/schedules/versions` | 查询 MySQL 中持久化的排程历史 |
| `PATCH` | `/api/blocks/{block_id}` | 拖拽时段、改工时、标记完成/锁定并同步 MySQL |
| `PUT` | `/api/fixed-slots` | 增删/清空/恢复固定课表并实时复校 |
| `GET` | `/api/export/ics` | 导出标准 RFC 5545 `.ics` 日历文件 |

---

## 目录结构

```text
smart-study-planner/
├── backend/                     # FastAPI + LangGraph + BGE RAG + PyTorch 推理 + MySQL 8.0
│   ├── app/
│   │   ├── main.py              # 10 个 REST / SSE / 文件上传 / .ics 导出接口
│   │   ├── schemas.py           # Pydantic v2 数据模型与约束枚举
│   │   ├── db.py                # SQLAlchemy 2.0 + PyMySQL（自动建库建表）
│   │   ├── agent/
│   │   │   ├── validator.py     # 7 项确定性符号硬约束校验器
│   │   │   ├── nodes.py         # 动态拆解 + 反思闭环 + Kahn 拓扑负载均衡求解器
│   │   │   └── graph.py         # LangGraph StateGraph 条件边状态机
│   │   ├── rag/vector_store.py  # 章节切块 + BAAI/bge-small-zh-v1.5 稠密向量检索
│   │   └── ml/estimator.py      # PyTorch task_estimator.pth 推理服务
│   ├── tests/test_api.py        # pytest 自动化接口与硬约束测试套件
│   ├── sql/init_mysql.sql       # MySQL 8.0 建库建表参考 SQL
│   └── .env.example
├── frontend/                    # Vue 3 + Ant Design Vue 4 + FullCalendar 6 + ECharts 5
│   └── src/
│       ├── App.vue              # 100vh 极简工作台（深浅色切换、12h 预算滑块、固定课管理）
│       ├── components/
│       │   ├── ScheduleCalendar.vue  # 0ms 零延迟磁吸拖拽日历（含对齐参考线与时间码 HUD）
│       │   ├── WorkloadChart.vue     # ECharts 每日负荷与上限警戒图
│       │   ├── AgentTracePanel.vue   # LangGraph SSE 节点时间轴
│       │   └── TaskDetailModal.vue   # 右侧滑出抽屉（PyTorch 估时 + RAG 原文溯源）
│       └── api.ts
├── ml_training/                 # PyTorch 估时小模型训练与曲线产物
│   ├── train_estimator.py
│   ├── train_estimator_colab.ipynb
│   └── artifacts/
│       ├── task_estimator.pth
│       └── training_curves.png
├── eval/                        # 30 场景对比评测脚本、数据与柱状图
│   ├── test_cases_30.json
│   ├── run_benchmark.py
│   ├── run_benchmark_colab.ipynb
│   ├── benchmark_results.json
│   └── benchmark_results.png
└── docs/screenshots/            # README 演示截图
```

---

## 快速启动与测试

### 1. 配置环境并启动后端
```powershell
cd backend
copy .env.example .env
# 编辑 backend/.env：填入本机 MySQL 8.0 密码与 DeepSeek API Key；设置 ENABLE_LOCAL_BGE=1 开启 BGE 稠密向量检索
conda activate langgraph
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. 启动前端
```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
浏览器访问 `http://127.0.0.1:5173/`（Vite 自动代理 `/api/*` 至 `8000` 端口）。

### 3. 运行自动化测试、训练与评测
```powershell
# 后端单元测试（5/5 全绿）
cd backend && pytest tests/test_api.py -v

# 本机 GPU 重训 PyTorch 估时模型（约 15 秒）
python ml_training/train_estimator.py

# 跑 30 场景对比评测并重新出图
python eval/run_benchmark.py
```
