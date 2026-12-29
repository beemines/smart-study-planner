<div align="center">

# Smart Study Planner

**面向多 DDL 学习与期末冲刺的神经-符号反思规划 Agent**

[![Vue 3](https://img.shields.io/badge/Vue-3.5-4FC08D?style=flat-square&logo=vue.js&logoColor=white)](https://vuejs.org/)
[![Ant Design Vue](https://img.shields.io/badge/Ant_Design_Vue-4.2-1677FF?style=flat-square&logo=antdesign&logoColor=white)](https://antdv.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MySQL 8.0](https://img.shields.io/badge/MySQL-8.0-4479A1?style=flat-square&logo=mysql&logoColor=white)](https://www.mysql.com/)

[核心特性](#核心特性) · [界面与交互演示](#界面与交互演示) · [系统架构](#系统架构) · [模型与消融实验](#模型训练与消融实验) · [快速开始](#快速开始) · [API 参考](#api-参考)

</div>

---

## 项目简介

**Smart Study Planner（智能日程与学习计划规划器）** 是一个结合 **大语言模型语义理解**、**本地稠密语义 RAG（`BAAI/bge-small-zh-v1.5`）**、**自训 PyTorch 多任务估时网络** 与 **确定性符号约束求解** 的全栈 AI Agent 应用。

纯大语言模型在复杂排程场景下普遍存在「算不准时间区间、撞固定课表、单日学习过载、先修顺序倒置、脱离真实考纲」五大短板。本项目通过 **LangGraph 7 节点神经-符号反思闭环**，将大模型的语义拆解能力与 Python 确定性硬约束校验、Kahn 严格拓扑负载均衡求解器结合，在 30 场景真实评测中将时间与课表冲突率从纯大模型直出的 **`60.0%`** 压降至 **`0.0%`**。

---

## 核心特性

| 维度 | 能力说明 |
| :--- | :--- |
| **任意科目动态规划** | 支持中英文自然语言输入任意学科、DDL、每日作息时间窗（如「11点起床、下午才学习」「晚 9 点后休息」）与突发外部会议，自动拆解可执行子任务与先修依赖图（DAG）。 |
| **本地 BGE 稠密语义 RAG** | 支持上传 `.pdf / .md / .txt` 课程考纲，按章节自动切块并实时重建 `BAAI/bge-small-zh-v1.5` 512 维稠密向量矩阵；检索片段既用于增强任务拆解，也在每张卡片提供可追溯的考纲原文与余弦相似度。 |
| **自训 PyTorch 估时小模型** | 冻结 `bge-small-zh-v1.5` 编码器 + 双头 MLP（难度 3 分类 `CrossEntropyLoss` + 工时回归 `SmoothL1Loss`），在 16 门课 668 条跨学科零泄漏数据集上训练 30 轮，未见学科测试集准确率 `87.04%`、时长 `MAE 0.396h`，上线即自动加载推理。 |
| **7 项硬约束校验与反思闭环** | 确定性校验器实时检测时间重叠、撞固定课表、单日超载、逾期 DDL、先修倒置、作息越界、不足 15 分钟休息缓冲；固定课表仅作避让约束，不占用自主学习时长上限。 |
| **局部重排 & 拖拽持久化** | 已完成任务自动锁定，突发变动仅触发局部重排；FullCalendar 支持 **0ms 零延迟磁吸拖拽**（横跨周视图对齐参考线 + 悬浮时间码 HUD + `+15m` 缓冲磁吸）与底部拉伸改时长，全状态持久化至 MySQL 8.0 并支持 `.ics` 导出。 |
| **极简工程级交互体验** | 基于 Ant Design Vue 4 构建 `100vh` 零外层滚动条自适应工作台，内置 8 套浅/深色高对比随机色板、深浅色主题一键切换与 ECharts 每日负荷警戒图。 |

---

## 界面与交互演示

### 时间轴磁吸拖拽 & 底部拉伸改时长（120 帧 · 30fps 实录）

> 展示跨天拖拽时的悬浮时间码 HUD、触发 `+15m` 休息缓冲时的蓝色磁吸对齐激光线、底部边沿平滑拉伸修改工时，以及拖越 DDL 后毫秒级触发硬约束告警与一键反思修复。

![时间轴磁吸拖拽与底部拉伸改时长演示](docs/screenshots/drag_magnetic_demo.gif)

### 极简工作台 · 浅色 / 深色双主题

<table>
  <tr>
    <td width="50%" align="center">
      <b>浅色模式 · 周视图与 7 节点反思轨迹</b><br/>
      <img src="docs/screenshots/light_week.png" alt="浅色模式周视图" />
    </td>
    <td width="50%" align="center">
      <b>深色模式 · Ant Design 原生 darkAlgorithm 适配</b><br/>
      <img src="docs/screenshots/dark_week.png" alt="深色模式周视图" />
    </td>
  </tr>
</table>

### PyTorch 估时 + BGE 考纲溯源抽屉 & ECharts 负荷分布

<table>
  <tr>
    <td width="50%" align="center">
      <b>右侧任务详情抽屉（PyTorch 置信度 + RAG 原文相似度）</b><br/>
      <img src="docs/screenshots/task_drawer.png" alt="任务详情与考纲溯源抽屉" />
    </td>
    <td width="50%" align="center">
      <b>每日学习负荷分布（1.0–12.0 h/天上限虚线实时联动）</b><br/>
      <img src="docs/screenshots/workload_chart.png" alt="每日学习负荷分布图" />
    </td>
  </tr>
</table>

---

## 系统架构

系统采用 **神经-符号（Neuro-Symbolic）双层架构**：大模型仅负责非结构化语义解析与初步排程，所有数学与时间硬约束由确定性符号校验器和拓扑求解器兜底。

```mermaid
flowchart LR
    U["用户输入<br/>(自然语言 / 考纲 / 固定课表)"] --> N1["Node 1 · Parser<br/>DeepSeek 意图拆解 + 作息窗 + 正则限额"]
    N1 --> N2["Node 2 · Dense RAG<br/>BAAI/bge-small-zh-v1.5 考纲召回"]
    N2 --> N3["Node 3 · PyTorch Estimator<br/>双头 MLP 预测难度 & 工时"]
    N3 --> N4["Node 4 · Planner<br/>DeepSeek 排程 / Kahn 拓扑负载均衡兜底"]
    N4 --> N5{"Node 5 · Symbolic Validator<br/>7 项确定性硬约束校验"}
    N5 -- "存在冲突 & 轮次 < 3" --> N6["Node 6 · Reflector<br/>生成结构化修复 Feedback"]
    N6 --> N4
    N5 -- "0 冲突通过" --> N7["Node 7 · Finalizer<br/>写入 MySQL 8.0 + SSE 推送前端"]
```

### 技术栈与运行环境

| 层级 | 核心选型 |
| :--- | :--- |
| **前端工程** | Vue 3.5 · Vite 6 · TypeScript · Ant Design Vue 4 · Tailwind CSS v4 · FullCalendar 6 · ECharts 5 · lucide-vue-next |
| **后端服务** | FastAPI · Pydantic v2 · SQLAlchemy 2.0 · PyMySQL · `pypdf` · Server-Sent Events (SSE) |
| **数据持久层** | MySQL 8.0（`InnoDB` / `utf8mb4_unicode_ci`，启动自动建库建表） |
| **AI 与深度学习** | LangGraph (`StateGraph`) · PyTorch · `sentence-transformers` (`BAAI/bge-small-zh-v1.5`) · OpenAI 兼容 API（DeepSeek / Qwen） |
| **训练与评测环境** | 本地 NVIDIA RTX 4060 Laptop GPU (8GB) · 可选扩展至 Google Colab Pro (T4 / L4 / A100) |

---

## 模型训练与消融实验

### 1. PyTorch 多任务估时模型（`TaskEstimatorNet`）

为避免模板复写导致的数据泄漏，项目构建了覆盖 **16 门大学课程共 668 条**多样化中文学习任务数据集，并采用**严格跨学科、零文本重合**划分：训练集 10 门课（452 条）、验证集 3 门未见课（108 条：计算机组成原理 / 软件工程 / 高等数学）、独立测试集 3 门未见课（108 条：编译原理 / 机器学习 / 信号与系统）。

使用 `ml_training/train_estimator.py` 在本地 RTX 4060 GPU 上以冻结的 `BAAI/bge-small-zh-v1.5` 提取 512 维句向量，联合优化 `L = CrossEntropy + SmoothL1`（AdamW，`lr = 2e-3`，30 Epochs），并在独立未见测试集上完成网络结构消融对比：

| 模型变体 | 验证集准确率 ↑ | 验证集时长 MAE ↓ | 未见学科测试集准确率 ↑ | 未见学科测试集 MAE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Probe**（无隐藏层 / 无 ReLU） | `90.74%` | `0.570h` | `87.96%` | `0.489h` |
| **Multi-Task MLP（无 Dropout）** | `86.11%` | `0.502h` | `85.19%` | `0.409h` |
| **Multi-Task MLP（ReLU + Dropout 0.2，Ours）** | `87.96%` | **`0.477h`** | `87.04%` | **`0.396h`** |

> **表格与指标解读**：
> - **指标含义**：`准确率 ↑` 表示“简单 / 中等 / 困难”三分类预测正确的比例（越高越好）；`时长 MAE ↓`（平均绝对误差）表示模型预测耗时与标注耗时的平均偏差，例如 **`0.396h` 约等于平均只差 24 分钟**（越低越好）。
> - **三组控制变量对比**：
>   1. `Linear Probe → MLP（无 Dropout）`：加入 128 维隐藏层与 `ReLU` 非线性激活后，未见学科时长误差从 `0.489h` 骤降至 `0.409h`，证明仅靠线性映射难以准确估时；但缺少正则化导致轻微过拟合，分类准确率略有回落（`85.19%`）。
>   2. `MLP（无 Dropout）→ Ours（ReLU + Dropout 0.2）`：引入 `Dropout(0.2)` 抑制小样本过拟合后，未见学科分类准确率回升至 **`87.04%`**（`+1.85%`），同时时长 MAE 进一步降至全场最低的 **`0.396h`**（较 Linear Probe 降低 **19.0%**）；对易混淆边界样例（如“睡前 20 分钟速览编译原理第 3 章目录”）亦可准确识别为 `easy · 0.5h`。
> - **推理集成**：最优验证轮次权重（第 29 轮）保存于 `ml_training/artifacts/task_estimator.pth`，指标明细位于 `ml_training/artifacts/estimator_metrics.json`，后端与 RAG 模块共享同一内存编码器实例。

![PyTorch 多任务模型训练曲线](ml_training/artifacts/training_curves.png)

> **训练曲线图解读（从左到右）**：
> - **左图（Multi-Task Loss）**：蓝线为训练集损失、橙线为 3 门未见学科验证集损失，二者同步平稳收敛且未出现验证损失反弹过拟合；灰色竖虚线标出最优保存点（第 29 轮）。
> - **中图（Difficulty Classification Accuracy）**：绿线为未见学科验证集难度准确率（稳定在 `88%` 左右），水平虚线为 3 门独立测试集最终准确率 **`87.0%`**。
> - **右图（Duration Regression MAE）**：橙线为验证集小时误差（由初期 `0.98h` 收敛至 `0.48h`），水平虚线为独立测试集最终误差 **`0.40h`**。

### 2. 30 场景真实消融对比实验

在 `eval/test_cases_30.json`（覆盖单科常规、多科 DDL、满课高压、突发重排 4 类共 30 条测试场景）上运行 `eval/run_benchmark.py`，逐层对比纯大模型直出、单轮反思与完整神经-符号架构的硬指标：

| 方案 | 时间 / 课表冲突率 ↓ | 单日超载率 ↓ | DDL 满足率 ↑ | 100% 零冲突率 ↑ | 平均轮次 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1 (`DeepSeek Zero-shot`)** | `60.0%` | `100.0%` | `100.0%` | `0.0%` | `1.0` |
| **Baseline 2 (`DeepSeek + 1x Reflect`)** | `26.7%` | `100.0%` | `100.0%` | `0.0%` | `2.0` |
| **Ours (`Neuro-Symbolic Reflection Agent`)** | **`0.0%`** | **`33.3%`** | **`100.0%`** | **`50.0%`** | `3.5` |

> **方案与指标解读**：
> - **对比方案**：`Baseline 1` 为纯 DeepSeek 一次生成、不做校验；`Baseline 2` 加入校验器报错但仅允许大模型自我反思重写 1 轮；`Ours` 为完整神经-符号多轮反思闭环 + Kahn 拓扑负载均衡兜底。
> - **指标含义**：`时间 / 课表冲突率 ↓` 指任务互撞或撞固定课表的场景占比（越低越好）；`单日超载率 ↓` 指存在任意一天超过学习上限的占比（越低越好）；`DDL 满足率 ↑` 指所有任务均不晚于截止日期的占比（越高越好）；`100% 零冲突率 ↑` 指 7 项硬约束全部零违规的完美通过占比（越高越好）。
> - **实验结论**：
>   - `Baseline 1 → Baseline 2`：加入符号校验与 1 轮 LLM 反思后，时间/课表冲突率从 `60.0%` 骤降至 `26.7%`，但纯大模型仍不擅长多日工时精确累加；
>   - `Baseline 2 → Ours`：引入神经-符号拓扑求解兜底后，红柱冲突率彻底归零（**`0.0%`**），绿柱零冲突通过率由 `0%` 提升至 **`50.0%`**；剩余 `33.3%` 单日超载全部来自 `high_pressure` 组 10 条物理总工时超过 `5 天 × 3.5h = 17.5h` 上限的无解极限用例，系统选择诚实告警而不擅自删减任务，且仍保持 `0%` 时间重叠。

![30 场景对比评测柱状图](eval/benchmark_results.png)

---

## 快速开始

### 前置依赖
- Python `3.10+`（推荐使用 Conda 虚拟环境）
- Node.js `20+` & npm
- MySQL `8.0+`（本地运行，支持自动建库建表）

### 1. 启动后端（FastAPI + LangGraph + BGE RAG + MySQL 8.0）

```bash
cd backend
cp .env.example .env
```

编辑 `backend/.env`：

```dotenv
DATABASE_URL=mysql+pymysql://root:你的密码@127.0.0.1:3306/smart_study_planner?charset=utf8mb4
LLM_API_KEY=你的_DeepSeek_或兼容_API_Key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
ENABLE_LOCAL_BGE=1
```

安装依赖并启动：

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

> 首次启动会自动创建 `smart_study_planner` 数据库及 `syllabus_docs`、`schedule_versions` 表（亦可手动执行 `backend/sql/init_mysql.sql`）。

### 2. 启动前端（Vue 3 + Ant Design Vue 4）

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

浏览器打开 `http://127.0.0.1:5173/`（Vite 开发代理会自动将 `/api/*` 转发至 `127.0.0.1:8000`）。

### 3. 运行测试、重训模型与复现评测

```bash
# 运行后端接口与硬约束单元测试（5/5 passed）
cd backend && pytest tests/test_api.py -v

# 在本地 GPU 重训 PyTorch 任务估时模型（约 15 秒，导出 .pth 与训练曲线）
python ml_training/train_estimator.py

# 复现 30 场景对比评测并导出柱状图
python eval/run_benchmark.py
```

---

## API 参考

| Method | Endpoint | 说明 |
| :---: | :--- | :--- |
| `GET` | `/api/health` | 检查 MySQL、BGE RAG、PyTorch 模型与 LLM 配置状态 |
| `GET` | `/api/demo-presets` | 拉取快捷演示场景与对齐指定周（`?start_date=YYYY-MM-DD`）的示例固定课表 |
| `GET` | `/api/docs` | 获取知识库考纲列表与切块数量 |
| `POST` | `/api/docs/upload` | 上传 `.pdf / .md / .txt` 考纲，切块并实时重建 BGE 向量矩阵 |
| `POST` | `/api/plan/stream` | SSE 流式执行 7 节点 LangGraph 规划 / 局部重排并持久化至 MySQL |
| `POST` | `/api/validate` | 7 项硬约束确定性实时校验 |
| `GET` | `/api/schedules/versions` | 查询 MySQL 中持久化的历史排程记录 |
| `PATCH` | `/api/blocks/{block_id}` | 更新任务时段、工时或完成锁定态并实时复校 |
| `PUT` | `/api/fixed-slots` | 同步增删、清空或恢复固定课表并实时复校 |
| `GET` | `/api/export/ics` | 导出标准 RFC 5545 `.ics` 日历文件 |

---

## 目录结构

```text
smart-study-planner/
├── backend/
│   ├── app/
│   │   ├── main.py                  # 10 个 REST / SSE / 上传 / 导出接口
│   │   ├── schemas.py               # Pydantic v2 数据模型与约束契约
│   │   ├── db.py                    # SQLAlchemy 2.0 + MySQL 8.0 自动建库建表
│   │   ├── agent/
│   │   │   ├── validator.py         # 7 项零容忍确定性硬约束校验器
│   │   │   ├── nodes.py             # 动态解析 + BGE RAG + 反思闭环 + Kahn 拓扑求解器
│   │   │   └── graph.py             # LangGraph StateGraph 条件边状态机
│   │   ├── rag/vector_store.py      # 章节切块 + BAAI/bge-small-zh-v1.5 稠密检索
│   │   └── ml/estimator.py          # PyTorch task_estimator.pth 推理封装
│   ├── tests/test_api.py            # pytest 自动化测试套件
│   ├── sql/init_mysql.sql           # MySQL 8.0 建表脚本
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.vue                  # 100vh 极简双栏工作台（深浅色、12h 滑块、课表管理）
│   │   ├── components/
│   │   │   ├── ScheduleCalendar.vue # FullCalendar 0ms 磁吸拖拽 + 对齐参考线 + 时间码 HUD
│   │   │   ├── WorkloadChart.vue    # ECharts 每日负荷分布与警戒线
│   │   │   ├── AgentTracePanel.vue  # LangGraph SSE 节点执行时间轴
│   │   │   └── TaskDetailModal.vue  # 右侧滑出抽屉（PyTorch 估时 + RAG 原文溯源）
│   │   ├── api.ts
│   │   └── style.css
│   └── package.json
├── ml_training/
│   ├── generate_dataset.py          # 跨学科零泄漏多样化学习任务数据构造脚本
│   ├── train_estimator.py           # 本地 RTX 4060 PyTorch 训练与三组消融脚本
│   ├── train_estimator_colab.ipynb  # Colab Pro 训练 Notebook
│   ├── data/                        # study_tasks_{train,val,test}.csv (668 条)
│   └── artifacts/                   # task_estimator.pth / training_curves.png / estimator_metrics.json
├── eval/
│   ├── test_cases_30.json           # 30 条分级排程约束基准测试集
│   ├── run_benchmark.py             # 并发消融评测与出图脚本
│   ├── run_benchmark_colab.ipynb    # Colab Pro 评测 Notebook
│   └── benchmark_results.{json,png} # 实测指标与对比柱状图
└── docs/screenshots/                # 120 帧拖拽动图与多视角界面截图
```
