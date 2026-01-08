# LLM4BC - Refactored Orchestrator-Subagent Architecture

## 概述 (Overview)

本项目已使用 **Orchestrator-Subagent 模式** 和 **LangChain 1.0** 进行重构。

This project has been refactored using the **Orchestrator-Subagent pattern** with **LangChain 1.0**.

### 架构 (Architecture)

```
User Query
    ↓
┌─────────────────────────────────────────┐
│      Orchestrator Agent                 │
│  (Query Decomposition)                  │
│                                         │
│  Decomposes query into:                 │
│  1. SQL Task                            │
│  2. Data Processing Task                │
│  3. Visualization Task                  │
└─────────────────────────────────────────┘
    ↓           ↓            ↓
┌─────────┐ ┌──────────┐ ┌──────────────┐
│   SQL   │→│   Data   │→│Visualization │
│ Subagent│ │Processing│ │  Subagent    │
│         │ │ Subagent │ │              │
└─────────┘ └──────────┘ └──────────────┘
```

## 主要组件 (Main Components)

### 1. Orchestrator Agent (主编排器)
- 接收用户查询
- 将查询拆解成三个部分
- 按顺序调用三个子代理
- 管理整体工作流

### 2. SQL Subagent (SQL 子代理)
- 读取所有表的元数据 (metadata)
- 检查任务是否可完成
- 读取所需表的详细数据
- 生成 SQL 查询
- **双层安全检查**:
  - 软检查: LLM 检查语法和安全性
  - 硬检查: 硬编码检查 DELETE, DROP 等危险操作
- 执行 SQL 并保存结果到 FileSystem
- 返回成功/失败状态

### 3. Data Processing Subagent (数据处理子代理)
- 读取 SQL 子代理保存的数据
- 使用 **Think Tool** 分析任务是否清晰
- 检查逻辑错误、不清楚的地方(如缺失值处理)
- 生成数据处理脚本
- 使用 Bash Tool 保存并执行脚本
- 将处理后的数据保存到 FileSystem
- 返回成功/失败状态

### 4. Visualization Subagent (可视化子代理)
- 读取拆解的可视化任务
- 检查数据 schema
- 生成可视化脚本
- 使用 Bash Tool 保存并执行
- 将结果图片保存到 FileSystem
- 返回成功/失败状态

## 工具 (Tools)

### agents/tools.py
- `read_table_metadata_list`: 读取所有表的元数据列表
- `read_table_schemas`: 读取指定表的详细 schema
- `check_sql_safety`: 硬编码 SQL 安全检查
- `save_file_to_filesystem`: 保存文件到 FileSystem
- `read_file_from_filesystem`: 从 FileSystem 读取文件
- `read_csv_schema`: 读取 CSV 文件的 schema
- `execute_bash_command`: 执行 Bash 命令
- `think_and_analyze`: Think Tool - 分析任务需求

## 安装 (Installation)

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量 (.env 文件)
OPENAI_API_KEY=your_openai_api_key_here
DATABASE_URL=postgresql+psycopg2://user:pass@host:port/dbname
LANGCHAIN_PROJECT=llm4bc
```

## 使用方法 (Usage)

### 基本用法

```bash
python main.py --query "Your natural language query here"
```

### 示例

```bash
# 示例 1: 简单的数据检索
python main.py --query "Get the top 10 transactions from epoch 280"

# 示例 2: 数据检索 + 处理
python main.py --query "Get all pools in epoch 280 and calculate their median stakes"

# 示例 3: 完整工作流(检索 + 处理 + 可视化)
python main.py --query "Get stake distribution in epoch 280, calculate Gini index, and create a bar chart"

# 示例 4: 详细日志
python main.py --query "Your query" --verbose
```

### 参数说明

- `--query, -q`: 必需，自然语言查询
- `--model, -m`: 可选，使用的 OpenAI 模型 (默认: gpt-4o)
- `--verbose, -v`: 可选，打印详细执行日志

## 目录结构 (Directory Structure)

```
LLM4BC/
├── agents/                      # 新的代理系统
│   ├── __init__.py             # 模块初始化
│   ├── shared.py               # 共享的状态和工具
│   ├── tools.py                # 所有工具定义
│   ├── orchestrator.py         # 主编排器
│   ├── sql_subagent.py         # SQL 子代理
│   ├── data_processing_subagent.py  # 数据处理子代理
│   └── visualization_subagent.py    # 可视化子代理
├── main.py                     # 主入口
├── requirements.txt            # 依赖(已更新到 LangChain 1.0)
├── dbschema/                   # 数据库 schema 定义
│   ├── table_index.txt        # 表索引
│   └── cardano_tables/        # 各表的详细 schema
├── results/                    # 结果目录
│   ├── case1/                 # 每个查询的结果
│   │   ├── query_result.csv
│   │   ├── processed_data.csv
│   │   ├── visualization.png
│   │   └── ...
│   └── case2/
└── README_REFACTORED.md       # 本文档
```

## 工作流程 (Workflow)

1. **初始化**: 创建新的 case 目录
2. **查询拆解**: Orchestrator 将用户查询分解为三个任务
3. **SQL 执行**:
   - 读取表元数据
   - 检查任务可行性
   - 读取所需表的详细 schema
   - 生成 SQL
   - 软检查 (LLM)
   - 硬检查 (硬编码规则)
   - 执行并保存结果
4. **数据处理** (如果需要):
   - 读取 SQL 结果
   - Think Tool 分析任务
   - 生成处理脚本
   - 执行并保存结果
5. **可视化** (如果需要):
   - 读取处理后的数据
   - 分析可视化需求
   - 生成可视化脚本
   - 执行并保存图片
6. **总结**: 生成完整的执行报告

## 安全特性 (Security Features)

### 双层 SQL 安全检查

1. **软检查 (Soft Check)**:
   - 使用 LLM 检查 SQL 语法
   - 检查常见错误(类型不匹配、NULL 处理等)
   - 提供修正建议

2. **硬检查 (Hard Check)**:
   - 硬编码检查危险关键字
   - 阻止: DELETE, DROP, TRUNCATE, ALTER, INSERT, UPDATE, etc.
   - 如果检测到危险操作,立即终止执行

## 与旧版本的区别 (Differences from Old Version)

| 特性 | 旧版本 | 新版本 (重构后) |
|-----|--------|----------------|
| 架构 | 独立的 agents | Orchestrator-Subagent 模式 |
| LangChain | 旧版本 | 1.0+ (最新版) |
| 查询拆解 | 手动 | 自动拆解 |
| 工作流管理 | 分散 | 统一管理 |
| 安全检查 | 单层 | 双层(软+硬) |
| 错误处理 | 基础 | 完善的重试机制 |
| Think Tool | 无 | 有(分析任务需求) |
| 可视化 | 独立脚本 | 集成子代理 |

## 开发和扩展 (Development and Extension)

### 添加新的工具

在 `agents/tools.py` 中添加新的 `@tool` 装饰的函数:

```python
from langchain_core.tools import tool

@tool
def your_new_tool(param: str) -> str:
    """Tool description"""
    # Your implementation
    return result
```

### 修改子代理行为

编辑对应的子代理文件:
- `agents/sql_subagent.py`
- `agents/data_processing_subagent.py`
- `agents/visualization_subagent.py`

### 自定义 Orchestrator

编辑 `agents/orchestrator.py` 来修改:
- 查询拆解逻辑
- 子代理调用顺序
- 错误处理策略

## 故障排除 (Troubleshooting)

### 问题: SQL 安全检查误报

**解决**: 修改 `agents/tools.py` 中的 `check_sql_safety` 函数

### 问题: 数据处理脚本执行失败

**解决**:
1. 使用 `--verbose` 查看详细错误
2. 检查 `results/caseN/processing_script.py`
3. 手动运行脚本查看错误

### 问题: 可视化生成失败

**解决**:
1. 确保安装了 matplotlib 和 seaborn
2. 检查数据格式是否正确
3. 查看 `results/caseN/visualization_script.py`

## 许可证 (License)

MIT License

## 贡献 (Contributing)

欢迎提交 Issues 和 Pull Requests!

## 联系方式 (Contact)

如有问题,请提交 Issue。
