# LLM驱动的动态专家配权机制

## 概述

本实现在原有双Agent轨迹预测框架中引入了LLM驱动的动态专家配权机制。系统将不同预测方法视为独立的"专家"，通过LLM元策略模块动态调整各专家的融合权重。

## 架构设计

### 核心组件

1. **专家系统** (`expert_system.py`)
   - `OneHopTransitionExpert`: 基于一跳直接转移概率
   - `UserHistoryExpert`: 基于用户历史偏好
   - `IncrementalGraphExpert`: 基于增量图学习的新模式
   - `CategoryPreferenceExpert`: 基于用户category偏好（可选）

2. **LLM元策略模块** (`llm_meta_policy.py`)
   - `LLMMetaPolicy`: 动态调整专家权重的元策略
   - `EvaluationFeedback`: 结构化评估反馈
   - `UserSummary`: 用户行为摘要
   - 规则策略作为LLM的回退方案

3. **主工作流** (`run_llm.py`)
   - `prediction_agent`: 使用专家系统进行预测
   - `evaluate_agent`: 更新增量图并生成反馈
   - LLM元策略根据反馈动态调整权重（待集成）

## 工作流程

### 1. 初始化
```python
# 创建专家系统
expert_system = ExpertSystem(use_category_preference=True)

# 初始化专家权重（均匀分配）
expert_weights = {
    'one_hop_transition': 0.25,
    'user_history': 0.25,
    'incremental_graph': 0.25,
    'category_preference': 0.25
}
```

### 2. 预测阶段（Prediction Agent）
```python
# 获取所有专家的独立预测
expert_predictions = expert_system.get_expert_predictions(
    graph, user_id, current_poi, incremental_graph
)

# 使用当前专家权重融合预测
candidates = expert_system.fuse_predictions(
    expert_predictions, expert_weights, top_k=10
)
```

### 3. 评估阶段（Evaluate Agent）
- 根据预测结果更新增量图
- 生成结构化评估反馈（Recall@K、rank分布、错误模式）
- LLM元策略根据反馈调整权重（下一步集成）

### 4. 闭环调节
LLM元策略基于以下信息动态调整权重：
- 上一轮的专家权重（决策先验）
- 用户轨迹摘要（行为特征）
- 评估反馈（性能变化、错误模式）

## 使用方法

### 运行完整流程

```bash
cd /Users/wanghaoning/Documents/A_PAPER/testagent/agents
python run_llm.py
```

### 自定义配置

```python
# 在run_llm.py的main函数中修改
target_users = list(range(10))  # 用户范围
max_rounds = 20                  # 最大轮次
top_k = 10                       # Top-K预测

incremental_graphs = run_workflow(
    graph_path=str(graph_path),
    traj_path=str(traj_path),
    target_users=target_users,
    max_rounds=max_rounds,
    top_k=top_k
)
```

## 专家权重调整策略

### 当前实现：规则策略

```python
# 规则1: 根据整体表现调整
if recall_at_k > 0.5:
    expert_weights['incremental_graph'] *= 1.1  # 增加增量图权重
else:
    expert_weights['one_hop_transition'] *= 1.1  # 增加基础方法权重

# 规则2: 根据错误模式调整
if error_patterns['cold_start'] > 10:
    expert_weights['user_history'] *= 1.2  # 增加历史权重

if error_patterns['category_mismatch'] > 10:
    expert_weights['category_preference'] *= 1.2  # 增加偏好权重
```

### 未来集成：LLM策略

```python
# LLM根据结构化提示动态生成权重
prompt = f"""
当前权重: {previous_weights}
用户摘要: {user_summaries}
评估反馈: {evaluation_feedback}

请调整专家权重以优化下一轮预测...
"""

new_weights = llm_client.generate(prompt)
```

## 评估指标

- **Recall@K**: ground_truth是否在topk候选中
- **Hit Rank**: ground_truth在topk中的排名
- **错误模式**: 冷启动、类别错配、热门偏置等

## 文件说明

- `expert_system.py`: 专家系统实现
- `llm_meta_policy.py`: LLM元策略模块
- `run_llm.py`: 完整工作流（LLM版本）
- `run.py`: 原始工作流（非专家系统版本）
- `evaluate.py`: 评测脚本

## 对比实验

```bash
# 运行原始方法
python run.py

# 运行专家系统方法
python run_llm.py

# 评测
python evaluate.py
```

## 未来改进

1. **集成真实LLM**
   - 接入OpenAI API或Anthropic API
   - 实现结构化输出解析

2. **增强评估反馈**
   - 添加更详细的错误模式分析
   - 生成用户行为摘要

3. **多目标优化**
   - 平衡准确率与多样性
   - 考虑计算成本

4. **实验对比**
   - 规则策略 vs LLM策略
   - 不同专家组合的消融实验

## 技术特点

✅ **模块化设计**: 专家系统、元策略、工作流完全解耦

✅ **可扩展性**: 易于添加新专家或新的权重调整策略

✅ **可控性**: LLM仅在策略层，预测层保持可复现

✅ **回退机制**: 规则策略作为LLM失败时的备用方案

✅ **跨轮次学习**: 通过增量图和权重调整形成闭环

## 联系

如有问题或建议，请联系项目维护者。