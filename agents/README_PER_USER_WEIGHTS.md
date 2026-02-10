# Per-User 权重更新机制

## 概述

实现了针对每个用户的个性化专家权重更新机制，权重保存在用户的增量图节点中，支持训练和推理阶段使用。

## 核心特性

### 1. Per-User 权重存储
- **状态结构**: `expert_weights: Dict[int, Dict[str, float]]`
  - 格式: `{user_id: {expert_name: weight}}`
  - 每个用户维护独立的专家权重

### 2. 权重保存到图节点
- 在每轮评估后，将用户权重保存到增量图的用户节点
- 节点ID格式: `user_{user_id}`
- 节点属性:
  - `node_type`: "user"
  - `user_id`: 用户ID
  - `expert_weights`: 专家权重字典
  - `weights_updated_round`: 权重更新轮次

### 3. 推理时从图中读取权重
- 优先从图节点读取权重
- 如果图中没有权重，使用state中的权重
- 如果都没有，使用默认均匀权重

## 工作流程

### 训练阶段
```
Round N:
  1. PredictionAgent.adjust_expert_weights()
     ├─ 尝试从图节点读取上一轮权重
     ├─ 基于用户行为和反馈调整权重
     └─ 返回 {user_id: {expert: weight}}

  2. PredictionAgent.predict()
     └─ 每个用户使用自己的权重进行预测

  3. EvaluateAgent.evaluate()
     └─ 将更新后的权重保存到图节点
```

### 推理阶段
```
新用户预测:
  1. 加载增量图（包含训练好的权重）
  2. 从图节点读取用户权重
  3. 使用该权重进行预测
```

## 代码示例

### 训练模式
```python
# 运行训练（自动保存权重到图节点）
incremental_graphs = run_workflow(
    graph_path=str(graph_path),
    traj_path=str(traj_path),
    target_users=[10, 11, 12],
    max_rounds=20,
    top_k=5
)

# 保存包含权重的增量图
save_incremental_graphs(incremental_graphs, "incremental_graphs.gpickle")
```

### 推理模式
```python
# 加载包含权重的增量图
with open("incremental_graphs.gpickle", 'rb') as f:
    incremental_graphs = pickle.load(f)

# 检查用户权重
user_id = 10
if user_id in incremental_graphs:
    user_graph = incremental_graphs[user_id]
    user_node_id = f"user_{user_id}"
    if user_node_id in user_graph:
        weights = user_graph.nodes[user_node_id].get('expert_weights')
        print(f"User {user_id} weights: {weights}")

# 使用增量图进行预测（自动读取权重）
# 预测逻辑会自动从图节点读取权重
```

### 查看用户节点信息
```python
def inspect_user_weights(incremental_graph, user_id):
    """查看用户的权重信息"""
    user_node_id = f"user_{user_id}"
    if user_node_id in incremental_graph:
        node_data = incremental_graph.nodes[user_node_id]
        print(f"User {user_id} 节点信息:")
        print(f"  - 节点类型: {node_data.get('node_type')}")
        print(f"  - 专家权重: {node_data.get('expert_weights')}")
        print(f"  - 更新轮次: {node_data.get('weights_updated_round')}")
    else:
        print(f"User {user_id} 没有用户节点")
```

## 权重读取优先级

1. **图节点权重** (最高优先级)
   - 从 `incremental_graph.nodes[user_node_id]['expert_weights']` 读取

2. **State中的权重** (中等优先级)
   - 从 `state['expert_weights'][user_id]` 读取

3. **默认均匀权重** (最低优先级)
   - `{expert_name: 1.0/num_experts for expert_name in expert_names}`

## 优势

1. **个性化**: 每个用户有独立的权重，适应不同用户行为模式
2. **持久化**: 权重保存在图中，训练一次可重复使用
3. **可追溯**: 记录权重更新轮次，便于调试和分析
4. **灵活性**: 支持训练和推理两种模式
5. **兼容性**: 保持向后兼容，新用户使用默认权重

## 注意事项

1. 确保在评估阶段调用 `_save_user_weights_to_graph()` 保存权重
2. 推理时加载的图必须包含训练好的权重
3. 新用户或图中没有权重的用户会使用默认均匀权重
4. 权重在每轮结束时保存，中途中断不会丢失已保存的权重