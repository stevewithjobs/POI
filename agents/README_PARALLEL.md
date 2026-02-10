# 并行批处理指南

## 概述

`run_llm_parallel.py` 实现了**批次间并行，批次内串行**的处理策略，避免了多线程共享资源的问题。

## 工作原理

```
总用户: [0, 1, 2, ..., 999]
         ↓ 分批
Batch 0: [0-49]   ──┐
Batch 1: [50-99]  ──┼─→ 4个进程并行处理
Batch 2: [100-149]──┤
Batch 3: [150-199]──┘
...
         ↓ 合并
最终结果: {0: graph_0, 1: graph_1, ..., 999: graph_999}
```

### 为什么这样设计？

- ❌ **多线程并行**: 共享原始图 + expert_system → 卡死
- ✅ **批次间并行**: 每个进程独立内存 → 无共享问题
- ✅ **批次内串行**: 简单稳定 → 保证正确性

## 快速开始

### 1. 基本使用

```bash
python agents/run_llm_parallel.py
```

默认配置：
- 处理 1000 个用户
- 每批 50 个用户（共20批）
- 4 个进程并行

### 2. 自定义配置

编辑 `run_llm_parallel.py` 的 `main()` 函数：

```python
# 用户配置
all_users = list(range(2000))   # 处理2000个用户
batch_size = 100                 # 每批100个用户
num_processes = 8                # 8个进程并行

# 训练配置
max_rounds = 30                  # 30轮迭代
top_k = 10                       # Top-10预测
```

### 3. 处理特定用户

```python
# 只处理用户 100-199
all_users = list(range(100, 200))
batch_size = 25
num_processes = 4
```

## 性能对比

### 单进程（串行）
```
1000 用户 × 20 轮 = 10 小时
```

### 4进程并行（批次间）
```
1000 用户 ÷ 4 进程 ≈ 2.5 小时 (4x加速)
```

### 8进程并行（批次间）
```
1000 用户 ÷ 8 进程 ≈ 1.5 小时 (6-7x加速)
```

## 输出说明

### 终端输出

```
================================================================================
并行批处理工作流 (批次间并行，批次内串行)
================================================================================

配置信息:
  总用户数: 1000
  批次大小: 50
  并行进程数: 4
  最大轮数: 20
  Top-K: 5

批次信息:
  总批次数: 20
  预计总耗时: ~25.0 分钟

================================================================================
开始并行处理...
================================================================================

[Batch 0] 开始处理
  用户范围: 0 - 49
  用户数量: 50

[Batch 1] 开始处理
  用户范围: 50 - 99
  用户数量: 50

...

[Batch 0] ✅ 完成!
  处理用户数: 50
  总节点数: 1250
  总边数: 3400
  耗时: 245.3秒

********************************************************************************
总进度: 1/20 (5.0%)
已完成批次: [0]
********************************************************************************

...

================================================================================
✅ 全部完成!
================================================================================

结果统计:
  成功批次: 20/20
  失败批次: 0
  处理用户数: 1000
  总节点数: 25000
  总边数: 68000
  总耗时: 25.3 分钟
  平均每批: 75.9 秒

保存位置:
  增量图: /path/to/incremental_graphs.gpickle
  中间结果: /path/to/batches/
```

### 生成的文件

```
database/
├── incremental_graphs.gpickle  # 最终合并结果
└── batches/                     # 中间结果（可选）
    ├── batch_0.gpickle
    ├── batch_1.gpickle
    └── ...
```

## 容错机制

### 自动保存中间结果

```python
save_intermediate = True  # 默认开启
```

每个批次完成后自动保存，即使某批次失败，其他批次的结果也不会丢失。

### 失败批次重新运行

如果某个批次失败，脚本会给出重新运行的命令：

```bash
# 单独运行失败的批次
python -c "from run_llm_parallel import run_batch; \
run_batch(5, list(range(250, 300)), 'graph.gpickle', 'traj.jsonl', 20, 5)"
```

### 手动合并结果

如果需要手动合并中间结果：

```python
import pickle
from pathlib import Path

intermediate_dir = Path("database/batches")
all_graphs = {}

for batch_file in sorted(intermediate_dir.glob("batch_*.gpickle")):
    with open(batch_file, 'rb') as f:
        batch_graphs = pickle.load(f)
        all_graphs.update(batch_graphs)

# 保存合并结果
with open("database/incremental_graphs.gpickle", 'wb') as f:
    pickle.dump(all_graphs, f)
```

## 资源消耗

### 内存

每个进程会加载完整的原始图：
```
原始图大小: ~2GB
4个进程: ~8GB 内存占用
8个进程: ~16GB 内存占用
```

**建议**: 根据可用内存调整 `num_processes`

### CPU

```
理想配置:
- 8核CPU: num_processes = 4-6
- 16核CPU: num_processes = 8-12
- 32核CPU: num_processes = 16-24
```

### 磁盘

中间结果（可选）：
```
每批次: ~50MB
20批次: ~1GB
```

## 最佳实践

### 1. 批次大小选择

```python
# 小批次（推荐）
batch_size = 50   # 快速反馈，容易调试

# 中批次
batch_size = 100  # 平衡效率和反馈速度

# 大批次
batch_size = 200  # 减少进程切换开销
```

### 2. 进程数选择

```python
import os

# 保守策略
num_processes = os.cpu_count() // 2

# 激进策略
num_processes = os.cpu_count() - 2

# 手动指定
num_processes = 8
```

### 3. 分阶段处理

```python
# 阶段1: 小规模测试
all_users = list(range(100))
batch_size = 25
num_processes = 4

# 阶段2: 全量处理
all_users = list(range(10000))
batch_size = 100
num_processes = 8
```

## 故障排查

### 问题1: 内存不足

```
MemoryError: Unable to allocate...
```

**解决**: 减少 `num_processes`

```python
num_processes = 2  # 降低并行度
```

### 问题2: 进程卡住

```
某个批次长时间无输出
```

**解决**:
1. 检查该批次的用户数据是否异常
2. 单独运行该批次调试
3. 减小 `batch_size`

### 问题3: 磁盘空间不足

```
OSError: No space left on device
```

**解决**: 禁用中间结果保存

```python
save_intermediate = False
```

## 与 run_llm.py 的对比

| 特性 | run_llm.py | run_llm_parallel.py |
|------|------------|---------------------|
| 处理方式 | 串行 | 批次间并行 |
| 速度 | 慢 | 快（4-8x） |
| 内存占用 | 低 | 高 |
| 稳定性 | 高 | 高 |
| 容错能力 | 一般 | 强（批次独立） |
| 适用场景 | 小规模 | 大规模 |

## 总结

✅ **推荐使用场景**: 100+ 用户，需要快速训练
⚠️ **不推荐**: 内存 < 8GB，或只有少量用户
💡 **技巧**: 先小批量测试，再全量运行