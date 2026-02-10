"""
评测脚本（适配LLM元策略和Per-User权重）

评测方法：
对于每个用户轨迹中的每个转移(poi_i -> poi_j)，
使用专家系统和用户权重预测下一个POI，检查poi_j是否在预测结果中

特点：
- 支持从增量图中读取per-user权重
- 使用ExpertSystem进行预测
- 支持多种评测指标: Accuracy@K, MRR, NDCG@K
"""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import math

import networkx as nx

# 导入专家系统
from expert_system import ExpertSystem


# ============================================================
# 数据加载
# ============================================================

def load_trajectories(filepath: str) -> List[dict]:
    """加载轨迹数据"""
    trajectories = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            trajectories.append(json.loads(line.strip()))
    return trajectories


# ============================================================
# 权重读取
# ============================================================

def get_user_weights_from_graph(user_id: int, user_graph: nx.DiGraph,
                                default_weights: Dict[str, float]) -> Dict[str, float]:
    """
    从用户增量图中读取权重

    Args:
        user_id: 用户ID
        user_graph: 用户的增量图
        default_weights: 默认权重（如果图中没有权重）

    Returns:
        用户的专家权重
    """
    user_node_id = f"user_{user_id}"

    # 如果图中存在用户节点且有权重属性，则使用该权重
    if user_node_id in user_graph and 'expert_weights' in user_graph.nodes[user_node_id]:
        weights = user_graph.nodes[user_node_id]['expert_weights'].copy()
        updated_round = user_graph.nodes[user_node_id].get('weights_updated_round', 'N/A')
        print(f"  User {user_id}: 从图节点读取权重 (更新于Round {updated_round})")
        return weights

    # 否则返回默认权重
    print(f"  User {user_id}: 使用默认权重（图中无用户节点）")
    return default_weights.copy()


# ============================================================
# 预测函数（使用专家系统）
# ============================================================

def predict_with_expert_system(graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                               incremental_graph: nx.DiGraph,
                               expert_system: ExpertSystem,
                               user_weights: Dict[str, float],
                               top_k: int = 10) -> List[Tuple[int, float]]:
    """
    使用专家系统预测用户下一个POI的top_k候选

    Args:
        graph: 原始图
        user_id: 用户ID
        current_poi: 当前POI
        incremental_graph: 用户增量图
        expert_system: 专家系统实例
        user_weights: 用户权重
        top_k: 返回前k个候选

    Returns:
        [(poi_id, score), ...]
    """
    # 获取所有专家的独立预测
    expert_predictions = expert_system.get_expert_predictions(
        graph,
        user_id,
        current_poi,
        incremental_graph
    )

    # 使用用户权重融合预测
    candidates = expert_system.fuse_predictions(
        expert_predictions,
        user_weights,
        top_k=top_k
    )

    return candidates


# ============================================================
# 评测指标
# ============================================================

def hit_at_k(predicted: List[int], ground_truth: int, k: int) -> int:
    """Hit@K: 真值是否在前K个预测中"""
    return 1 if ground_truth in predicted[:k] else 0


def mrr(predicted: List[int], ground_truth: int) -> float:
    """MRR (Mean Reciprocal Rank): 真值排名的倒数"""
    try:
        rank = predicted.index(ground_truth) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0


def ndcg_at_k(predicted: List[int], ground_truth: int, k: int) -> float:
    """NDCG@K: 归一化折扣累积增益"""
    for i, poi in enumerate(predicted[:k]):
        if poi == ground_truth:
            return 1.0 / math.log2(i + 2)
    return 0.0


# ============================================================
# 评测函数
# ============================================================

def evaluate_on_trajectory(graph: nx.MultiDiGraph, trajectories: List[dict],
                           incremental_graphs: Dict[int, nx.DiGraph],
                           expert_system: ExpertSystem,
                           use_graph_weights: bool = True,
                           top_k_list: List[int] = [1, 5, 10],
                           last_only: bool = False) -> Dict[str, float]:
    """
    使用专家系统在原始轨迹上评测

    Args:
        graph: 原始图
        trajectories: 用户轨迹列表
        incremental_graphs: 用户增量图字典
        expert_system: 专家系统实例
        use_graph_weights: 是否从图中读取用户权重（True）还是使用默认均匀权重（False）
        top_k_list: 评测的K值列表
        last_only: 如果为True，只评测每条轨迹的最后一步预测

    Returns:
        评测结果字典
    """
    metrics = {f'Hit@{k}': [] for k in top_k_list}
    metrics['MRR'] = []
    metrics.update({f'NDCG@{k}': [] for k in top_k_list})

    total_transitions = 0
    valid_predictions = 0

    # 默认权重（均匀分配）
    default_weights = {name: 1.0 / len(expert_system.expert_names)
                      for name in expert_system.expert_names}

    print(f"\n{'='*60}")
    print("权重读取模式:")
    print(f"  使用图节点权重: {'是' if use_graph_weights else '否'}")
    print(f"{'='*60}\n")

    for traj in trajectories:
        user_id = traj['user_id']
        visits = traj['visits']

        if len(visits) < 2:
            continue

        # 获取用户增量图
        user_inc_graph = incremental_graphs.get(user_id, nx.DiGraph())

        # 获取用户权重
        if use_graph_weights:
            user_weights = get_user_weights_from_graph(user_id, user_inc_graph, default_weights)
        else:
            user_weights = default_weights.copy()
            print(f"  User {user_id}: 使用默认均匀权重")

        # 如果只评测最后一步，则只取最后一个转移
        if last_only:
            indices = [len(visits) - 2]  # 倒数第二个位置 -> 最后一个位置
        else:
            indices = range(len(visits) - 1)

        for i in indices:
            current_poi = visits[i]['poi_id']
            ground_truth = visits[i + 1]['poi_id']
            total_transitions += 1

            # 使用专家系统预测
            predictions = predict_with_expert_system(
                graph, user_id, current_poi,
                user_inc_graph,
                expert_system,
                user_weights,
                top_k=max(top_k_list)
            )
            predicted_pois = [p[0] for p in predictions]

            if not predicted_pois:
                continue

            valid_predictions += 1

            # 计算各项指标
            for k in top_k_list:
                metrics[f'Hit@{k}'].append(hit_at_k(predicted_pois, ground_truth, k))
                metrics[f'NDCG@{k}'].append(ndcg_at_k(predicted_pois, ground_truth, k))
            metrics['MRR'].append(mrr(predicted_pois, ground_truth))

    # 汇总结果
    results = {}
    for metric_name, values in metrics.items():
        results[metric_name] = sum(values) / len(values) if values else 0.0

    results['total_transitions'] = total_transitions
    results['valid_predictions'] = valid_predictions
    return results


def print_results(results: Dict[str, float], title: str = "评测结果"):
    """打印评测结果"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"总转移数: {results.get('total_transitions', 0)}")
    print(f"有效预测数: {results.get('valid_predictions', 0)}")
    print("-" * 60)
    for metric, value in results.items():
        if metric not in ['total_transitions', 'valid_predictions']:
            print(f"{metric}: {value:.4f}")


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='评测基于专家系统和Per-User权重的轨迹预测效果')
    parser.add_argument('--last_only', action='store_true',
                        help='只评测每条轨迹的最后一步预测（用于测试集）')
    parser.add_argument('--use_category_preference', action='store_true',
                        help='启用category偏好专家')
    parser.add_argument('--no_graph_weights', action='store_true',
                        help='不使用图节点中的权重，而使用默认均匀权重')
    args = parser.parse_args()

    base_dir = Path(__file__).parent.parent
    data_path = base_dir / "data" / "nyc_test_converted.jsonl"
    graph_path = base_dir / "database" / "trajectory_graph.gpickle"
    inc_graph_path = base_dir / "database" / "incremental_graphs.gpickle"

    # 选择目标用户（和run_llm.py保持一致）
    target_users = list(range(1000))  # 与run_llm.py的main函数保持一致

    print("="*60)
    print("专家系统评测 (Per-User权重)")
    print("="*60)

    print("\n加载轨迹数据...")
    trajectories = load_trajectories(str(data_path))

    # 过滤目标用户
    target_ids = set(target_users)
    trajectories = [t for t in trajectories if t['user_id'] in target_ids]
    print(f"评测用户: {target_users}")
    print(f"实际评测用户数: {len(trajectories)}")

    print("\n加载原始图...")
    with open(graph_path, 'rb') as f:
        original_graph = pickle.load(f)
    print(f"原始图: {original_graph.number_of_nodes()} 节点, {original_graph.number_of_edges()} 边")

    if args.last_only:
        print("\n评测模式: 只评测最后一步预测")
    else:
        print("\n评测模式: 评测所有转移")

    # 初始化专家系统
    print(f"\n初始化专家系统...")
    expert_system = ExpertSystem(use_category_preference=args.use_category_preference)
    print(f"专家列表: {expert_system.expert_names}")

    # 加载增量图
    if not inc_graph_path.exists():
        print(f"\n错误: 增量图文件不存在: {inc_graph_path}")
        print("请先运行 run_llm.py 生成增量图")
        exit(1)

    print(f"\n加载增量图...")
    with open(inc_graph_path, 'rb') as f:
        incremental_graphs = pickle.load(f)
    print(f"加载了 {len(incremental_graphs)} 个用户的增量图")

    # 评测1: 使用图节点中的per-user权重
    print("\n" + "=" * 60)
    print("评测1: 使用图节点中的Per-User权重")
    print("=" * 60)
    graph_weights_results = evaluate_on_trajectory(
        original_graph, trajectories, incremental_graphs,
        expert_system,
        use_graph_weights=True,
        last_only=args.last_only
    )
    print_results(graph_weights_results, "使用Per-User权重的结果")

    # 评测2: 使用默认均匀权重（作为对比）
    if not args.no_graph_weights:
        print("\n" + "=" * 60)
        print("评测2: 使用默认均匀权重（对比基线）")
        print("=" * 60)
        uniform_weights_results = evaluate_on_trajectory(
            original_graph, trajectories, incremental_graphs,
            expert_system,
            use_graph_weights=False,
            last_only=args.last_only
        )
        print_results(uniform_weights_results, "使用均匀权重的结果")

        # 性能对比
        print("\n" + "=" * 60)
        print("性能对比（Per-User权重 vs 均匀权重）")
        print("=" * 60)
        for metric in ['Hit@1', 'Hit@5', 'Hit@10', 'MRR', 'NDCG@5', 'NDCG@10']:
            per_user = graph_weights_results.get(metric, 0)
            uniform = uniform_weights_results.get(metric, 0)

            if uniform > 0:
                improvement = (per_user - uniform) / uniform * 100
                print(f"{metric}: {uniform:.4f} -> {per_user:.4f} ({improvement:+.2f}%)")
            else:
                print(f"{metric}: {uniform:.4f} -> {per_user:.4f}")

    print("\n" + "=" * 60)
    print("评测完成")
    print("=" * 60)