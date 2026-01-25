"""
评测脚本：直接在原始轨迹上验证预测效果

评测方法：
对于每个用户轨迹中的每个转移(poi_i -> poi_j)，
用poi_i预测下一个POI，检查poi_j是否在预测结果中

指标: Accuracy@K, MRR, NDCG@K
"""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import math

import networkx as nx

# 导入独立的预测模块
from predictor import predict_next_poi_candidates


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
# 预测函数（封装predictor模块）
# ============================================================

def predict_top_k_pois(graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                       incremental_graph: nx.DiGraph = None,
                       use_category_preference: bool = False,
                       top_k: int = 10) -> List[Tuple[int, float]]:
    """
    预测用户下一个POI的top_k候选
    直接使用predictor模块的预测逻辑

    Args:
        graph: 原始图
        user_id: 用户ID
        current_poi: 当前POI
        incremental_graph: 增量图（可选）
        use_category_preference: 是否使用category偏好调整（默认False）
        top_k: 返回前k个候选
    """
    return predict_next_poi_candidates(graph, user_id, current_poi, incremental_graph,
                                      use_category_preference, top_k)


# ============================================================
# 评测指标
# ============================================================

def hit_at_k(predicted: List[int], ground_truth: int, k: int) -> int:
    """Hit@K"""
    return 1 if ground_truth in predicted[:k] else 0


def mrr(predicted: List[int], ground_truth: int) -> float:
    """MRR"""
    try:
        rank = predicted.index(ground_truth) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0


def ndcg_at_k(predicted: List[int], ground_truth: int, k: int) -> float:
    """NDCG@K"""
    for i, poi in enumerate(predicted[:k]):
        if poi == ground_truth:
            return 1.0 / math.log2(i + 2)
    return 0.0


# ============================================================
# 评测函数
# ============================================================

def evaluate_on_trajectory(graph: nx.MultiDiGraph, trajectories: List[dict],
                           incremental_graphs: Dict[int, nx.DiGraph] = None,
                           use_category_preference: bool = False,
                           top_k_list: List[int] = [1, 5, 10],
                           last_only: bool = False) -> Dict[str, float]:
    """
    直接在原始轨迹上评测

    Args:
        graph: 原始图
        trajectories: 用户轨迹列表
        incremental_graphs: 用户增量图字典（可选）
        use_category_preference: 是否使用category偏好调整（默认False）
        top_k_list: 评测的K值列表
        last_only: 如果为True，只评测每条轨迹的最后一步预测
    """
    metrics = {f'Hit@{k}': [] for k in top_k_list}
    metrics['MRR'] = []
    metrics.update({f'NDCG@{k}': [] for k in top_k_list})

    total_transitions = 0
    valid_predictions = 0

    for traj in trajectories:
        user_id = traj['user_id']
        visits = traj['visits']

        if len(visits) < 2:
            continue

        user_inc_graph = incremental_graphs.get(user_id) if incremental_graphs else None

        # 如果只评测最后一步，则只取最后一个转移
        if last_only:
            indices = [len(visits) - 2]  # 倒数第二个位置 -> 最后一个位置
        else:
            indices = range(len(visits) - 1)

        for i in indices:
            current_poi = visits[i]['poi_id']
            ground_truth = visits[i + 1]['poi_id']
            total_transitions += 1

            predictions = predict_top_k_pois(
                graph, user_id, current_poi,
                incremental_graph=user_inc_graph,
                use_category_preference=use_category_preference,
                top_k=max(top_k_list)
            )
            predicted_pois = [p[0] for p in predictions]

            if not predicted_pois:
                continue

            valid_predictions += 1

            for k in top_k_list:
                metrics[f'Hit@{k}'].append(hit_at_k(predicted_pois, ground_truth, k))
                metrics[f'NDCG@{k}'].append(ndcg_at_k(predicted_pois, ground_truth, k))
            metrics['MRR'].append(mrr(predicted_pois, ground_truth))

    results = {}
    for metric_name, values in metrics.items():
        results[metric_name] = sum(values) / len(values) if values else 0.0

    results['total_transitions'] = total_transitions
    results['valid_predictions'] = valid_predictions
    return results


def print_results(results: Dict[str, float], title: str = "评测结果"):
    """打印评测结果"""
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    print(f"总转移数: {results.get('total_transitions', 0)}")
    print(f"有效预测数: {results.get('valid_predictions', 0)}")
    print("-" * 50)
    for metric, value in results.items():
        if metric not in ['total_transitions', 'valid_predictions']:
            print(f"{metric}: {value:.4f}")


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='评测轨迹预测效果')
    parser.add_argument('--num_users', type=int, default=998,
                        help='限制评测的用户数量，默认全部')
    parser.add_argument('--user_ids', type=str, default=None,
                        help='指定评测的用户ID，逗号分隔，如: 0,1,2,3')
    parser.add_argument('--last_only', action='store_true',
                        help='只评测每条轨迹的最后一步预测（用于测试集）')
    parser.add_argument('--use_category_preference', action='store_true',
                        help='启用category偏好调整（需要增量图中包含用户偏好信息）')
    args = parser.parse_args()

    base_dir = Path(__file__).parent.parent
    data_path = base_dir / "data" / "nyc_test_converted.jsonl"
    graph_path = base_dir / "database" / "trajectory_graph.gpickle"
    inc_graph_path = base_dir / "database" / "incremental_graphs.gpickle"

    print("加载轨迹数据...")
    trajectories = load_trajectories(str(data_path))
    print(f"共 {len(trajectories)} 个用户")

    # 限制评测用户数量
    if args.user_ids:
        target_ids = set(int(x) for x in args.user_ids.split(','))
        trajectories = [t for t in trajectories if t['user_id'] in target_ids]
        print(f"指定评测用户: {sorted(target_ids)}")
    elif args.num_users:
        trajectories = trajectories[:args.num_users]
        print(f"限制评测前 {args.num_users} 个用户")

    print(f"实际评测用户数: {len(trajectories)}")

    print("\n加载原始图...")
    with open(graph_path, 'rb') as f:
        original_graph = pickle.load(f)
    print(f"原始图: {original_graph.number_of_nodes()} 节点, {original_graph.number_of_edges()} 边")

    if args.last_only:
        print("评测模式: 只评测最后一步预测")

    # 评测1: 基线
    print("\n" + "=" * 60)
    print("评测1: 基线模型（仅使用原始转移概率）")
    print("=" * 60)
    baseline_results = evaluate_on_trajectory(original_graph, trajectories, last_only=args.last_only)
    print_results(baseline_results, "基线模型结果")

    # 评测2: 使用增量图
    if inc_graph_path.exists():
        print("\n" + "=" * 60)
        print("评测2: 使用增量图")
        print("=" * 60)
        with open(inc_graph_path, 'rb') as f:
            incremental_graphs = pickle.load(f)
        print(f"加载了 {len(incremental_graphs)} 个用户的增量图")

        inc_results = evaluate_on_trajectory(
            original_graph, trajectories, incremental_graphs,
            use_category_preference=False,
            last_only=args.last_only
        )
        print_results(inc_results, "增量图模型结果（不使用category偏好）")

        # 评测3: 使用增量图 + category偏好（如果启用）
        if args.use_category_preference:
            print("\n" + "=" * 60)
            print("评测3: 使用增量图 + Category偏好调整")
            print("=" * 60)
            inc_pref_results = evaluate_on_trajectory(
                original_graph, trajectories, incremental_graphs,
                use_category_preference=True,
                last_only=args.last_only
            )
            print_results(inc_pref_results, "增量图+Category偏好结果")

            # 对比（三种模型）
            print("\n" + "=" * 50)
            print("性能对比（基线 vs 增量图 vs 增量图+偏好）")
            print("=" * 50)
            for metric in ['Hit@1', 'Hit@5', 'Hit@10', 'MRR', 'NDCG@5', 'NDCG@10']:
                baseline = baseline_results.get(metric, 0)
                inc = inc_results.get(metric, 0)
                inc_pref = inc_pref_results.get(metric, 0)

                print(f"\n{metric}:")
                print(f"  基线:           {baseline:.4f}")
                print(f"  增量图:         {inc:.4f}", end="")
                if baseline > 0:
                    improvement = (inc - baseline) / baseline * 100
                    print(f"  ({improvement:+.2f}%)")
                else:
                    print()
                print(f"  增量图+偏好:    {inc_pref:.4f}", end="")
                if inc > 0:
                    improvement = (inc_pref - inc) / inc * 100
                    print(f"  ({improvement:+.2f}% vs 增量图)")
                else:
                    print()
        else:
            # 对比（只有两种模型）
            print("\n" + "=" * 50)
            print("性能提升对比（基线 vs 增量图）")
            print("=" * 50)
            for metric in ['Hit@1', 'Hit@5', 'Hit@10', 'MRR', 'NDCG@5', 'NDCG@10']:
                baseline = baseline_results.get(metric, 0)
                inc = inc_results.get(metric, 0)
                if baseline > 0:
                    improvement = (inc - baseline) / baseline * 100
                    print(f"{metric}: {baseline:.4f} -> {inc:.4f} ({improvement:+.2f}%)")
                else:
                    print(f"{metric}: {baseline:.4f} -> {inc:.4f}")
    else:
        print(f"\n增量图文件不存在: {inc_graph_path}")
        print("请先运行 run.py 生成增量图")