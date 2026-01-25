"""
POI预测模块
统一的预测逻辑，供run.py和evaluate.py使用
"""

from typing import List, Tuple, Optional, Dict
from collections import defaultdict
import networkx as nx


def build_transition_probs(graph: nx.MultiDiGraph, incremental_graph: Optional[nx.DiGraph] = None):
    """
    构建转移概率字典

    Args:
        graph: 原始图（包含TRANSITION边）
        incremental_graph: 增量图（可选）

    Returns:
        transition_counts: {poi_from: {poi_to: count}}
    """
    transition_counts = defaultdict(lambda: defaultdict(int))

    # 从原始图统计TRANSITION边
    for u, v, data in graph.edges(data=True):
        if data.get('edge_type') == 'TRANSITION':
            poi_from = int(u.replace('poi_', ''))
            poi_to = int(v.replace('poi_', ''))
            transition_counts[poi_from][poi_to] += data.get('transition_count', 1)

    # 合并增量图的POI转移
    if incremental_graph:
        for u, v, data in incremental_graph.edges(data=True):
            if u.startswith('poi_') and v.startswith('poi_'):
                poi_from = int(u.replace('poi_', ''))
                poi_to = int(v.replace('poi_', ''))
                transition_counts[poi_from][poi_to] += data.get('weight', 1)

    return transition_counts


def predict_next_poi_candidates(
    graph: nx.MultiDiGraph,
    user_id: int,
    current_poi: int,
    incremental_graph: Optional[nx.DiGraph] = None,
    use_category_preference: bool = False,
    top_k: int = 10
) -> List[Tuple[int, float]]:
    """
    预测用户下一个POI的top_k候选

    预测策略：
    1. One-hop直接转移 (权重0.6)
    2. 用户历史偏好 (权重0.2)
    3. 增量图新模式 (权重0.2)
    4. 用户category偏好调整（从user node读取，可选）

    Args:
        graph: 原始图（POI节点包含category属性）
        user_id: 用户ID
        current_poi: 当前POI
        incremental_graph: 用户的增量图（可选）
        use_category_preference: 是否使用category偏好调整（默认False）
        top_k: 返回前k个候选

    Returns:
        List[(poi_id, score)]: 按分数降序排列的候选POI列表
    """
    transition_counts = build_transition_probs(graph, incremental_graph)
    candidates = {}

    # 1. One-hop: 基于直接转移概率 (权重0.5)
    if current_poi in transition_counts:
        total = sum(transition_counts[current_poi].values())
        for next_poi, count in transition_counts[current_poi].items():
            candidates[next_poi] = count / total * 0.2

    # # 2. Two-hop: 基于两跳路径的转移概率 (权重0.2)
    # # current_poi -> intermediate_poi -> target_poi
    # if current_poi in transition_counts:
    #     total_first_hop = sum(transition_counts[current_poi].values())
    #     for intermediate_poi, count1 in transition_counts[current_poi].items():
    #         prob_first = count1 / total_first_hop
    #         # 从中间节点继续找下一跳
    #         if intermediate_poi in transition_counts:
    #             total_second_hop = sum(transition_counts[intermediate_poi].values())
    #             for target_poi, count2 in transition_counts[intermediate_poi].items():
    #                 if target_poi != current_poi:  # 避免返回原点
    #                     prob_second = count2 / total_second_hop
    #                     # 两跳联合概率
    #                     two_hop_prob = prob_first * prob_second * 0.2
    #                     candidates[target_poi] = candidates.get(target_poi, 0) + two_hop_prob

    # 3. 用户历史偏好 (权重0.2)
    user_node = f"user_{user_id}"
    if user_node in graph:
        user_pois = {}
        for _, poi_node, data in graph.out_edges(user_node, data=True):
            if data.get('edge_type') == 'VISITED':
                poi_id = int(poi_node.replace('poi_', ''))
                user_pois[poi_id] = data.get('visit_count', 1)

        if user_pois:
            total_visits = sum(user_pois.values())
            for poi_id, visits in user_pois.items():
                if poi_id != current_poi:
                    candidates[poi_id] = candidates.get(poi_id, 0) + visits / total_visits * 0.2

    # 4. 增量图中的新模式 (权重0.2)
    if incremental_graph:
        inc_node = f"poi_{current_poi}"
        if inc_node in incremental_graph:
            for _, next_node, data in incremental_graph.out_edges(inc_node, data=True):
                if next_node.startswith('poi_'):
                    next_poi = int(next_node.replace('poi_', ''))
                    weight = data.get('weight', 1)
                    candidates[next_poi] = candidates.get(next_poi, 0) + weight * 0.6

    # 5. 应用用户category偏好（从增量图user node读取）
    if use_category_preference and incremental_graph:
        user_node = f"user_{user_id}"
        if user_node in incremental_graph:
            user_data = incremental_graph.nodes[user_node]
            category_weights = user_data.get('category_weights', {})

            # 如果有偏好权重信息，应用调整
            if category_weights:
                adjusted_candidates = {}
                for poi_id, score in candidates.items():
                    # 从graph的POI节点读取category
                    poi_node = f"poi_{poi_id}"
                    if poi_node in graph:
                        category = graph.nodes[poi_node].get('category', 'unknown')

                        # 根据category的权重调整分数
                        # weight范围：[-1.0, 1.0]
                        # 正值：提升分数，负值：降低分数
                        weight = category_weights.get(category, 0.0)
                        adjusted_candidates[poi_id] = score * (1.0 + weight)
                    else:
                        adjusted_candidates[poi_id] = score

                candidates = adjusted_candidates

    # 按分数降序排序并返回top_k
    sorted_candidates = sorted(candidates.items(), key=lambda x: -x[1])
    return sorted_candidates[:top_k]


def predict_next_poi(
    graph: nx.MultiDiGraph,
    user_id: int,
    current_poi: int,
    incremental_graph: Optional[nx.DiGraph] = None,
    use_category_preference: bool = False
) -> Tuple[int, float]:
    """
    预测用户下一个POI（返回单个最佳POI）

    这是predict_next_poi_candidates(top_k=1)的便捷封装

    Args:
        graph: 原始图
        user_id: 用户ID
        current_poi: 当前POI
        incremental_graph: 用户的增量图（可选）
        use_category_preference: 是否使用category偏好调整（默认False）

    Returns:
        (predicted_poi, probability): 最佳POI及其概率，无候选时返回(-1, 0.0)
    """
    candidates = predict_next_poi_candidates(
        graph, user_id, current_poi, incremental_graph, use_category_preference, top_k=1
    )

    if candidates:
        return candidates[0]
    else:
        return -1, 0.0