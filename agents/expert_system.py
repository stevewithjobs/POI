"""
专家系统模块：将预测逻辑拆分为多个独立的专家

每个专家独立生成候选POI及其置信评分，
然后通过LLM驱动的元策略动态融合
"""

from typing import List, Tuple, Dict, Optional
from collections import defaultdict
import networkx as nx


class PredictionExpert:
    """预测专家基类"""

    def __init__(self, name: str):
        self.name = name

    def predict(self, graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                incremental_graph: Optional[nx.DiGraph] = None) -> Dict[int, float]:
        """
        预测下一个POI的候选及其置信评分

        Returns:
            Dict[poi_id, score]: POI ID到置信评分的映射
        """
        raise NotImplementedError


class OneHopTransitionExpert(PredictionExpert):
    """专家1: 基于One-hop直接转移概率"""

    def __init__(self):
        super().__init__("one_hop_transition")

    def predict(self, graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                incremental_graph: Optional[nx.DiGraph] = None) -> Dict[int, float]:
        candidates = {}
        transition_counts = defaultdict(int)

        # 从原始图统计TRANSITION边
        for u, v, data in graph.edges(data=True):
            if data.get('edge_type') == 'TRANSITION':
                poi_from = int(u.replace('poi_', ''))
                poi_to = int(v.replace('poi_', ''))
                if poi_from == current_poi:
                    transition_counts[poi_to] += data.get('transition_count', 1)

        # 归一化为概率
        total = sum(transition_counts.values())
        if total > 0:
            for poi, count in transition_counts.items():
                candidates[poi] = count / total

        return candidates


class UserHistoryExpert(PredictionExpert):
    """专家2: 基于用户历史偏好"""

    def __init__(self):
        super().__init__("user_history")

    def predict(self, graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                incremental_graph: Optional[nx.DiGraph] = None) -> Dict[int, float]:
        candidates = {}
        user_node = f"user_{user_id}"

        if user_node in graph:
            user_pois = {}
            for _, poi_node, data in graph.out_edges(user_node, data=True):
                if data.get('edge_type') == 'VISITED':
                    poi_id = int(poi_node.replace('poi_', ''))
                    if poi_id != current_poi:  # 避免推荐当前POI
                        user_pois[poi_id] = data.get('visit_count', 1)

            # 归一化
            total_visits = sum(user_pois.values())
            if total_visits > 0:
                for poi_id, visits in user_pois.items():
                    candidates[poi_id] = visits / total_visits

        return candidates


class IncrementalGraphExpert(PredictionExpert):
    """专家3: 基于增量图的新模式"""

    def __init__(self):
        super().__init__("incremental_graph")

    def predict(self, graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                incremental_graph: Optional[nx.DiGraph] = None) -> Dict[int, float]:
        candidates = {}

        if incremental_graph is None:
            return candidates

        inc_node = f"poi_{current_poi}"
        if inc_node in incremental_graph:
            weights = {}
            for _, next_node, data in incremental_graph.out_edges(inc_node, data=True):
                if next_node.startswith('poi_'):
                    next_poi = int(next_node.replace('poi_', ''))
                    weight = data.get('weight', 0)
                    if weight > 0:
                        weights[next_poi] = weight

            # 归一化
            total_weight = sum(weights.values())
            if total_weight > 0:
                for poi_id, weight in weights.items():
                    candidates[poi_id] = weight / total_weight

        return candidates


class CategoryPreferenceExpert(PredictionExpert):
    """专家4: 基于用户category偏好"""

    def __init__(self):
        super().__init__("category_preference")

    def predict(self, graph: nx.MultiDiGraph, user_id: int, current_poi: int,
                incremental_graph: Optional[nx.DiGraph] = None) -> Dict[int, float]:
        candidates = {}

        if incremental_graph is None:
            return candidates

        user_node = f"user_{user_id}"
        if user_node not in incremental_graph:
            return candidates

        # 获取用户category偏好权重
        user_data = incremental_graph.nodes[user_node]
        category_weights = user_data.get('category_weights', {})

        if not category_weights:
            return candidates

        # 从原始图的one-hop转移中获取候选，根据category调整
        transition_counts = defaultdict(int)
        for u, v, data in graph.edges(data=True):
            if data.get('edge_type') == 'TRANSITION':
                poi_from = int(u.replace('poi_', ''))
                poi_to = int(v.replace('poi_', ''))
                if poi_from == current_poi:
                    transition_counts[poi_to] += data.get('transition_count', 1)

        if not transition_counts:
            return candidates

        # 应用category偏好调整
        adjusted_scores = {}
        for poi_id, count in transition_counts.items():
            poi_node = f"poi_{poi_id}"
            if poi_node in graph:
                category = graph.nodes[poi_node].get('category', 'unknown')
                weight_adjustment = category_weights.get(category, 0.0)
                # weight范围：[-1.0, 1.0]，转换为乘数：[0, 2]
                adjusted_scores[poi_id] = count * (1.0 + weight_adjustment)

        # 归一化
        total = sum(adjusted_scores.values())
        if total > 0:
            for poi_id, score in adjusted_scores.items():
                candidates[poi_id] = score / total

        return candidates


class ExpertSystem:
    """专家系统：管理多个预测专家"""

    def __init__(self, use_category_preference: bool = False):
        """
        初始化专家系统

        Args:
            use_category_preference: 是否启用category偏好专家
        """
        self.experts = [
            OneHopTransitionExpert(),
            UserHistoryExpert(),
            IncrementalGraphExpert(),
        ]

        if use_category_preference:
            self.experts.append(CategoryPreferenceExpert())

        self.expert_names = [e.name for e in self.experts]

    def get_expert_predictions(self, graph: nx.MultiDiGraph, user_id: int,
                              current_poi: int,
                              incremental_graph: Optional[nx.DiGraph] = None) -> Dict[str, Dict[int, float]]:
        """
        获取所有专家的独立预测

        Returns:
            Dict[expert_name, Dict[poi_id, score]]: 每个专家的预测结果
        """
        predictions = {}
        for expert in self.experts:
            predictions[expert.name] = expert.predict(
                graph, user_id, current_poi, incremental_graph
            )
        return predictions

    def fuse_predictions(self, expert_predictions: Dict[str, Dict[int, float]],
                        expert_weights: Dict[str, float],
                        top_k: int = 10) -> List[Tuple[int, float]]:
        """
        根据专家权重融合预测结果

        Args:
            expert_predictions: 各专家的预测结果
            expert_weights: 各专家的融合权重
            top_k: 返回top-k候选

        Returns:
            List[(poi_id, fused_score)]: 融合后的候选列表
        """
        fused_scores = defaultdict(float)

        for expert_name, predictions in expert_predictions.items():
            weight = expert_weights.get(expert_name, 0.0)
            for poi_id, score in predictions.items():
                fused_scores[poi_id] += weight * score

        # 排序并返回top-k
        sorted_candidates = sorted(fused_scores.items(), key=lambda x: -x[1])
        return sorted_candidates[:top_k]