"""
基于LangGraph的双Agent轨迹预测框架

Agent1 (PredictionAgent): 基于图结构预测用户下一个POI
Agent2 (IncrementalGraphAgent): 根据预测结果生成用户增量图

对每个用户轨迹中的每个POI进行预测，构建完整的增量图
"""

import json
import pickle
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Literal, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import networkx as nx
from langgraph.graph import StateGraph, START, END
from tqdm import tqdm

# 导入独立的预测模块
from predictor import predict_next_poi, predict_next_poi_candidates
# 导入用户偏好分析模块
from user_preference_analyzer import analyze_user_preference, update_user_preference_in_graph
# 导入专家系统和LLM元策略
from expert_system import ExpertSystem
from llm_meta_policy import LLMMetaPolicy, EvaluationFeedback, UserSummary, create_meta_policy


# ============================================================
# 数据加载
# ============================================================

def load_trajectories(filepath: str) -> Dict[int, List[int]]:
    """加载轨迹数据，返回 {user_id: [poi_id列表]}"""
    user_trajectories = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            traj = json.loads(line.strip())
            user_id = traj['user_id']
            poi_ids = [visit['poi_id'] for visit in traj['visits']]
            user_trajectories[user_id] = poi_ids
    return user_trajectories


# ============================================================
# 状态定义
# ============================================================

class PredictionResult(TypedDict):
    """预测结果（包含真值用于反馈学习）"""
    user_id: int
    current_poi: int
    predicted_candidates: List[tuple]  # topk候选：[(poi_id, score), ...]
    ground_truth: int  # 真实的下一个POI
    is_correct: bool   # ground_truth是否在topk中（命中）
    hit_rank: int      # ground_truth在topk中的排名（1-based），未命中为-1


class State(TypedDict):
    """工作流状态（LLM元策略版本）"""
    # 原始图
    original_graph: nx.MultiDiGraph
    # 用户轨迹: user_id -> [poi_id列表]
    user_trajectories: Dict[int, List[int]]
    # 每个用户独立的增量图: user_id -> 该用户的增量图
    incremental_graphs: Dict[int, nx.DiGraph]
    # 当前轮次
    current_round: int
    max_rounds: int
    # 目标用户
    target_users: List[int]
    # 当前轮预测结果
    predictions: List[PredictionResult]
    # 是否完成
    is_complete: bool
    # 日志
    messages: List[str]
    # 早停相关
    current_accuracy: float  # 当前轮准确率（Recall@K）
    best_accuracy: float     # 历史最佳准确率
    no_improve_count: int    # 连续未提升轮数
    # 用户偏好分析配置
    use_category_preference: bool  # 是否启用category偏好分析
    preference_update_interval: int  # 多少轮更新一次用户偏好（默认5）
    # Top-K预测配置
    top_k: int  # 预测top-k个候选POI
    # LLM元策略相关
    use_llm_meta_policy: bool  # 是否启用LLM元策略
    expert_weights: Dict[int, Dict[str, float]]  # Per-user专家权重: user_id -> {expert_name: weight}
    evaluation_feedback: Optional[Dict[str, Any]]  # 上一轮评估反馈（序列化）


# ============================================================
# Agent1: 预测Agent (Class版本)
# ============================================================

class PredictionAgent:
    """预测Agent类：使用专家系统 + LLM元策略"""

    def __init__(self, use_category_preference: bool = True, use_llm_meta_policy: bool = False,
                 num_workers: int = 1):
        """
        初始化预测Agent

        Args:
            use_category_preference: 是否启用category偏好
            use_llm_meta_policy: 是否启用LLM元策略
            num_workers: 并行worker数量（1表示串行，>1表示并行）
        """
        self.use_category_preference = use_category_preference
        self.use_llm_meta_policy = use_llm_meta_policy
        self.num_workers = num_workers

        # 初始化专家系统（只初始化一次）
        self.expert_system = ExpertSystem(use_category_preference=use_category_preference)

        # 初始化元策略模块（只初始化一次）
        self.meta_policy = create_meta_policy(self.expert_system.expert_names, use_llm=use_llm_meta_policy)

        print(f"[PredictionAgent] 初始化完成")
        print(f"  专家系统: {', '.join(self.expert_system.expert_names)}")
        print(f"  LLM元策略: {'启用' if use_llm_meta_policy else '禁用'}")
        print(f"  并行worker数: {num_workers}{'（串行模式）' if num_workers == 1 else '（并行模式）'}")

    def get_user_weights_from_graph(self, user_id: int, user_graph: nx.DiGraph,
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
            return user_graph.nodes[user_node_id]['expert_weights'].copy()

        # 否则返回默认权重
        return default_weights.copy()

    def adjust_expert_weights(self, state: State) -> Dict[int, Dict[str, float]]:
        """
        根据反馈为每个用户单独调整专家权重

        Args:
            state: 当前状态

        Returns:
            Per-user调整后的专家权重: {user_id: {expert_name: weight}}
        """
        round_num = state['current_round']
        expert_weights_per_user = {}
        default_weights = {name: 1.0 / len(self.expert_system.expert_names) for name in self.expert_system.expert_names}

        print(f"\n[权重调整] Round {round_num} - 开始为 {len(state['target_users'])} 个用户调整权重")

        # LLM元策略：在预测前动态调整专家权重
        if self.use_llm_meta_policy and state['evaluation_feedback'] is not None and round_num > 1:
            print(f"  [模式] 使用LLM元策略进行权重调整")
            # 反序列化评估反馈
            feedback_data = state['evaluation_feedback']
            eval_feedback = EvaluationFeedback(
                round_num=feedback_data['round_num'],
                recall_at_k=feedback_data['recall_at_k'],
                hit_rate=feedback_data['hit_rate'],
                rank_distribution=feedback_data['rank_distribution'],
                error_patterns=feedback_data['error_patterns']
            )

            # 为每个用户单独调整权重
            for user_id in state['target_users']:
                traj = state['user_trajectories'].get(user_id, [])
                user_inc_graph = state['incremental_graphs'].get(user_id, nx.DiGraph())

                if len(traj) == 0:
                    # 如果轨迹为空，尝试从图中读取权重，否则使用state中的权重或默认权重
                    previous_weights_from_state = state['expert_weights'].get(user_id, default_weights)
                    expert_weights_per_user[user_id] = self.get_user_weights_from_graph(
                        user_id, user_inc_graph, previous_weights_from_state
                    )
                    continue

                # 生成该用户的摘要
                unique_pois = len(set(traj))
                diversity = unique_pois / len(traj)
                user_summary = UserSummary(
                    user_id=user_id,
                    trajectory_length=len(traj),
                    poi_diversity=diversity,
                    category_distribution={},
                    temporal_pattern='mixed'
                )

                # 获取该用户之前的权重（优先从图中读取）
                previous_weights_from_state = state['expert_weights'].get(user_id, default_weights)
                previous_weights = self.get_user_weights_from_graph(
                    user_id, user_inc_graph, previous_weights_from_state
                )

                # 调整该用户的权重
                new_weights = self.meta_policy.adjust_weights(
                    previous_weights=previous_weights,
                    user_summaries=[user_summary],  # 只传入该用户的摘要
                    evaluation_feedback=eval_feedback
                )
                expert_weights_per_user[user_id] = new_weights

                # 记录权重变化
                weight_changes = {name: new_weights[name] - previous_weights[name]
                                for name in self.expert_system.expert_names}
                print(f"  User {user_id}: 权重调整")
                for name in self.expert_system.expert_names:
                    change = weight_changes[name]
                    symbol = "↑" if change > 0 else "↓" if change < 0 else "="
                    print(f"    {name}: {previous_weights[name]:.3f} -> {new_weights[name]:.3f} {symbol} ({change:+.3f})")
        else:
            # 不使用LLM元策略，从图中读取权重或使用原有权重
            print(f"  [模式] 不使用LLM元策略，从图节点或state读取权重")
            for user_id in state['target_users']:
                user_inc_graph = state['incremental_graphs'].get(user_id, nx.DiGraph())
                previous_weights_from_state = state['expert_weights'].get(user_id, default_weights)
                weights = self.get_user_weights_from_graph(
                    user_id, user_inc_graph, previous_weights_from_state
                )
                expert_weights_per_user[user_id] = weights

                # 检查权重来源
                user_node_id = f"user_{user_id}"
                if user_node_id in user_inc_graph and 'expert_weights' in user_inc_graph.nodes[user_node_id]:
                    source = "图节点"
                elif user_id in state['expert_weights']:
                    source = "State"
                else:
                    source = "默认权重"
                print(f"  User {user_id}: 从{source}读取权重 -> {', '.join([f'{k}={v:.3f}' for k, v in weights.items()])}")

        print(f"[权重调整] 完成 - 共处理 {len(expert_weights_per_user)} 个用户\n")
        return expert_weights_per_user

    def _predict_single_user(self, user_id: int, trajectory: List[int],
                            user_inc_graph: nx.DiGraph, user_weights: Dict[str, float],
                            original_graph: nx.MultiDiGraph, top_k: int) -> Tuple[List[PredictionResult], int, int, str]:
        """
        预测单个用户的轨迹

        Args:
            user_id: 用户ID
            trajectory: 用户轨迹
            user_inc_graph: 用户增量图
            user_weights: 用户权重
            original_graph: 原始图
            top_k: Top-K

        Returns:
            (predictions, user_hits, user_total, message)
        """
        if len(trajectory) < 2:
            return [], 0, 0, f"  User {user_id}: 轨迹太短，跳过"

        predictions: List[PredictionResult] = []
        user_hits = 0
        user_total = len(trajectory) - 1

        for i in range(len(trajectory) - 1):
            current_poi = trajectory[i]
            ground_truth = trajectory[i + 1]

            # 获取所有专家的独立预测
            expert_predictions = self.expert_system.get_expert_predictions(
                original_graph,
                user_id,
                current_poi,
                user_inc_graph
            )

            # 使用该用户的专家权重融合预测
            candidates = self.expert_system.fuse_predictions(
                expert_predictions,
                user_weights,
                top_k=top_k
            )

            if len(candidates) > 0:
                predicted_pois = [poi for poi, _ in candidates]
                is_hit = ground_truth in predicted_pois
                hit_rank = predicted_pois.index(ground_truth) + 1 if is_hit else -1

                predictions.append(PredictionResult(
                    user_id=user_id,
                    current_poi=current_poi,
                    predicted_candidates=candidates,
                    ground_truth=ground_truth,
                    is_correct=is_hit,
                    hit_rank=hit_rank
                ))

                if is_hit:
                    user_hits += 1

        recall = user_hits / user_total * 100 if user_total > 0 else 0
        message = f"  User {user_id}: {user_total} 转移, Recall@{top_k} {recall:.1f}%"

        return predictions, user_hits, user_total, message

    def predict(self, state: State) -> State:
        """
        执行预测

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        round_num = state['current_round']
        messages = state['messages'].copy()
        messages.append(f"\n[Round {round_num}] === Agent1 (Expert System + Meta-Policy) ===")
        messages.append(f"  专家系统: {', '.join(self.expert_system.expert_names)}")

        # 为每个用户调整专家权重
        expert_weights_per_user = self.adjust_expert_weights(state)

        if self.use_llm_meta_policy and state['evaluation_feedback'] is not None and round_num > 1:
            # 显示第一个用户的权重作为示例
            first_user = state['target_users'][0] if state['target_users'] else None
            if first_user is not None and first_user in expert_weights_per_user:
                messages.append(f"  [LLM元策略] User {first_user} 权重示例: " +
                              ", ".join([f"{k}={v:.3f}" for k, v in expert_weights_per_user[first_user].items()]))
        else:
            # 显示第一个用户的权重作为示例
            first_user = state['target_users'][0] if state['target_users'] else None
            if first_user is not None and first_user in expert_weights_per_user:
                messages.append(f"  User {first_user} 权重示例: " +
                              ", ".join([f"{k}={v:.3f}" for k, v in expert_weights_per_user[first_user].items()]))

        # 执行预测
        predictions: List[PredictionResult] = []
        incremental_graphs = state['incremental_graphs']
        user_trajectories = state['user_trajectories']
        top_k = state['top_k']

        total_hits = 0
        total_predictions = 0

        # 并行或串行处理
        if self.num_workers > 1:
            # 并行模式
            print(f"  使用 {self.num_workers} 个worker并行处理...")
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                # 提交所有任务
                future_to_user = {}
                for user_id in state['target_users']:
                    trajectory = user_trajectories.get(user_id, [])
                    user_inc_graph = incremental_graphs.get(user_id, nx.DiGraph())
                    user_weights = expert_weights_per_user.get(
                        user_id,
                        {name: 1.0 / len(self.expert_system.expert_names) for name in self.expert_system.expert_names}
                    )

                    future = executor.submit(
                        self._predict_single_user,
                        user_id, trajectory, user_inc_graph, user_weights,
                        state['original_graph'], top_k
                    )
                    future_to_user[future] = user_id

                # 收集结果（使用进度条）
                for future in tqdm(as_completed(future_to_user), total=len(future_to_user),
                                  desc=f"Round {round_num} 预测", leave=False):
                    user_preds, user_hits, user_total, message = future.result()
                    predictions.extend(user_preds)
                    total_hits += user_hits
                    total_predictions += len(user_preds)
                    messages.append(message)
        else:
            # 串行模式（原有逻辑）
            for user_id in tqdm(state['target_users'], desc=f"Round {round_num} 预测", leave=False):
                trajectory = user_trajectories.get(user_id, [])
                user_inc_graph = incremental_graphs.get(user_id, nx.DiGraph())
                user_weights = expert_weights_per_user.get(
                    user_id,
                    {name: 1.0 / len(self.expert_system.expert_names) for name in self.expert_system.expert_names}
                )

                user_preds, user_hits, user_total, message = self._predict_single_user(
                    user_id, trajectory, user_inc_graph, user_weights,
                    state['original_graph'], top_k
                )
                predictions.extend(user_preds)
                total_hits += user_hits
                total_predictions += len(user_preds)
                messages.append(message)

        current_accuracy = total_hits / total_predictions if total_predictions > 0 else 0
        messages.append(f"  共 {total_predictions} 个预测, 命中 {total_hits}, Recall@{top_k} {current_accuracy*100:.2f}%")

        return {
            **state,
            'predictions': predictions,
            'current_accuracy': current_accuracy,
            'expert_weights': expert_weights_per_user,  # 更新per-user权重
            'messages': messages
        }


# ============================================================
# Agent2: Evaluate Agent
# ============================================================

class EvaluateAgent:
    """评估Agent类：增量图构建 + 反馈生成"""

    def __init__(self, hit_base_reward: float = 2.0, rank_decay: float = 0.8,
                 other_candidate_reward: float = 0.3, miss_penalty: float = 0.3,
                 ground_truth_bonus: float = 1.5):
        """
        初始化评估Agent

        Args:
            hit_base_reward: 命中时ground_truth的基础奖励
            rank_decay: rank衰减因子（rank越大，奖励越小）
            other_candidate_reward: topk中其他候选的奖励
            miss_penalty: 未命中时topk候选的惩罚
            ground_truth_bonus: 未命中时ground_truth的强化权重
        """
        self.HIT_BASE_REWARD = hit_base_reward
        self.RANK_DECAY = rank_decay
        self.OTHER_CANDIDATE_REWARD = other_candidate_reward
        self.MISS_PENALTY = miss_penalty
        self.GROUND_TRUTH_BONUS = ground_truth_bonus
        print(f"[EvaluateAgent] 初始化完成")

    def _ensure_node_exists(self, graph: nx.DiGraph, node_id: str, poi_id: int):
        """确保节点存在于图中"""
        if node_id not in graph:
            graph.add_node(node_id, node_type='poi', poi_id=poi_id)

    def _update_or_add_edge(self, graph: nx.DiGraph, from_node: str, to_node: str,
                           reward: float, round_num: int, is_hit: bool, is_ground_truth: bool = False) -> bool:
        """
        更新或添加边

        Returns:
            True if edge was updated, False if edge was created
        """
        edge_type = 'GROUND_TRUTH_TRANSITION' if is_ground_truth else 'PREDICTED_TRANSITION'

        if graph.has_edge(from_node, to_node):
            # 更新已存在的边
            graph[from_node][to_node]['weight'] += reward
            graph[from_node][to_node]['count'] += 1
            if is_hit:
                graph[from_node][to_node]['hit_count'] = \
                    graph[from_node][to_node].get('hit_count', 0) + 1
            else:
                graph[from_node][to_node]['miss_count'] = \
                    graph[from_node][to_node].get('miss_count', 0) + 1
            return True
        else:
            # 添加新边
            graph.add_edge(
                from_node, to_node,
                edge_type=edge_type,
                weight=max(0, reward),
                count=1,
                hit_count=1 if is_hit else 0,
                miss_count=0 if is_hit else 1,
                created_round=round_num
            )
            return False

    def _process_hit_candidates(self, user_graph: nx.DiGraph, current_node: str,
                                candidates: List[tuple], ground_truth: int, round_num: int) -> tuple:
        """
        处理命中情况下的候选

        Returns:
            (new_edges, updated_edges)
        """
        new_edges = 0
        updated_edges = 0

        for rank, (cand_poi, cand_score) in enumerate(candidates, start=1):
            cand_node = f"poi_{cand_poi}"
            self._ensure_node_exists(user_graph, cand_node, cand_poi)

            if cand_poi == ground_truth:
                # Ground truth: 基于rank的奖励
                reward = self.HIT_BASE_REWARD * cand_score * (self.RANK_DECAY ** (rank - 1))
            else:
                # 其他候选: 较小的奖励
                reward = self.OTHER_CANDIDATE_REWARD * cand_score

            is_updated = self._update_or_add_edge(
                user_graph, current_node, cand_node, reward, round_num, is_hit=True
            )
            if is_updated:
                updated_edges += 1
            else:
                new_edges += 1

        return new_edges, updated_edges

    def _process_miss_candidates(self, user_graph: nx.DiGraph, current_node: str,
                                 ground_truth_node: str, candidates: List[tuple], round_num: int) -> tuple:
        """
        处理未命中情况下的候选

        Returns:
            (new_edges, updated_edges)
        """
        new_edges = 0
        updated_edges = 0

        # 1. 惩罚所有topk候选
        for cand_poi, cand_score in candidates:
            cand_node = f"poi_{cand_poi}"
            self._ensure_node_exists(user_graph, cand_node, cand_poi)

            penalty = -self.MISS_PENALTY * cand_score

            is_updated = self._update_or_add_edge(
                user_graph, current_node, cand_node, penalty, round_num, is_hit=False
            )
            if is_updated:
                updated_edges += 1
            else:
                new_edges += 1

        # 2. 强化ground_truth边
        reward = self.GROUND_TRUTH_BONUS
        is_updated = self._update_or_add_edge(
            user_graph, current_node, ground_truth_node, reward, round_num,
            is_hit=True, is_ground_truth=True
        )
        if is_updated:
            updated_edges += 1
        else:
            new_edges += 1

        return new_edges, updated_edges

    def _process_single_prediction(self, pred: PredictionResult, incremental_graphs: Dict[int, nx.DiGraph],
                                   round_num: int) -> tuple:
        """
        处理单个预测结果

        Returns:
            (new_edges, updated_edges, is_hit)
        """
        user_id = pred['user_id']
        current_poi = pred['current_poi']
        candidates = pred['predicted_candidates']
        ground_truth = pred['ground_truth']
        is_hit = pred['is_correct']

        # 获取或创建用户增量图
        if user_id not in incremental_graphs:
            incremental_graphs[user_id] = nx.DiGraph()
        user_graph = incremental_graphs[user_id]

        # 确保节点存在
        current_node = f"poi_{current_poi}"
        ground_truth_node = f"poi_{ground_truth}"
        self._ensure_node_exists(user_graph, current_node, current_poi)
        self._ensure_node_exists(user_graph, ground_truth_node, ground_truth)

        # 根据命中/未命中处理候选
        if is_hit:
            new_edges, updated_edges = self._process_hit_candidates(
                user_graph, current_node, candidates, ground_truth, round_num
            )
        else:
            new_edges, updated_edges = self._process_miss_candidates(
                user_graph, current_node, ground_truth_node, candidates, round_num
            )

        return new_edges, updated_edges, is_hit

    def _save_user_weights_to_graph(self, incremental_graphs: Dict[int, nx.DiGraph],
                                     expert_weights: Dict[int, Dict[str, float]],
                                     round_num: int) -> List[str]:
        """
        将每个用户的权重保存到其增量图的用户节点中

        Args:
            incremental_graphs: 用户增量图字典
            expert_weights: Per-user专家权重
            round_num: 当前轮次

        Returns:
            messages: 更新消息列表
        """
        messages = []
        updated_count = 0
        created_count = 0

        print(f"\n[保存权重] Round {round_num} - 开始保存 {len(expert_weights)} 个用户的权重到图节点")

        for user_id, weights in expert_weights.items():
            if user_id not in incremental_graphs:
                # 如果用户没有增量图，创建一个
                incremental_graphs[user_id] = nx.DiGraph()

            user_graph = incremental_graphs[user_id]
            user_node_id = f"user_{user_id}"

            # 创建或更新用户节点
            if user_node_id not in user_graph:
                user_graph.add_node(
                    user_node_id,
                    node_type='user',
                    user_id=user_id,
                    expert_weights=weights.copy(),
                    weights_updated_round=round_num
                )
                created_count += 1
                print(f"  User {user_id}: 创建用户节点并保存权重 {', '.join([f'{k}={v:.3f}' for k, v in weights.items()])}")
            else:
                # 更新已存在的用户节点
                old_weights = user_graph.nodes[user_node_id].get('expert_weights', {})
                user_graph.nodes[user_node_id]['expert_weights'] = weights.copy()
                user_graph.nodes[user_node_id]['weights_updated_round'] = round_num
                updated_count += 1

                # 显示权重变化
                if old_weights:
                    changes = {name: weights.get(name, 0) - old_weights.get(name, 0) for name in weights.keys()}
                    has_change = any(abs(c) > 0.001 for c in changes.values())
                    if has_change:
                        print(f"  User {user_id}: 更新权重")
                        for name in weights.keys():
                            change = changes[name]
                            if abs(change) > 0.001:
                                symbol = "↑" if change > 0 else "↓"
                                print(f"    {name}: {old_weights.get(name, 0):.3f} -> {weights[name]:.3f} {symbol} ({change:+.3f})")

        print(f"[保存权重] 完成 - 创建 {created_count} 个，更新 {updated_count} 个用户节点\n")

        if created_count + updated_count > 0:
            messages.append(f"  已保存权重: 创建 {created_count} 个用户节点，更新 {updated_count} 个")

        return messages

    def _update_user_preferences(self, state: State, incremental_graphs: Dict[int, nx.DiGraph],
                                 predictions: List[PredictionResult], round_num: int) -> List[str]:
        """
        更新用户偏好

        Returns:
            messages: 更新消息列表
        """
        messages = []

        if not state['use_category_preference']:
            return messages

        preference_interval = state['preference_update_interval']
        if round_num % preference_interval != 0:
            return messages

        messages.append(f"\n[Round {round_num}] === 更新用户Category偏好 ===")
        updated_users = 0

        for user_id in state['target_users']:
            # 检查轨迹长度
            trajectory = state['user_trajectories'].get(user_id, [])
            if len(trajectory) < 5:
                continue

            # 收集用户预测记录
            user_predictions = [p for p in predictions if p['user_id'] == user_id]
            if len(user_predictions) < 3:
                continue

            # 提取POI ID列表
            predicted_pois = [
                p['predicted_candidates'][0][0] if len(p['predicted_candidates']) > 0 else -1
                for p in user_predictions
            ]
            ground_truth_pois = [p['ground_truth'] for p in user_predictions]

            try:
                # 分析用户偏好
                pref_result = analyze_user_preference(
                    graph=state['original_graph'],
                    user_id=user_id,
                    trajectory_pois=trajectory,
                    predicted_pois=predicted_pois,
                    ground_truth_pois=ground_truth_pois,
                    llm_client=None
                )

                # 更新到增量图
                if user_id not in incremental_graphs:
                    incremental_graphs[user_id] = nx.DiGraph()

                update_user_preference_in_graph(
                    incremental_graph=incremental_graphs[user_id],
                    user_id=user_id,
                    boost_categories=pref_result['boost_categories'],
                    suppress_categories=pref_result['suppress_categories'],
                    learning_rate=0.1
                )

                updated_users += 1
            except Exception as e:
                messages.append(f"  User {user_id}: 偏好分析失败 - {e}")

        messages.append(f"  已更新 {updated_users} 个用户的category偏好权重")
        return messages

    def _check_early_stopping(self, state: State, round_num: int) -> tuple:
        """
        检查早停条件

        Returns:
            (best_accuracy, no_improve_count, messages)
        """
        messages = []
        current_accuracy = state['current_accuracy']
        best_accuracy = state['best_accuracy']
        no_improve_count = state['no_improve_count']

        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            no_improve_count = 0
            messages.append(f"  准确率提升! 新最佳: {best_accuracy*100:.2f}%")
            print(f"  Round {round_num}: 准确率 {current_accuracy*100:.2f}% ↑")
        else:
            no_improve_count += 1
            messages.append(f"  准确率未提升 (当前: {current_accuracy*100:.2f}%, 最佳: {best_accuracy*100:.2f}%)")
            print(f"  Round {round_num}: 准确率 {current_accuracy*100:.2f}% (未提升, 最佳: {best_accuracy*100:.2f}%)")

        return best_accuracy, no_improve_count, messages

    def _generate_feedback(self, predictions: List[PredictionResult], hit_count: int,
                          miss_count: int, current_accuracy: float, round_num: int, top_k: int) -> tuple:
        """
        生成结构化反馈

        Returns:
            (evaluation_feedback, messages)
        """
        messages = []

        # Rank分布统计
        rank_distribution = {}
        for pred in predictions:
            if pred['is_correct']:
                rank = pred['hit_rank']
                rank_distribution[rank] = rank_distribution.get(rank, 0) + 1

        # 错误模式统计
        error_patterns = {
            'cold_start': miss_count if round_num == 1 else 0,
            'category_mismatch': 0,
            'popular_bias': 0
        }

        # 序列化评估反馈
        evaluation_feedback = {
            'round_num': round_num,
            'recall_at_k': current_accuracy,
            'hit_rate': hit_count / (hit_count + miss_count) if (hit_count + miss_count) > 0 else 0,
            'rank_distribution': rank_distribution,
            'error_patterns': error_patterns
        }

        messages.append(
            f"\n[反馈生成] Recall@{top_k}={current_accuracy:.4f}, "
            f"命中率={evaluation_feedback['hit_rate']:.4f}"
        )
        if rank_distribution:
            messages.append(f"  Rank分布: {rank_distribution}")

        return evaluation_feedback, messages

    def evaluate(self, state: State) -> State:
        """
        评估预测结果并更新增量图

        执行流程:
        1. 处理每个预测结果，更新增量图
        2. 收集统计信息
        3. 更新用户偏好（可选）
        4. 检查早停条件
        5. 生成结构化反馈
        6. 返回更新后的状态
        """
        round_num = state['current_round']
        incremental_graphs = {uid: g.copy() for uid, g in state['incremental_graphs'].items()}
        predictions = state['predictions']
        messages = [f"[Round {round_num}] === Agent2 (Incremental Graph) ==="]

        # 1. 处理所有预测，更新增量图
        total_new_edges = 0
        total_updated_edges = 0
        hit_count = 0
        miss_count = 0

        for pred in predictions:
            new_edges, updated_edges, is_hit = self._process_single_prediction(
                pred, incremental_graphs, round_num
            )
            total_new_edges += new_edges
            total_updated_edges += updated_edges
            if is_hit:
                hit_count += 1
            else:
                miss_count += 1

        # 2. 统计信息
        total_nodes = sum(g.number_of_nodes() for g in incremental_graphs.values())
        total_edges = sum(g.number_of_edges() for g in incremental_graphs.values())

        messages.append(f"  命中: {hit_count}, 未命中: {miss_count}")
        messages.append(f"  新增边: {total_new_edges}, 更新边: {total_updated_edges}")
        messages.append(f"  用户数: {len(incremental_graphs)}, 总节点: {total_nodes}, 总边: {total_edges}")

        # 3. 更新用户偏好（可选）
        pref_messages = self._update_user_preferences(state, incremental_graphs, predictions, round_num)
        messages.extend(pref_messages)

        # 3.5. 保存用户权重到图节点
        weight_messages = self._save_user_weights_to_graph(
            incremental_graphs,
            state['expert_weights'],
            round_num
        )
        messages.extend(weight_messages)

        # 4. 检查早停条件
        best_accuracy, no_improve_count, stop_messages = self._check_early_stopping(state, round_num)
        messages.extend(stop_messages)

        # 5. 生成结构化反馈
        evaluation_feedback, feedback_messages = self._generate_feedback(
            predictions, hit_count, miss_count, state['current_accuracy'], round_num, state['top_k']
        )
        messages.extend(feedback_messages)

        # 更新轮次
        next_round = round_num + 1

        # 判断是否完成：达到最大轮次 或 准确率不再提升
        is_complete = (next_round > state['max_rounds']) or (no_improve_count >= 3)

        if is_complete:
            if no_improve_count >= 1:
                messages.append(f"\n=== 早停: 准确率不再提升，在第 {round_num} 轮停止 ===")
            else:
                messages.append(f"\n=== 完成 {state['max_rounds']} 轮迭代 ===")
            for uid, g in incremental_graphs.items():
                messages.append(f"  User {uid}: {g.number_of_nodes()} 节点, {g.number_of_edges()} 边")

        return {
            **state,
            'incremental_graphs': incremental_graphs,
            'current_round': next_round,
            'is_complete': is_complete,
            'best_accuracy': best_accuracy,
            'no_improve_count': no_improve_count,
            'evaluation_feedback': evaluation_feedback,  # 传递反馈给下一轮
            'messages': messages
        }


# ============================================================
# 路由函数
# ============================================================

def should_continue(state: State) -> Literal["continue", "end"]:
    """判断是否继续迭代"""
    if state['is_complete']:
        return "end"
    return "continue"


# ============================================================
# 构建工作流
# ============================================================

def build_workflow(use_category_preference: bool = True, use_llm_meta_policy: bool = False,
                   num_workers: int = 1) -> StateGraph:
    """
    构建LangGraph工作流

    Args:
        use_category_preference: 是否启用category偏好
        use_llm_meta_policy: 是否启用LLM元策略
        num_workers: 并行worker数量（1=串行，>1=并行）

    Returns:
        编译后的工作流
    """
    # 创建Agent实例（只初始化一次）
    prediction_agent = PredictionAgent(
        use_category_preference=use_category_preference,
        use_llm_meta_policy=use_llm_meta_policy,
        num_workers=num_workers
    )
    evaluate_agent = EvaluateAgent()

    workflow = StateGraph(State)

    # 添加节点（使用Agent实例的方法）
    workflow.add_node("prediction_agent", prediction_agent.predict)
    workflow.add_node("evaluate_agent", evaluate_agent.evaluate)

    # 添加边
    workflow.add_edge(START, "prediction_agent")
    workflow.add_edge("prediction_agent", "evaluate_agent")

    # 条件边：决定是否继续循环
    workflow.add_conditional_edges(
        "evaluate_agent",
        should_continue,
        {
            "continue": "prediction_agent",  # 继续下一轮
            "end": END                        # 结束
        }
    )

    return workflow.compile()


# ============================================================
# 主函数
# ============================================================

def load_graph(graph_path: str) -> nx.MultiDiGraph:
    """加载图数据库"""
    with open(graph_path, 'rb') as f:
        return pickle.load(f)


def save_incremental_graphs(graphs: Dict[int, nx.DiGraph], output_path: str):
    """保存所有用户的增量图"""
    with open(output_path, 'wb') as f:
        pickle.dump(graphs, f, protocol=pickle.HIGHEST_PROTOCOL)


def run_workflow(graph_path: str, traj_path: str, target_users: List[int], max_rounds: int = 3,
                 top_k: int = 10, num_workers: int = 1):
    """
    运行工作流 (Top-K版本)

    Args:
        graph_path: 图文件路径
        traj_path: 轨迹文件路径
        target_users: 目标用户列表
        max_rounds: 最大轮数
        top_k: Top-K
        num_workers: 并行worker数量（1=串行，>1=并行）
    """
    print("加载原始图...")
    original_graph = load_graph(graph_path)
    print(f"原始图: {original_graph.number_of_nodes()} 节点, {original_graph.number_of_edges()} 边")

    print("加载轨迹数据...")
    user_trajectories = load_trajectories(traj_path)
    print(f"共 {len(user_trajectories)} 个用户的轨迹")

    # 过滤目标用户的轨迹
    target_trajectories = {uid: traj for uid, traj in user_trajectories.items() if uid in target_users}
    total_pois = sum(len(traj) for traj in target_trajectories.values())
    print(f"目标用户: {len(target_users)} 个, 共 {total_pois} 个POI点")

    # 初始化专家系统（获取专家列表）
    use_category_pref = False
    use_llm_meta_policy = True
    expert_system_init = ExpertSystem(use_category_preference=use_category_pref)
    expert_names = expert_system_init.expert_names

    # 初始化per-user专家权重（均匀分配）
    initial_weights_template = {name: 1.0 / len(expert_names) for name in expert_names}
    initial_expert_weights = {uid: initial_weights_template.copy() for uid in target_users}

    print(f"专家系统初始化: {expert_names}")
    print(f"初始专家权重模板: {initial_weights_template}")

    # 初始化状态
    initial_state = State(
        original_graph=original_graph,
        user_trajectories=target_trajectories,
        incremental_graphs={},  # user_id -> nx.DiGraph
        current_round=1,
        max_rounds=max_rounds,
        target_users=target_users,
        predictions=[],
        is_complete=False,
        messages=[f"=== 开始双Agent轨迹预测 (专家系统 + LLM元策略) ==="],
        # 早停相关
        current_accuracy=0.0,
        best_accuracy=0.0,
        no_improve_count=0,
        # 用户偏好分析
        use_category_preference=use_category_pref,
        preference_update_interval=1,
        # Top-K配置
        top_k=top_k,
        # LLM元策略配置
        use_llm_meta_policy=use_llm_meta_policy,  # 暂时使用规则策略
        expert_weights=initial_expert_weights,
        evaluation_feedback=None
    )

    # 构建并运行工作流
    print("构建工作流...")
    workflow = build_workflow(
        use_category_preference=use_category_pref,
        use_llm_meta_policy=use_llm_meta_policy,  # 暂时使用规则策略
        num_workers=num_workers
    )

    print(f"运行 {max_rounds} 轮迭代...")
    final_state = workflow.invoke(initial_state)

    # 打印日志
    print("\n" + "=" * 50)
    print("执行日志:")
    print("=" * 50)
    for msg in final_state['messages']:
        print(msg)

    # 返回所有用户的增量图
    return final_state['incremental_graphs']


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    # 路径配置
    base_dir = Path(__file__).parent.parent
    graph_path = base_dir / "database" / "trajectory_graph.gpickle"
    traj_path = base_dir / "data" / "nyc_user_trajectories.jsonl"
    output_path = base_dir / "database" / "incremental_graphs.gpickle"

    # 选择目标用户（示例：前10个用户）
    target_users = list(range(1))
    # target_users = list(range(10, 20))

    # 配置并行度（建议：CPU核心数的一半到全部）
    import os
    # num_workers = max(1, os.cpu_count() // 4)  # 使用CPU核心数的一半
    num_workers = 1
    print(f"检测到 {os.cpu_count()} 个CPU核心，将使用 {num_workers} 个worker")

    # 运行工作流（Top-K预测）
    incremental_graphs = run_workflow(
        graph_path=str(graph_path),
        traj_path=str(traj_path),
        target_users=target_users,
        max_rounds=20,
        top_k=5,  # Top-5预测
        num_workers=num_workers  # 并行处理
    )

    # 保存所有用户的增量图
    save_incremental_graphs(incremental_graphs, str(output_path))
    print(f"\n增量图已保存至: {output_path}")
    print(f"共 {len(incremental_graphs)} 个用户的增量图")
    total_nodes = sum(g.number_of_nodes() for g in incremental_graphs.values())
    total_edges = sum(g.number_of_edges() for g in incremental_graphs.values())
    print(f"总计: {total_nodes} 节点, {total_edges} 边")