"""
LLM元策略模块：动态调整专家权重

LLM作为高层次的元策略模块，基于历史反馈动态调整专家融合权重
"""

from typing import Dict, List, Optional
import json
import os


class EvaluationFeedback:
    """评估反馈结构"""

    def __init__(self, round_num: int, recall_at_k: float, hit_rate: float,
                 rank_distribution: Dict[int, int], error_patterns: Dict[str, int]):
        self.round_num = round_num
        self.recall_at_k = recall_at_k  # Recall@K
        self.hit_rate = hit_rate  # 命中率
        self.rank_distribution = rank_distribution  # {rank: count}
        self.error_patterns = error_patterns  # 错误模式统计


class UserSummary:
    """用户轨迹摘要"""

    def __init__(self, user_id: int, trajectory_length: int,
                 poi_diversity: float, category_distribution: Dict[str, int],
                 temporal_pattern: str):
        self.user_id = user_id
        self.trajectory_length = trajectory_length
        self.poi_diversity = poi_diversity  # POI多样性（unique POI数 / 总POI数）
        self.category_distribution = category_distribution
        self.temporal_pattern = temporal_pattern  # 'stable', 'exploratory', 'mixed'


class LLMMetaPolicy:
    """LLM驱动的元策略模块"""

    def __init__(self, expert_names: List[str], llm_client=None):
        """
        初始化元策略模块

        Args:
            expert_names: 专家名称列表
            llm_client: LLM客户端（可选，如果为None则使用规则策略）
        """
        self.expert_names = expert_names
        self.llm_client = llm_client

        # 初始权重：均匀分配
        self.current_weights = {name: 1.0 / len(expert_names) for name in expert_names}

    def adjust_weights(self,
                      previous_weights: Dict[str, float],
                      user_summaries: List[UserSummary],
                      evaluation_feedback: EvaluationFeedback) -> Dict[str, float]:
        """
        根据反馈调整专家权重

        Args:
            previous_weights: 上一轮的专家权重
            user_summaries: 用户轨迹摘要列表
            evaluation_feedback: 评估反馈

        Returns:
            Dict[expert_name, weight]: 新的专家权重
        """
        if self.llm_client is not None:
            # 使用LLM调整权重
            return self._llm_adjust_weights(previous_weights, user_summaries, evaluation_feedback)
        else:
            # 使用规则策略调整权重
            return self._rule_based_adjust_weights(previous_weights, evaluation_feedback)

    def _llm_adjust_weights(self, previous_weights: Dict[str, float],
                           user_summaries: List[UserSummary],
                           evaluation_feedback: EvaluationFeedback) -> Dict[str, float]:
        """使用LLM调整权重"""

        # 构建prompt
        prompt = self._build_prompt(previous_weights, user_summaries, evaluation_feedback)

        try:
            # 调用LLM
            from langchain_core.messages import HumanMessage
            messages = [HumanMessage(content=prompt)]
            response = self.llm_client.invoke(messages)

            # 解析LLM输出
            new_weights = self._parse_llm_response(response.content)

            # 验证和归一化权重
            new_weights = self._normalize_weights(new_weights)

            return new_weights

        except Exception as e:
            print(f"LLM调整权重失败: {e}，回退到规则策略")
            return self._rule_based_adjust_weights(previous_weights, evaluation_feedback)

    def _rule_based_adjust_weights(self, previous_weights: Dict[str, float],
                                   evaluation_feedback: EvaluationFeedback) -> Dict[str, float]:
        """
        基于规则的权重调整策略（作为LLM的回退）

        规则：
        1. 如果Recall@K提升，增加增量图专家权重
        2. 如果冷启动错误多，增加用户历史专家权重
        3. 如果类别错配多，增加category偏好专家权重
        """
        new_weights = previous_weights.copy()

        # 规则1: 根据整体表现调整增量图权重
        if evaluation_feedback.recall_at_k > 0.5:
            # 表现好，增加增量图权重
            if 'incremental_graph' in new_weights:
                new_weights['incremental_graph'] *= 1.1
        else:
            # 表现差，降低增量图权重，增加基础方法权重
            if 'incremental_graph' in new_weights:
                new_weights['incremental_graph'] *= 0.9
            if 'one_hop_transition' in new_weights:
                new_weights['one_hop_transition'] *= 1.1

        # 规则2: 根据错误模式调整
        error_patterns = evaluation_feedback.error_patterns
        if 'cold_start' in error_patterns and error_patterns['cold_start'] > 10:
            # 冷启动问题，增加用户历史权重
            if 'user_history' in new_weights:
                new_weights['user_history'] *= 1.2

        if 'category_mismatch' in error_patterns and error_patterns['category_mismatch'] > 10:
            # 类别错配，增加category偏好权重
            if 'category_preference' in new_weights:
                new_weights['category_preference'] *= 1.2

        # 归一化
        return self._normalize_weights(new_weights)

    def _build_prompt(self, previous_weights: Dict[str, float],
                     user_summaries: List[UserSummary],
                     evaluation_feedback: EvaluationFeedback) -> str:
        """构建LLM prompt"""

        prompt = f"""You are a meta-policy optimizer for a trajectory prediction system. Your task is to adjust the fusion weights of multiple prediction experts based on historical feedback.

## Current Expert Weights (Round {evaluation_feedback.round_num - 1}):
{json.dumps(previous_weights, indent=2)}

## Available Experts:
- one_hop_transition: Predicts based on direct transition probabilities
- user_history: Predicts based on user's historical preferences
- incremental_graph: Predicts based on learned patterns from feedback
- category_preference: Adjusts predictions based on user's category preferences (if available)

## User Behavior Summary:
- Total users: {len(user_summaries)}
- Average trajectory length: {sum(u.trajectory_length for u in user_summaries) / len(user_summaries):.1f}
- Average POI diversity: {sum(u.poi_diversity for u in user_summaries) / len(user_summaries):.2f}

## Evaluation Feedback (Round {evaluation_feedback.round_num}):
- Recall@K: {evaluation_feedback.recall_at_k:.4f}
- Hit Rate: {evaluation_feedback.hit_rate:.4f}
- Rank Distribution: {json.dumps(evaluation_feedback.rank_distribution)}
- Error Patterns: {json.dumps(evaluation_feedback.error_patterns)}

## Task:
Based on the above information, suggest new fusion weights for the next round. The weights should:
1. Sum to 1.0
2. Be in range [0.0, 1.0]
3. Adapt to the observed performance and error patterns

Return ONLY a JSON object with expert names as keys and weights as values. Example:
{{"one_hop_transition": 0.3, "user_history": 0.2, "incremental_graph": 0.4, "category_preference": 0.1}}
"""
        return prompt

    def _parse_llm_response(self, response: str) -> Dict[str, float]:
        """解析LLM响应"""
        try:
            # 尝试直接解析JSON
            weights = json.loads(response)
            return weights
        except json.JSONDecodeError:
            # 如果失败，尝试提取JSON部分
            import re
            json_match = re.search(r'\{[^}]+\}', response)
            if json_match:
                weights = json.loads(json_match.group())
                return weights
            else:
                raise ValueError("无法从LLM响应中提取权重")

    def _normalize_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """归一化权重，确保和为1"""
        # 确保所有专家都有权重
        for name in self.expert_names:
            if name not in weights:
                weights[name] = 0.0

        # 限制范围
        for name in weights:
            weights[name] = max(0.0, min(1.0, weights[name]))

        # 归一化
        total = sum(weights.values())
        if total > 0:
            for name in weights:
                weights[name] /= total
        else:
            # 如果总和为0，均匀分配
            for name in weights:
                weights[name] = 1.0 / len(weights)

        return weights

    def get_current_weights(self) -> Dict[str, float]:
        """获取当前权重"""
        return self.current_weights.copy()

    def update_weights(self, new_weights: Dict[str, float]):
        """更新当前权重"""
        self.current_weights = new_weights


def create_meta_policy(expert_names: List[str], use_llm: bool = False,
                      llm_api_key: Optional[str] = None) -> LLMMetaPolicy:
    """
    创建元策略模块的工厂函数

    Args:
        expert_names: 专家名称列表
        use_llm: 是否使用LLM
        llm_api_key: LLM API密钥（如果use_llm为True）

    Returns:
        LLMMetaPolicy实例
    """
    llm_client = None

    if use_llm:
        from langchain_qwq import ChatQwen
        llm_client = ChatQwen(
              api_key=llm_api_key or "EMPTY",
              base_url="http://localhost:8000/v1",
              model="Qwen/Qwen2.5-7B-Instruct"
        )

    return LLMMetaPolicy(expert_names, llm_client)


def main():
    """测试元策略模块"""
    print("=" * 60)
    print("LLM元策略模块测试")
    print("=" * 60)

    # 1. 定义专家
    expert_names = ['one_hop_transition', 'user_history', 'incremental_graph', 'category_preference']

    # 2. 创建元策略（不使用LLM，使用规则策略）
    print("\n创建元策略模块（基于规则）...")
    meta_policy = create_meta_policy(expert_names, use_llm=True)

    print(f"初始权重: {meta_policy.get_current_weights()}")

    # 3. 创建模拟的用户摘要
    print("\n创建模拟用户数据...")
    user_summaries = [
        UserSummary(user_id=1, trajectory_length=50, poi_diversity=0.6,
                   category_distribution={'restaurant': 20, 'shop': 15, 'entertainment': 15},
                   temporal_pattern='stable'),
        UserSummary(user_id=2, trajectory_length=30, poi_diversity=0.8,
                   category_distribution={'restaurant': 10, 'park': 12, 'museum': 8},
                   temporal_pattern='exploratory'),
        UserSummary(user_id=3, trajectory_length=40, poi_diversity=0.5,
                   category_distribution={'restaurant': 25, 'shop': 10, 'gym': 5},
                   temporal_pattern='mixed'),
    ]
    print(f"用户数量: {len(user_summaries)}")

    # 4. 模拟第一轮评估反馈（表现较差）
    print("\n第一轮评估反馈（表现较差）...")
    feedback_round1 = EvaluationFeedback(
        round_num=1,
        recall_at_k=0.35,
        hit_rate=0.42,
        rank_distribution={1: 15, 2: 10, 3: 8, 4: 5, 5: 4},
        error_patterns={'cold_start': 15, 'category_mismatch': 8, 'other': 19}
    )
    print(f"Recall@K: {feedback_round1.recall_at_k:.4f}")
    print(f"Hit Rate: {feedback_round1.hit_rate:.4f}")
    print(f"错误模式: {feedback_round1.error_patterns}")

    # 5. 调整权重
    print("\n调整权重...")
    previous_weights = meta_policy.get_current_weights()
    new_weights = meta_policy.adjust_weights(previous_weights, user_summaries, feedback_round1)
    meta_policy.update_weights(new_weights)

    print(f"调整后权重: {new_weights}")
    print("\n权重变化:")
    for expert in expert_names:
        change = new_weights[expert] - previous_weights[expert]
        print(f"  {expert}: {previous_weights[expert]:.4f} -> {new_weights[expert]:.4f} ({change:+.4f})")

    # 6. 模拟第二轮评估反馈（表现改善）
    print("\n" + "=" * 60)
    print("第二轮评估反馈（表现改善）...")
    feedback_round2 = EvaluationFeedback(
        round_num=2,
        recall_at_k=0.58,
        hit_rate=0.65,
        rank_distribution={1: 28, 2: 18, 3: 12, 4: 8, 5: 6},
        error_patterns={'cold_start': 8, 'category_mismatch': 5, 'other': 9}
    )
    print(f"Recall@K: {feedback_round2.recall_at_k:.4f}")
    print(f"Hit Rate: {feedback_round2.hit_rate:.4f}")
    print(f"错误模式: {feedback_round2.error_patterns}")

    # 7. 再次调整权重
    print("\n再次调整权重...")
    previous_weights = meta_policy.get_current_weights()
    new_weights = meta_policy.adjust_weights(previous_weights, user_summaries, feedback_round2)
    meta_policy.update_weights(new_weights)

    print(f"调整后权重: {new_weights}")
    print("\n权重变化:")
    for expert in expert_names:
        change = new_weights[expert] - previous_weights[expert]
        print(f"  {expert}: {previous_weights[expert]:.4f} -> {new_weights[expert]:.4f} ({change:+.4f})")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()