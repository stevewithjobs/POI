"""
简化的用户偏好分析模块
根据用户轨迹、预测值、真值，生成偏好类别Top5和抑制类别Top5
"""

from typing import List, Dict, Optional
from collections import Counter
import json


def analyze_user_preference(
    graph,  # 原始图，用于读取POI的category
    user_id: int,
    trajectory_pois: List[int],  # 用户轨迹的POI ID列表
    predicted_pois: List[int],    # 所有预测的POI ID
    ground_truth_pois: List[int], # 所有真值的POI ID
    llm_client=None
) -> Dict:
    """
    分析用户偏好，返回Top5偏好类别和Top5抑制类别

    Args:
        graph: 原始图（POI节点包含category属性）
        user_id: 用户ID
        trajectory_pois: 用户轨迹中所有POI ID
        predicted_pois: 预测结果的POI ID列表
        ground_truth_pois: 真值的POI ID列表
        llm_client: LLM客户端（可选）

    Returns:
        {
            'user_id': int,
            'boost_categories': [类别1, 类别2, ...],  # Top5偏好类别
            'suppress_categories': [类别A, 类别B, ...],  # Top5抑制类别
            'method': 'llm' or 'statistical'
        }
    """
    # 从graph读取POI的category
    trajectory_categories = [graph.nodes[f"poi_{poi}"].get('category', 'unknown') for poi in trajectory_pois]
    predicted_categories = [graph.nodes[f"poi_{poi}"].get('category', 'unknown') for poi in predicted_pois]
    ground_truth_categories = [graph.nodes[f"poi_{poi}"].get('category', 'unknown') for poi in ground_truth_pois]

    if llm_client:
        return _llm_analyze(user_id, trajectory_categories, predicted_categories,
                          ground_truth_categories, llm_client)
    else:
        return _statistical_analyze(user_id, trajectory_categories, predicted_categories,
                                   ground_truth_categories)


def _statistical_analyze(
    user_id: int,
    trajectory_categories: List[str],
    predicted_categories: List[str],
    ground_truth_categories: List[str]
) -> Dict:
    """统计方法分析用户偏好"""

    # 1. 统计轨迹中的类别频率
    trajectory_counts = Counter(trajectory_categories)

    # 2. 统计预测和真值的匹配情况
    prediction_correct = {}  # {category: (correct_count, total_count)}
    for pred, truth in zip(predicted_categories, ground_truth_categories):
        if truth not in prediction_correct:
            prediction_correct[truth] = {'correct': 0, 'total': 0}
        prediction_correct[truth]['total'] += 1
        if pred == truth:
            prediction_correct[truth]['correct'] += 1

    # 3. 计算偏好分数：轨迹频率 + 预测准确率
    preference_scores = {}
    for category in set(trajectory_categories + ground_truth_categories):
        # 轨迹频率得分（归一化）
        traj_score = trajectory_counts.get(category, 0) / len(trajectory_categories) if trajectory_categories else 0

        # 预测准确率得分
        if category in prediction_correct and prediction_correct[category]['total'] > 0:
            acc_score = prediction_correct[category]['correct'] / prediction_correct[category]['total']
        else:
            acc_score = 0.5  # 默认中性

        # 综合得分：70%轨迹频率 + 30%预测准确率
        preference_scores[category] = traj_score * 0.3 + acc_score * 0.7

    # 4. 识别应该抑制的类别（预测过度但实际不常出现）
    over_predicted = Counter(predicted_categories)
    suppress_scores = {}
    for category in over_predicted:
        pred_freq = over_predicted[category] / len(predicted_categories) if predicted_categories else 0
        actual_freq = trajectory_counts.get(category, 0) / len(trajectory_categories) if trajectory_categories else 0

        # 如果预测频率远大于实际频率，应该抑制
        if pred_freq > actual_freq * 1.5:
            suppress_scores[category] = pred_freq - actual_freq

    # 5. 取Top5
    boost_categories = [cat for cat, _ in sorted(preference_scores.items(),
                                                 key=lambda x: -x[1])][:10]
    suppress_categories = [cat for cat, _ in sorted(suppress_scores.items(),
                                                   key=lambda x: -x[1])][:5]

    return {
        'user_id': user_id,
        'boost_categories': boost_categories,
        'suppress_categories': suppress_categories,
        'method': 'statistical'
    }


def _llm_analyze(
    user_id: int,
    trajectory_categories: List[str],
    predicted_categories: List[str],
    ground_truth_categories: List[str],
    llm_client
) -> Dict:
    """使用LLM分析用户偏好"""

    # 统计信息
    traj_counts = Counter(trajectory_categories)
    pred_counts = Counter(predicted_categories)
    truth_counts = Counter(ground_truth_categories)

    # 构建prompt
    prompt = f"""分析用户 {user_id} 的POI偏好，根据以下信息：

【用户实际访问】（按频率排序）
{_format_category_counts(traj_counts, top_n=10)}

【模型预测类别】（按频率排序）
{_format_category_counts(pred_counts, top_n=10)}

【真实类别】（按频率排序）
{_format_category_counts(truth_counts, top_n=10)}

【任务】
1. 分析用户真正喜欢的类别（应该提升权重）- Top5
2. 分析模型过度预测但用户不喜欢的类别（应该抑制权重）- Top5

返回JSON格式：
{{
    "boost_categories": ["类别1", "类别2", "类别3", "类别4", "类别5"],
    "suppress_categories": ["类别A", "类别B", "类别C", "类别D", "类别E"]
}}

只返回JSON，不要其他内容。"""

    try:
        response = llm_client.generate(prompt)

        # 解析响应
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.endswith("```"):
            response = response[:-3]

        result = json.loads(response.strip())

        return {
            'user_id': user_id,
            'boost_categories': result.get('boost_categories', [])[:5],
            'suppress_categories': result.get('suppress_categories', [])[:5],
            'method': 'llm'
        }

    except Exception as e:
        print(f"LLM分析失败，回退到统计方法: {e}")
        return _statistical_analyze(user_id, trajectory_categories,
                                   predicted_categories, ground_truth_categories)


def _format_category_counts(counter: Counter, top_n: int = 10) -> str:
    """格式化类别统计"""
    if not counter:
        return "  无数据"

    total = sum(counter.values())
    lines = []
    for cat, count in counter.most_common(top_n):
        percentage = count / total * 100
        lines.append(f"  - {cat}: {count}次 ({percentage:.1f}%)")
    return "\n".join(lines)


# 注意：apply_preference_weights函数已被移除
# category偏好调整的逻辑现在直接在predictor.py的predict_next_poi_candidates()中实现
# 通过从graph读取POI的category属性来进行调整


def update_user_preference_in_graph(
    incremental_graph,
    user_id: int,
    boost_categories: List[str],
    suppress_categories: List[str],
    learning_rate: float = 0.1
):
    """
    将用户偏好信息**累积更新**到增量图的user node上

    采用连续权重更新机制，而不是简单覆盖：
    - 每个类别维护一个权重值（初始为0）
    - boost类别权重增加，suppress类别权重降低
    - 多轮累积，体现长期偏好

    Args:
        incremental_graph: 用户的增量图
        user_id: 用户ID
        boost_categories: Top5偏好类别（本轮）
        suppress_categories: Top5抑制类别（本轮）
        learning_rate: 权重更新步长（默认0.1）

    使用示例：
        # 分析用户偏好
        result = analyze_user_preference(
            graph=graph,
            user_id=user_id,
            trajectory_pois=traj_pois,
            predicted_pois=pred_pois,
            ground_truth_pois=truth_pois
        )

        # 累积更新到增量图的user node
        update_user_preference_in_graph(
            incremental_graph=user_graphs[user_id],
            user_id=user_id,
            boost_categories=result['boost_categories'],
            suppress_categories=result['suppress_categories'],
            learning_rate=0.1  # 每轮调整10%
        )
    """
    user_node = f"user_{user_id}"

    # 如果user node不存在，创建它
    if user_node not in incremental_graph:
        incremental_graph.add_node(user_node, node_type='user')

    # 获取或初始化category_weights
    if 'category_weights' not in incremental_graph.nodes[user_node]:
        incremental_graph.nodes[user_node]['category_weights'] = {}

    category_weights = incremental_graph.nodes[user_node]['category_weights']

    # 更新boost类别的权重（增加）
    for i, category in enumerate(boost_categories):
        # 根据排名给不同的权重增量：Top1最大，Top5最小
        rank_factor = 1.0 - (i / len(boost_categories)) * 0.5  # 1.0, 0.9, 0.8, 0.7, 0.6
        current_weight = category_weights.get(category, 0.0)
        # 权重增加，但有上限1.0
        new_weight = min(1.0, current_weight + learning_rate * rank_factor)
        category_weights[category] = new_weight

    # 更新suppress类别的权重（降低）
    for i, category in enumerate(suppress_categories):
        rank_factor = 1.0 - (i / len(suppress_categories)) * 0.5
        current_weight = category_weights.get(category, 0.0)
        # 权重降低，但有下限-1.0
        new_weight = max(-1.0, current_weight - learning_rate * rank_factor)
        category_weights[category] = new_weight

    # 权重衰减：未在本轮boost/suppress中的类别，权重向0衰减
    decay_factor = 0.95
    all_current_categories = set(boost_categories + suppress_categories)
    for category in list(category_weights.keys()):
        if category not in all_current_categories:
            category_weights[category] *= decay_factor
            # 如果权重接近0，删除
            if abs(category_weights[category]) < 0.01:
                del category_weights[category]

    # 保存更新后的权重
    incremental_graph.nodes[user_node]['category_weights'] = category_weights


# ===== 测试示例 =====

if __name__ == "__main__":
    import networkx as nx

    # 创建模拟图
    mock_graph = nx.MultiDiGraph()
    # 添加POI节点和category属性
    mock_graph.add_node('poi_1', category='Coffee Shop')
    mock_graph.add_node('poi_2', category='Office')
    mock_graph.add_node('poi_3', category='Restaurant')
    mock_graph.add_node('poi_4', category='Park')
    mock_graph.add_node('poi_5', category='Museum')
    mock_graph.add_node('poi_6', category='Airport')

    # 示例数据：POI ID列表
    user_id = 123
    trajectory_pois = [1, 2, 1, 3, 2, 4, 1, 5]  # Coffee Shop, Office, Coffee Shop, Restaurant, ...
    predicted_pois = [2, 1, 2, 1, 5, 1]  # Office, Coffee Shop, Office, Coffee Shop, Museum, Coffee Shop
    ground_truth_pois = [2, 1, 3, 2, 4, 5]  # Office, Coffee Shop, Restaurant, Office, Park, Museum

    # 分析偏好
    result = analyze_user_preference(
        graph=mock_graph,
        user_id=user_id,
        trajectory_pois=trajectory_pois,
        predicted_pois=predicted_pois,
        ground_truth_pois=ground_truth_pois
    )

    print("=" * 60)
    print("用户偏好分析结果")
    print("=" * 60)
    print(f"用户ID: {result['user_id']}")
    print(f"分析方法: {result['method']}")
    print(f"\n应该提升的类别（Top5）:")
    for i, cat in enumerate(result['boost_categories'], 1):
        print(f"  {i}. {cat}")
    print(f"\n应该抑制的类别（Top5）:")
    for i, cat in enumerate(result['suppress_categories'], 1):
        print(f"  {i}. {cat}")

    # 测试多轮累积更新
    print("\n" + "=" * 60)
    print("测试多轮累积更新category权重")
    print("=" * 60)

    incremental_graph = nx.DiGraph()

    # 第1轮更新
    print("\n第1轮更新:")
    update_user_preference_in_graph(
        incremental_graph=incremental_graph,
        user_id=user_id,
        boost_categories=result['boost_categories'],
        suppress_categories=result['suppress_categories'],
        learning_rate=0.5
    )

    user_node = f"user_{user_id}"
    weights = incremental_graph.nodes[user_node]['category_weights']
    print(f"Category权重:")
    for cat, w in sorted(weights.items(), key=lambda x: -x[1]):
        print(f"  {cat:15s}: {w:+.3f}")

    # 第2轮更新（假设偏好变化）
    print("\n第2轮更新（Coffee Shop依然偏好，Airport依然抑制）:")
    update_user_preference_in_graph(
        incremental_graph=incremental_graph,
        user_id=user_id,
        boost_categories=['Coffee Shop', 'Office', 'Park', 'Restaurant', 'Museum'],
        suppress_categories=['Airport'],
        learning_rate=0.1
    )

    weights = incremental_graph.nodes[user_node]['category_weights']
    print(f"Category权重（累积后）:")
    for cat, w in sorted(weights.items(), key=lambda x: -x[1]):
        print(f"  {cat:15s}: {w:+.3f}")

    # 第3轮更新
    print("\n第3轮更新（持续累积）:")
    update_user_preference_in_graph(
        incremental_graph=incremental_graph,
        user_id=user_id,
        boost_categories=['Coffee Shop', 'Restaurant', 'Museum', 'Park', 'Office'],
        suppress_categories=['Airport'],
        learning_rate=0.1
    )

    weights = incremental_graph.nodes[user_node]['category_weights']
    print(f"Category权重（继续累积）:")
    for cat, w in sorted(weights.items(), key=lambda x: -x[1]):
        print(f"  {cat:15s}: {w:+.3f}")

    print("\n权重说明:")
    print("  正值：用户偏好的类别，分数会提升")
    print("  负值：应该抑制的类别，分数会降低")
    print("  权重范围：[-1.0, 1.0]")
    print("  多轮累积：权重随着每轮分析不断调整，体现长期偏好")