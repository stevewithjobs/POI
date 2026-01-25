"""
基于LangGraph的双Agent轨迹预测框架

Agent1 (PredictionAgent): 基于图结构预测用户下一个POI
Agent2 (IncrementalGraphAgent): 根据预测结果生成用户增量图

对每个用户轨迹中的每个POI进行预测，构建完整的增量图
"""

import json
import pickle
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Literal, Optional

import networkx as nx
from langgraph.graph import StateGraph, START, END
from tqdm import tqdm

# 导入独立的预测模块
from predictor import predict_next_poi, predict_next_poi_candidates
# 导入用户偏好分析模块
from user_preference_analyzer import analyze_user_preference, update_user_preference_in_graph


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
    predicted_poi: int
    ground_truth: int  # 真实的下一个POI
    probability: float
    is_correct: bool   # 预测是否正确


class State(TypedDict):
    """工作流状态"""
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
    current_accuracy: float  # 当前轮准确率
    best_accuracy: float     # 历史最佳准确率
    no_improve_count: int    # 连续未提升轮数
    # 用户偏好分析配/置
    use_category_preference: bool  # 是否启用category偏好分析
    preference_update_interval: int  # 多少轮更新一次用户偏好（默认5）


# ============================================================
# Agent1: 预测Agent
# ============================================================

def prediction_agent(state: State) -> State:
    """
    Agent1: 预测Agent
    对每个用户轨迹中的每个转移进行预测，并记录真值
    """
    round_num = state['current_round']
    messages = state['messages'].copy()
    messages.append(f"\n[Round {round_num}] === Agent1 (Prediction) ===")

    predictions: List[PredictionResult] = []
    incremental_graphs = state['incremental_graphs']
    user_trajectories = state['user_trajectories']

    total_correct = 0
    total_predictions = 0

    for user_id in tqdm(state['target_users'], desc=f"Round {round_num} 预测", leave=False):
        # 获取用户轨迹中的所有POI
        trajectory = user_trajectories.get(user_id, [])

        if len(trajectory) < 2:
            messages.append(f"  User {user_id}: 轨迹太短，跳过")
            continue

        # 获取该用户的增量图（如果不存在则使用空图）
        user_inc_graph = incremental_graphs.get(user_id, nx.DiGraph())

        user_correct = 0
        # 对轨迹中的每个转移进行预测（current_poi -> ground_truth）
        for i in range(len(trajectory) - 1):
            current_poi = trajectory[i]
            ground_truth = trajectory[i + 1]  # 真实的下一个POI

            predicted_poi, probability = predict_next_poi(
                state['original_graph'],
                user_id,
                current_poi,
                user_inc_graph,
                use_category_preference=state['use_category_preference']
            )

            if predicted_poi != -1:
                is_correct = (predicted_poi == ground_truth)
                predictions.append(PredictionResult(
                    user_id=user_id,
                    current_poi=current_poi,
                    predicted_poi=predicted_poi,
                    ground_truth=ground_truth,
                    probability=probability,
                    is_correct=is_correct
                ))
                total_predictions += 1
                if is_correct:
                    user_correct += 1
                    total_correct += 1

        acc = user_correct / (len(trajectory) - 1) * 100 if len(trajectory) > 1 else 0
        messages.append(f"  User {user_id}: {len(trajectory)-1} 转移, 准确率 {acc:.1f}%")

    current_accuracy = total_correct / total_predictions if total_predictions > 0 else 0
    messages.append(f"  共 {total_predictions} 个预测, 正确 {total_correct}, 准确率 {current_accuracy*100:.2f}%")

    return {
        **state,
        'predictions': predictions,
        'current_accuracy': current_accuracy,
        'messages': messages
    }


# ============================================================
# Agent2: 增量图构建Agent
# ============================================================

def incremental_graph_agent(state: State) -> State:
    """
    Agent2: 增量图构建Agent
    根据Agent1的预测结果，为每个用户更新其独立的增量图

    反馈学习机制：
    - 预测正确：强化预测边的权重（正反馈）
    - 预测错误：降低预测边权重（负反馈）+ 添加/强化真实边（正反馈）
    """
    round_num = state['current_round']
    messages = state['messages'].copy()
    messages.append(f"[Round {round_num}] === Agent2 (Incremental Graph) ===")

    # 复制所有用户的增量图
    incremental_graphs = {uid: g.copy() for uid, g in state['incremental_graphs'].items()}
    predictions = state['predictions']

    total_new_edges = 0
    total_updated_edges = 0
    correct_count = 0
    wrong_count = 0

    # 反馈学习参数
    REWARD_FACTOR = 1.5      # 正确预测的奖励系数
    PENALTY_FACTOR = 0.5     # 错误预测的惩罚系数
    GROUND_TRUTH_BONUS = 1.0 # 真实转移的基础权重

    for pred in predictions:
        user_id = pred['user_id']
        current_poi = pred['current_poi']
        predicted_poi = pred['predicted_poi']
        ground_truth = pred['ground_truth']
        probability = pred['probability']
        is_correct = pred['is_correct']

        # 获取或创建该用户的增量图
        if user_id not in incremental_graphs:
            incremental_graphs[user_id] = nx.DiGraph()
        user_graph = incremental_graphs[user_id]

        # 节点ID
        current_node = f"poi_{current_poi}"
        predicted_node = f"poi_{predicted_poi}"
        ground_truth_node = f"poi_{ground_truth}"

        # 确保POI节点存在
        for node, poi_id in [(current_node, current_poi),
                              (predicted_node, predicted_poi),
                              (ground_truth_node, ground_truth)]:
            if node not in user_graph:
                user_graph.add_node(node, node_type='poi', poi_id=poi_id)

        if is_correct:
            # 预测正确：强化预测边
            correct_count += 1
            reward_weight = probability * REWARD_FACTOR

            if user_graph.has_edge(current_node, predicted_node):
                user_graph[current_node][predicted_node]['weight'] += reward_weight
                user_graph[current_node][predicted_node]['count'] += 1
                user_graph[current_node][predicted_node]['correct_count'] = \
                    user_graph[current_node][predicted_node].get('correct_count', 0) + 1
                total_updated_edges += 1
            else:
                user_graph.add_edge(
                    current_node, predicted_node,
                    edge_type='PREDICTED_TRANSITION',
                    weight=reward_weight,
                    count=1,
                    correct_count=1,
                    wrong_count=0,
                    created_round=round_num
                )
                total_new_edges += 1
        else:
            # 预测错误
            wrong_count += 1

            # 1. 降低错误预测边的权重（负反馈）
            penalty_weight = probability * PENALTY_FACTOR
            if user_graph.has_edge(current_node, predicted_node):
                # 降低权重但不低于0
                current_weight = user_graph[current_node][predicted_node]['weight']
                user_graph[current_node][predicted_node]['weight'] = max(0, current_weight - penalty_weight)
                user_graph[current_node][predicted_node]['wrong_count'] = \
                    user_graph[current_node][predicted_node].get('wrong_count', 0) + 1
                total_updated_edges += 1
            else:
                # 即使是新边，也记录错误次数
                user_graph.add_edge(
                    current_node, predicted_node,
                    edge_type='PREDICTED_TRANSITION',
                    weight=0,  # 错误预测初始权重为0
                    count=1,
                    correct_count=0,
                    wrong_count=1,
                    created_round=round_num
                )
                total_new_edges += 1

            # 2. 添加/强化真实转移边（正反馈）
            if user_graph.has_edge(current_node, ground_truth_node):
                user_graph[current_node][ground_truth_node]['weight'] += GROUND_TRUTH_BONUS
                user_graph[current_node][ground_truth_node]['count'] += 1
                user_graph[current_node][ground_truth_node]['correct_count'] = \
                    user_graph[current_node][ground_truth_node].get('correct_count', 0) + 1
            else:
                user_graph.add_edge(
                    current_node, ground_truth_node,
                    edge_type='GROUND_TRUTH_TRANSITION',
                    weight=GROUND_TRUTH_BONUS,
                    count=1,
                    correct_count=1,
                    wrong_count=0,
                    created_round=round_num
                )
                total_new_edges += 1

    # 统计信息
    total_nodes = sum(g.number_of_nodes() for g in incremental_graphs.values())
    total_edges = sum(g.number_of_edges() for g in incremental_graphs.values())

    messages.append(f"  正确预测: {correct_count}, 错误预测: {wrong_count}")
    messages.append(f"  新增边: {total_new_edges}, 更新边: {total_updated_edges}")
    messages.append(f"  用户数: {len(incremental_graphs)}, 总节点: {total_nodes}, 总边: {total_edges}")

    # 定期更新用户偏好（如果启用）
    if state['use_category_preference']:
        preference_interval = state['preference_update_interval']
        if round_num % preference_interval == 0:
            messages.append(f"\n[Round {round_num}] === 更新用户Category偏好 ===")
            updated_users = 0

            for user_id in state['target_users']:
                # 收集该用户的轨迹POI列表
                trajectory = state['user_trajectories'].get(user_id, [])
                if len(trajectory) < 5:
                    continue  # 轨迹太短，跳过

                # 收集该用户本轮的预测记录
                user_predictions = [p for p in predictions if p['user_id'] == user_id]
                if len(user_predictions) < 3:
                    continue  # 预测太少，跳过

                # 提取POI ID列表
                predicted_pois = [p['predicted_poi'] for p in user_predictions]
                ground_truth_pois = [p['ground_truth'] for p in user_predictions]

                try:
                    # 分析用户偏好
                    pref_result = analyze_user_preference(
                        graph=state['original_graph'],
                        user_id=user_id,
                        trajectory_pois=trajectory,
                        predicted_pois=predicted_pois,
                        ground_truth_pois=ground_truth_pois,
                        llm_client=None  # 使用统计方法
                    )

                    # 更新到增量图的user node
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

    # 早停检查
    current_accuracy = state['current_accuracy']
    best_accuracy = state['best_accuracy']
    no_improve_count = state['no_improve_count']

    if current_accuracy > best_accuracy:
        # 准确率提升，更新最佳准确率
        best_accuracy = current_accuracy
        no_improve_count = 0
        messages.append(f"  准确率提升! 新最佳: {best_accuracy*100:.2f}%")
        # 实时输出进度
        print(f"  Round {round_num}: 准确率 {current_accuracy*100:.2f}% ↑")
    else:
        # 准确率未提升
        no_improve_count += 1
        messages.append(f"  准确率未提升 (当前: {current_accuracy*100:.2f}%, 最佳: {best_accuracy*100:.2f}%)")
        # 实时输出进度
        print(f"  Round {round_num}: 准确率 {current_accuracy*100:.2f}% (未提升, 最佳: {best_accuracy*100:.2f}%)")

    # 更新轮次
    next_round = round_num + 1

    # 判断是否完成：达到最大轮次 或 准确率不再提升
    is_complete = (next_round > state['max_rounds']) or (no_improve_count >= 1)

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

def build_workflow() -> StateGraph:
    """构建LangGraph工作流"""
    workflow = StateGraph(State)

    # 添加节点
    workflow.add_node("prediction_agent", prediction_agent)
    workflow.add_node("incremental_graph_agent", incremental_graph_agent)

    # 添加边
    workflow.add_edge(START, "prediction_agent")
    workflow.add_edge("prediction_agent", "incremental_graph_agent")

    # 条件边：决定是否继续循环
    workflow.add_conditional_edges(
        "incremental_graph_agent",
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


def run_workflow(graph_path: str, traj_path: str, target_users: List[int], max_rounds: int = 3):
    """运行工作流"""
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
        messages=["=== 开始双Agent轨迹预测 ==="],
        # 早停相关
        current_accuracy=0.0,
        best_accuracy=0.0,
        no_improve_count=0,
        # 用户偏好分析
        use_category_preference=True,  # 启用category偏好分析
        preference_update_interval=1   # 每2轮更新一次用户偏好
    )

    # 构建并运行工作流
    print("构建工作流...")
    workflow = build_workflow()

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
    target_users = list(range(998))

    # 运行工作流
    incremental_graphs = run_workflow(
        graph_path=str(graph_path),
        traj_path=str(traj_path),
        target_users=target_users,
        max_rounds=20
    )

    # 保存所有用户的增量图
    save_incremental_graphs(incremental_graphs, str(output_path))
    print(f"\n增量图已保存至: {output_path}")
    print(f"共 {len(incremental_graphs)} 个用户的增量图")
    total_nodes = sum(g.number_of_nodes() for g in incremental_graphs.values())
    total_edges = sum(g.number_of_edges() for g in incremental_graphs.values())
    print(f"总计: {total_nodes} 节点, {total_edges} 边")