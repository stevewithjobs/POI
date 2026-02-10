#!/usr/bin/env python3
"""
分析测试轨迹中最后转移关系的特征

分析内容：
1. 最后转移（倒数第二个POI到最后一个POI）在图中需要多少跳（hop）
2. 该转移在全局图中的特征：
   - 边权重（transition_count）
   - 边权重在所有边中的排序和占比
   - 从源节点出发的所有转移中的排序
   - 目标节点的入度和出度统计
"""

import json
import pickle
import networkx as nx
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional


def load_test_data(filepath: str):
    """加载测试数据"""
    test_data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            test_data.append(json.loads(line.strip()))
    return test_data


def load_graph(filepath: str) -> nx.MultiDiGraph:
    """加载轨迹图"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def get_shortest_path_length(graph: nx.MultiDiGraph,
                             poi_from: int,
                             poi_to: int) -> Optional[int]:
    """
    计算两个POI之间的最短路径长度（hop数）

    Args:
        graph: 轨迹图
        poi_from: 源POI
        poi_to: 目标POI

    Returns:
        最短路径长度，如果不可达返回None
    """
    source = f"poi_{poi_from}"
    target = f"poi_{poi_to}"

    # 检查节点是否存在
    if source not in graph or target not in graph:
        return None

    # 创建简单有向图（去除多重边和边类型限制）
    simple_graph = nx.DiGraph()
    for u, v, data in graph.edges(data=True):
        if data.get('edge_type') == 'TRANSITION':
            simple_graph.add_edge(u, v)

    try:
        return nx.shortest_path_length(simple_graph, source, target)
    except nx.NetworkXNoPath:
        return None


def get_edge_weight(graph: nx.MultiDiGraph,
                    poi_from: int,
                    poi_to: int) -> int:
    """
    获取两个POI之间的转移权重（transition_count）

    Args:
        graph: 轨迹图
        poi_from: 源POI
        poi_to: 目标POI

    Returns:
        转移权重，如果边不存在返回0
    """
    source = f"poi_{poi_from}"
    target = f"poi_{poi_to}"

    if not graph.has_edge(source, target):
        return 0

    # MultiDiGraph可能有多条边，取最大的transition_count
    max_count = 0
    for key, data in graph[source][target].items():
        if data.get('edge_type') == 'TRANSITION':
            count = data.get('transition_count', 0)
            max_count = max(max_count, count)

    return max_count


def analyze_transition_features(graph: nx.MultiDiGraph,
                                poi_from: int,
                                poi_to: int) -> Dict:
    """
    分析转移关系在全局图中的特征

    Args:
        graph: 轨迹图
        poi_from: 源POI
        poi_to: 目标POI

    Returns:
        特征字典
    """
    source = f"poi_{poi_from}"
    target = f"poi_{poi_to}"

    features = {
        'poi_from': poi_from,
        'poi_to': poi_to,
        'edge_exists': False,
        'edge_weight': 0,
        'global_rank': None,
        'global_percentile': None,
        'source_out_degree': 0,
        'source_rank': None,
        'source_percentile': None,
        'target_in_degree': 0,
        'target_out_degree': 0,
    }

    # 1. 收集所有TRANSITION边的权重
    all_edge_weights = []
    for u, v, data in graph.edges(data=True):
        if data.get('edge_type') == 'TRANSITION':
            all_edge_weights.append(data.get('transition_count', 0))

    all_edge_weights.sort(reverse=True)
    total_edges = len(all_edge_weights)

    # 2. 获取当前边的权重
    edge_weight = get_edge_weight(graph, poi_from, poi_to)
    features['edge_weight'] = edge_weight

    if edge_weight > 0:
        features['edge_exists'] = True

        # 3. 全局排序
        rank = sum(1 for w in all_edge_weights if w > edge_weight) + 1
        features['global_rank'] = rank
        features['global_percentile'] = (rank / total_edges) * 100 if total_edges > 0 else None

        # 4. 从源节点出发的转移统计
        if source in graph:
            source_transitions = []
            for _, next_poi, data in graph.out_edges(source, data=True):
                if data.get('edge_type') == 'TRANSITION':
                    source_transitions.append((
                        next_poi,
                        data.get('transition_count', 0)
                    ))

            source_transitions.sort(key=lambda x: -x[1])
            features['source_out_degree'] = len(source_transitions)

            # 在源节点转移中的排序
            for i, (next_poi, weight) in enumerate(source_transitions, 1):
                if next_poi == target:
                    features['source_rank'] = i
                    features['source_percentile'] = (i / len(source_transitions)) * 100
                    break

    # 5. 目标节点的度数统计
    if target in graph:
        # 入度（多少POI可以转移到目标）
        in_count = 0
        for _, _, data in graph.in_edges(target, data=True):
            if data.get('edge_type') == 'TRANSITION':
                in_count += 1
        features['target_in_degree'] = in_count

        # 出度（目标可以转移到多少POI）
        out_count = 0
        for _, _, data in graph.out_edges(target, data=True):
            if data.get('edge_type') == 'TRANSITION':
                out_count += 1
        features['target_out_degree'] = out_count

    return features


def analyze_all_trajectories(test_data, graph: nx.MultiDiGraph):
    """
    分析所有测试轨迹

    Args:
        test_data: 测试数据列表
        graph: 轨迹图

    Returns:
        分析结果列表
    """
    results = []

    print(f"正在分析 {len(test_data)} 条测试轨迹...")

    for idx, traj in enumerate(test_data):
        if (idx + 1) % 100 == 0:
            print(f"  进度: {idx + 1}/{len(test_data)}")

        user_id = traj['user_id']
        visits = traj['visits']

        # 过滤掉空timestamp的visit（最后一个）
        valid_visits = [v for v in visits if v['timestamp']]

        if len(valid_visits) < 1:
            print(f"  警告: user {user_id} 没有足够的历史访问")
            continue

        # 倒数第二个POI（当前位置）
        current_poi = valid_visits[-1]['poi_id']

        # 最后一个POI（要预测的目标）
        target_visit = [v for v in visits if not v['timestamp']]
        if not target_visit:
            print(f"  警告: user {user_id} 没有目标POI")
            continue

        target_poi = target_visit[0]['poi_id']

        # 分析
        result = {
            'user_id': user_id,
            'trajectory_length': len(valid_visits),
            'current_poi': current_poi,
            'target_poi': target_poi,
        }

        # 1. 计算最短路径长度
        hop_count = get_shortest_path_length(graph, current_poi, target_poi)
        result['shortest_path_hops'] = hop_count

        # 2. 分析转移特征
        features = analyze_transition_features(graph, current_poi, target_poi)
        result.update(features)

        # 3. 获取POI类别信息
        current_poi_node = f"poi_{current_poi}"
        target_poi_node = f"poi_{target_poi}"

        if current_poi_node in graph:
            result['current_poi_category'] = graph.nodes[current_poi_node].get('category', 'unknown')
        else:
            result['current_poi_category'] = 'unknown'

        if target_poi_node in graph:
            result['target_poi_category'] = graph.nodes[target_poi_node].get('category', 'unknown')
        else:
            result['target_poi_category'] = 'unknown'

        results.append(result)

    return results


def print_statistics(results):
    """打印统计信息"""
    df = pd.DataFrame(results)

    print("\n" + "="*80)
    print("最短路径长度（Hop Count）统计")
    print("="*80)

    # Hop count统计
    hop_counts = df['shortest_path_hops'].dropna()
    print(f"总测试样本数: {len(df)}")
    print(f"可达样本数: {len(hop_counts)}")
    print(f"不可达样本数: {len(df) - len(hop_counts)}")
    print(f"可达率: {len(hop_counts) / len(df) * 100:.2f}%")

    if len(hop_counts) > 0:
        print(f"\nHop Count分布:")
        hop_dist = hop_counts.value_counts().sort_index()
        for hop, count in hop_dist.items():
            pct = count / len(hop_counts) * 100
            print(f"  {int(hop)} hop: {count} ({pct:.2f}%)")

        print(f"\nHop Count统计量:")
        print(f"  平均: {hop_counts.mean():.2f}")
        print(f"  中位数: {hop_counts.median():.0f}")
        print(f"  标准差: {hop_counts.std():.2f}")
        print(f"  最小值: {hop_counts.min():.0f}")
        print(f"  最大值: {hop_counts.max():.0f}")

    print("\n" + "="*80)
    print("边特征统计")
    print("="*80)

    # 边存在性
    edge_exists_count = df['edge_exists'].sum()
    print(f"直接边存在: {edge_exists_count} ({edge_exists_count / len(df) * 100:.2f}%)")
    print(f"直接边不存在: {len(df) - edge_exists_count} ({(len(df) - edge_exists_count) / len(df) * 100:.2f}%)")

    # 对于存在的边，分析其特征
    existing_edges = df[df['edge_exists']]

    if len(existing_edges) > 0:
        print(f"\n直接边的权重统计:")
        print(f"  平均: {existing_edges['edge_weight'].mean():.2f}")
        print(f"  中位数: {existing_edges['edge_weight'].median():.0f}")
        print(f"  标准差: {existing_edges['edge_weight'].std():.2f}")
        print(f"  最小值: {existing_edges['edge_weight'].min():.0f}")
        print(f"  最大值: {existing_edges['edge_weight'].max():.0f}")

        print(f"\n全局排序百分比:")
        percentiles = existing_edges['global_percentile'].dropna()
        print(f"  平均: {percentiles.mean():.2f}%")
        print(f"  中位数: {percentiles.median():.2f}%")
        print(f"  Top 10%: {(percentiles <= 10).sum()} ({(percentiles <= 10).sum() / len(percentiles) * 100:.2f}%)")
        print(f"  Top 25%: {(percentiles <= 25).sum()} ({(percentiles <= 25).sum() / len(percentiles) * 100:.2f}%)")
        print(f"  Top 50%: {(percentiles <= 50).sum()} ({(percentiles <= 50).sum() / len(percentiles) * 100:.2f}%)")

        print(f"\n从源节点出发的转移中的排序:")
        source_ranks = existing_edges['source_rank'].dropna()
        print(f"  平均排序: {source_ranks.mean():.2f}")
        print(f"  中位数排序: {source_ranks.median():.0f}")
        print(f"  第1选择: {(source_ranks == 1).sum()} ({(source_ranks == 1).sum() / len(source_ranks) * 100:.2f}%)")
        print(f"  前3选择: {(source_ranks <= 3).sum()} ({(source_ranks <= 3).sum() / len(source_ranks) * 100:.2f}%)")
        print(f"  前5选择: {(source_ranks <= 5).sum()} ({(source_ranks <= 5).sum() / len(source_ranks) * 100:.2f}%)")

        print(f"\n目标节点度数统计:")
        print(f"  平均入度: {existing_edges['target_in_degree'].mean():.2f}")
        print(f"  平均出度: {existing_edges['target_out_degree'].mean():.2f}")

    print("\n" + "="*80)
    print("POI类别统计")
    print("="*80)

    print(f"\n最常见的源POI类别（Top 10）:")
    current_cat_dist = df['current_poi_category'].value_counts().head(10)
    for cat, count in current_cat_dist.items():
        pct = count / len(df) * 100
        print(f"  {cat}: {count} ({pct:.2f}%)")

    print(f"\n最常见的目标POI类别（Top 10）:")
    target_cat_dist = df['target_poi_category'].value_counts().head(10)
    for cat, count in target_cat_dist.items():
        pct = count / len(df) * 100
        print(f"  {cat}: {count} ({pct:.2f}%)")


def save_results(results, output_dir: str):
    """保存分析结果"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存详细结果
    df = pd.DataFrame(results)
    csv_file = output_path / 'last_transition_analysis.csv'
    df.to_csv(csv_file, index=False)
    print(f"\n详细结果已保存至: {csv_file}")

    # 保存汇总统计
    summary = {
        'total_samples': len(df),
        'reachable_samples': int(df['shortest_path_hops'].notna().sum()),
        'direct_edge_exists': int(df['edge_exists'].sum()),
        'hop_distribution': df['shortest_path_hops'].value_counts().to_dict(),
    }

    if df['edge_exists'].any():
        existing_edges = df[df['edge_exists']]
        summary.update({
            'avg_edge_weight': float(existing_edges['edge_weight'].mean()),
            'median_edge_weight': float(existing_edges['edge_weight'].median()),
            'avg_global_percentile': float(existing_edges['global_percentile'].mean()),
            'avg_source_rank': float(existing_edges['source_rank'].mean()),
        })

    summary_file = output_path / 'last_transition_summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=int)
    print(f"汇总统计已保存至: {summary_file}")


def main():
    # 路径配置
    base_dir = Path(__file__).parent.parent
    test_file = base_dir / 'data' / 'nyc_test_converted.jsonl'
    graph_file = base_dir / 'database' / 'trajectory_graph.gpickle'
    output_dir = base_dir / 'analysis_results'

    print("最后转移关系分析")
    print("="*80)
    print(f"测试文件: {test_file}")
    print(f"图文件: {graph_file}")
    print(f"输出目录: {output_dir}")

    # 加载数据
    print("\n正在加载数据...")
    test_data = load_test_data(test_file)
    print(f"已加载 {len(test_data)} 条测试轨迹")

    print("\n正在加载图...")
    graph = load_graph(graph_file)
    print(f"图统计: {graph.number_of_nodes()} 个节点, {graph.number_of_edges()} 条边")

    # 分析
    print("\n开始分析...")
    results = analyze_all_trajectories(test_data, graph)

    # 打印统计
    print_statistics(results)

    # 保存结果
    save_results(results, output_dir)

    print("\n分析完成!")


if __name__ == '__main__':
    main()