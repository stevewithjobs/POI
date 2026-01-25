#!/usr/bin/env python3
"""
构建用户轨迹图数据库

从 data/nyc_user_trajectories.jsonl 读取用户轨迹数据，
构建NetworkX图并保存到 database 目录。

图结构：
- 节点类型：
  - user: 用户节点 (属性: user_id, num_visits)
  - poi: POI节点 (属性: poi_id, category, lat, lon)
- 边类型：
  - user->poi: VISITED边 (属性: visit_count, timestamps)
  - poi->poi: TRANSITION边 (属性: transition_count, user_ids)
"""

import json
import pickle
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import networkx as nx


def load_trajectories(filepath: str) -> list:
    """加载轨迹数据"""
    trajectories = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            trajectories.append(json.loads(line.strip()))
    return trajectories


def build_graph(trajectories: list) -> nx.MultiDiGraph:
    """
    构建图数据库

    使用MultiDiGraph支持多种边类型和多条边
    """
    G = nx.MultiDiGraph()

    # 统计信息
    poi_info = {}  # poi_id -> {category, lat, lon, visit_count}
    user_poi_visits = defaultdict(lambda: defaultdict(list))  # user_id -> poi_id -> [timestamps]
    poi_transitions = defaultdict(set)  # (poi_from, poi_to) -> user_ids

    print("正在解析轨迹数据...")
    for traj in trajectories:
        user_id = traj['user_id']
        visits = traj['visits']

        # 添加用户节点
        G.add_node(
            f"user_{user_id}",
            node_type='user',
            user_id=user_id,
            num_visits=traj['num_visits']
        )

        prev_poi_id = None
        for visit in visits:
            poi_id = visit['poi_id']

            # 收集POI信息
            if poi_id not in poi_info:
                poi_info[poi_id] = {
                    'category': visit['category'],
                    'lat': visit['lat'],
                    'lon': visit['lon'],
                    'visit_count': 0
                }
            poi_info[poi_id]['visit_count'] += 1

            # 记录用户访问
            user_poi_visits[user_id][poi_id].append(visit['timestamp'])

            # 记录转移
            if prev_poi_id is not None and prev_poi_id != poi_id:
                poi_transitions[(prev_poi_id, poi_id)].add(user_id)

            prev_poi_id = poi_id

    # 添加POI节点
    print(f"添加 {len(poi_info)} 个POI节点...")
    for poi_id, info in poi_info.items():
        G.add_node(
            f"poi_{poi_id}",
            node_type='poi',
            poi_id=poi_id,
            category=info['category'],
            lat=info['lat'],
            lon=info['lon'],
            total_visits=info['visit_count']
        )

    # 添加用户->POI的VISITED边
    print("添加VISITED边...")
    for user_id, poi_visits in user_poi_visits.items():
        for poi_id, timestamps in poi_visits.items():
            G.add_edge(
                f"user_{user_id}",
                f"poi_{poi_id}",
                edge_type='VISITED',
                visit_count=len(timestamps),
                first_visit=min(timestamps),
                last_visit=max(timestamps)
            )

    # 添加POI->POI的TRANSITION边
    print("添加TRANSITION边...")
    for (poi_from, poi_to), user_ids in poi_transitions.items():
        G.add_edge(
            f"poi_{poi_from}",
            f"poi_{poi_to}",
            edge_type='TRANSITION',
            transition_count=len(user_ids),
            user_ids=list(user_ids)
        )

    return G


def save_graph(G: nx.MultiDiGraph, output_dir: str):
    """保存图数据库"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存为pickle格式
    graph_file = output_path / 'trajectory_graph.gpickle'
    with open(graph_file, 'wb') as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"图数据库已保存至: {graph_file}")

    # 保存图统计信息
    stats = {
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'num_users': len([n for n in G.nodes() if G.nodes[n].get('node_type') == 'user']),
        'num_pois': len([n for n in G.nodes() if G.nodes[n].get('node_type') == 'poi']),
        'num_visited_edges': len([e for e in G.edges(data=True) if e[2].get('edge_type') == 'VISITED']),
        'num_transition_edges': len([e for e in G.edges(data=True) if e[2].get('edge_type') == 'TRANSITION']),
    }

    stats_file = output_path / 'graph_stats.json'
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"统计信息已保存至: {stats_file}")

    return stats


def print_graph_info(G: nx.MultiDiGraph, stats: dict):
    """打印图信息"""
    print("\n" + "="*50)
    print("图数据库构建完成")
    print("="*50)
    print(f"总节点数: {stats['num_nodes']}")
    print(f"  - 用户节点: {stats['num_users']}")
    print(f"  - POI节点: {stats['num_pois']}")
    print(f"总边数: {stats['num_edges']}")
    print(f"  - VISITED边: {stats['num_visited_edges']}")
    print(f"  - TRANSITION边: {stats['num_transition_edges']}")

    # POI类别统计
    categories = defaultdict(int)
    for node, data in G.nodes(data=True):
        if data.get('node_type') == 'poi':
            categories[data['category']] += 1

    print(f"\nPOI类别分布 (共{len(categories)}类):")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1])[:10]:
        print(f"  {cat}: {count}")
    if len(categories) > 10:
        print(f"  ... 及其他 {len(categories) - 10} 个类别")


def main():
    # 路径配置
    base_dir = Path(__file__).parent
    data_file = base_dir / 'data' / 'nyc_user_trajectories.jsonl'
    output_dir = base_dir / 'database'

    print(f"数据文件: {data_file}")
    print(f"输出目录: {output_dir}")

    # 加载数据
    print("\n正在加载轨迹数据...")
    trajectories = load_trajectories(data_file)
    print(f"已加载 {len(trajectories)} 个用户的轨迹数据")

    # 构建图
    print("\n正在构建图数据库...")
    G = build_graph(trajectories)

    # 保存图
    print("\n正在保存图数据库...")
    stats = save_graph(G, output_dir)

    # 打印信息
    print_graph_info(G, stats)

    print("\n构建完成!")


if __name__ == '__main__':
    main()