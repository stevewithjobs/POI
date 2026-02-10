"""
并行批处理脚本：批次间并行，批次内串行

将用户分成多个批次，每个批次在独立进程中运行，避免多线程共享资源的问题。
最后合并所有批次的增量图。
"""

import pickle
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict
import networkx as nx

# 导入run_llm模块
from run_llm import run_workflow


def run_batch(batch_id: int, batch_users: List[int],
              graph_path: str, traj_path: str,
              max_rounds: int, top_k: int) -> tuple:
    """
    处理单个批次的用户

    Args:
        batch_id: 批次ID
        batch_users: 该批次的用户列表
        graph_path: 图文件路径
        traj_path: 轨迹文件路径
        max_rounds: 最大轮数
        top_k: Top-K

    Returns:
        (batch_id, incremental_graphs, stats)
    """
    start_time = time.time()
    print(f"\n{'='*60}")
    print(f"[Batch {batch_id}] 开始处理")
    print(f"  用户范围: {batch_users[0]} - {batch_users[-1]}")
    print(f"  用户数量: {len(batch_users)}")
    print(f"{'='*60}\n")

    try:
        # 每个批次独立运行工作流（批次内串行）
        incremental_graphs = run_workflow(
            graph_path=graph_path,
            traj_path=traj_path,
            target_users=batch_users,
            max_rounds=max_rounds,
            top_k=top_k,
            num_workers=1  # 批次内串行处理
        )

        # 统计信息
        total_nodes = sum(g.number_of_nodes() for g in incremental_graphs.values())
        total_edges = sum(g.number_of_edges() for g in incremental_graphs.values())
        elapsed = time.time() - start_time

        stats = {
            'batch_id': batch_id,
            'num_users': len(incremental_graphs),
            'total_nodes': total_nodes,
            'total_edges': total_edges,
            'elapsed_time': elapsed
        }

        print(f"\n{'='*60}")
        print(f"[Batch {batch_id}] ✅ 完成!")
        print(f"  处理用户数: {len(incremental_graphs)}")
        print(f"  总节点数: {total_nodes}")
        print(f"  总边数: {total_edges}")
        print(f"  耗时: {elapsed:.1f}秒")
        print(f"{'='*60}\n")

        return batch_id, incremental_graphs, stats

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"[Batch {batch_id}] ❌ 失败!")
        print(f"  错误: {e}")
        print(f"  耗时: {elapsed:.1f}秒")
        print(f"{'='*60}\n")
        raise


def save_batch_result(batch_id: int, incremental_graphs: Dict[int, nx.DiGraph],
                      output_dir: Path):
    """保存单个批次的结果（可选，用于容错）"""
    batch_file = output_dir / f"batch_{batch_id}.gpickle"
    with open(batch_file, 'wb') as f:
        pickle.dump(incremental_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Batch {batch_id}] 中间结果已保存: {batch_file}")


def main():
    """主函数"""
    print("="*80)
    print("并行批处理工作流 (批次间并行，批次内串行)")
    print("="*80)

    # ============================================================
    # 配置参数
    # ============================================================

    base_dir = Path(__file__).parent.parent
    graph_path = str(base_dir / "database" / "trajectory_graph.gpickle")
    traj_path = str(base_dir / "data" / "nyc_user_trajectories.jsonl")
    output_path = base_dir / "database" / "incremental_graphs.gpickle"

    # 用户配置
    all_users = list(range(1000))   # 要处理的所有用户
    batch_size =   1                # 每批用户数
    num_processes =  30               # 并行进程数（建议：CPU核心数的一半）

    # 训练配置
    max_rounds = 20
    top_k = 5

    # 是否保存中间结果（用于容错）
    save_intermediate = True
    intermediate_dir = base_dir / "database" / "batches"
    if save_intermediate:
        intermediate_dir.mkdir(exist_ok=True)

    print(f"\n配置信息:")
    print(f"  总用户数: {len(all_users)}")
    print(f"  批次大小: {batch_size}")
    print(f"  并行进程数: {num_processes}")
    print(f"  最大轮数: {max_rounds}")
    print(f"  Top-K: {top_k}")
    print(f"  保存中间结果: {save_intermediate}")

    # ============================================================
    # 分批
    # ============================================================

    batches = []
    for i in range(0, len(all_users), batch_size):
        batch_id = i // batch_size
        batch_users = all_users[i:i+batch_size]
        batches.append((batch_id, batch_users))

    print(f"\n批次信息:")
    print(f"  总批次数: {len(batches)}")
    print(f"  预计总耗时: ~{len(batches) / num_processes * 5:.1f} 分钟 (假设每批5分钟)")

    # ============================================================
    # 并行处理
    # ============================================================

    print(f"\n{'='*80}")
    print("开始并行处理...")
    print(f"{'='*80}\n")

    start_time = time.time()
    all_incremental_graphs = {}
    all_stats = []
    completed_batches = 0
    failed_batches = []

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        # 提交所有批次任务
        future_to_batch = {}
        for batch_id, batch_users in batches:
            future = executor.submit(
                run_batch,
                batch_id, batch_users,
                graph_path, traj_path,
                max_rounds, top_k
            )
            future_to_batch[future] = (batch_id, batch_users)

        # 收集结果（按完成顺序）
        for future in as_completed(future_to_batch):
            batch_id, batch_users = future_to_batch[future]

            try:
                batch_id_result, batch_graphs, stats = future.result()

                # 合并结果
                all_incremental_graphs.update(batch_graphs)
                all_stats.append(stats)
                completed_batches += 1

                # 保存中间结果（可选）
                if save_intermediate:
                    save_batch_result(batch_id_result, batch_graphs, intermediate_dir)

                # 进度显示
                progress = completed_batches / len(batches) * 100
                print(f"\n{'*'*80}")
                print(f"总进度: {completed_batches}/{len(batches)} ({progress:.1f}%)")
                print(f"已完成批次: {sorted([s['batch_id'] for s in all_stats])}")
                if failed_batches:
                    print(f"失败批次: {failed_batches}")
                print(f"{'*'*80}\n")

            except Exception as e:
                failed_batches.append(batch_id)
                print(f"\n⚠️  警告: Batch {batch_id} 处理失败: {e}")
                print(f"可以稍后单独重新处理该批次\n")

    total_elapsed = time.time() - start_time

    # ============================================================
    # 保存最终结果
    # ============================================================

    print(f"\n{'='*80}")
    print("保存结果...")
    print(f"{'='*80}\n")

    with open(output_path, 'wb') as f:
        pickle.dump(all_incremental_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ============================================================
    # 统计汇总
    # ============================================================

    total_nodes = sum(g.number_of_nodes() for g in all_incremental_graphs.values())
    total_edges = sum(g.number_of_edges() for g in all_incremental_graphs.values())

    print(f"\n{'='*80}")
    print("✅ 全部完成!")
    print(f"{'='*80}")
    print(f"\n结果统计:")
    print(f"  成功批次: {completed_batches}/{len(batches)}")
    print(f"  失败批次: {len(failed_batches)}")
    if failed_batches:
        print(f"    失败ID: {failed_batches}")
    print(f"  处理用户数: {len(all_incremental_graphs)}")
    print(f"  总节点数: {total_nodes}")
    print(f"  总边数: {total_edges}")
    print(f"  总耗时: {total_elapsed/60:.1f} 分钟")
    print(f"  平均每批: {total_elapsed/len(batches):.1f} 秒")

    if all_stats:
        avg_nodes = sum(s['total_nodes'] for s in all_stats) / len(all_stats)
        avg_edges = sum(s['total_edges'] for s in all_stats) / len(all_stats)
        print(f"\n平均每批:")
        print(f"  节点数: {avg_nodes:.0f}")
        print(f"  边数: {avg_edges:.0f}")
        print(f"  耗时: {sum(s['elapsed_time'] for s in all_stats) / len(all_stats):.1f} 秒")

    print(f"\n保存位置:")
    print(f"  增量图: {output_path}")
    if save_intermediate:
        print(f"  中间结果: {intermediate_dir}/")

    print(f"\n{'='*80}\n")

    # 如果有失败的批次，给出重新运行建议
    if failed_batches:
        print("\n⚠️  提示: 可以单独重新运行失败的批次:")
        for bid in failed_batches:
            start_idx = bid * batch_size
            end_idx = min(start_idx + batch_size, len(all_users))
            print(f"  python -c \"from run_llm_parallel import run_batch; run_batch({bid}, list(range({start_idx}, {end_idx})), '{graph_path}', '{traj_path}', {max_rounds}, {top_k})\"")


if __name__ == "__main__":
    main()