"""
将 nyc_test.jsonl (LLM对话格式) 转换为 evaluate.py 需要的格式

输入格式:
{"messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "At 2012-07-06 14:10:22, Friday, user 0 visit POI ID 28 (Neighborhood, 40.61740978,-73.95989862). ..."},
  {"role": "assistant", "content": "{\"next_poi_id\": 29}"}
]}

输出格式:
{"user_id": 0, "visits": [{"poi_id": 28, "timestamp": "2012-07-06 14:10:22", "category": "Neighborhood", "lat": 40.61740978, "lon": -73.95989862}, ...], "num_visits": 10, "ground_truth_next_poi": 29}
"""

import json
import re
from pathlib import Path


def parse_trajectory_text(text: str) -> tuple:
    """
    解析轨迹文本，返回 (user_id, visits列表)

    示例文本:
    "At 2012-07-06 14:10:22, Friday, user 0 visit POI ID 28 (Neighborhood, 40.61740978,-73.95989862)."
    """
    visits = []
    user_id = None

    # 匹配每个访问记录
    # 格式: At <timestamp>, <weekday>, user <id> visit POI ID <poi_id> (<category>, <lat>,<lon>).
    pattern = r'At (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}), \w+, user (\d+) visit POI ID (\d+) \(([^,]+), ([-\d.]+),([-\d.]+)\)'

    matches = re.findall(pattern, text)

    for match in matches:
        timestamp, uid, poi_id, category, lat, lon = match

        if user_id is None:
            user_id = int(uid)

        visits.append({
            'poi_id': int(poi_id),
            'timestamp': timestamp,
            'category': category,
            'lat': float(lat),
            'lon': float(lon)
        })

    return user_id, visits


def parse_ground_truth(assistant_content: str) -> int:
    """解析assistant回复中的ground truth POI ID"""
    try:
        data = json.loads(assistant_content)
        return data.get('next_poi_id')
    except:
        return None


def convert_test_file(input_path: str, output_path: str):
    """转换测试文件"""
    converted = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                messages = data.get('messages', [])

                # 找到user和assistant消息
                user_content = None
                assistant_content = None

                for msg in messages:
                    if msg['role'] == 'user':
                        user_content = msg['content']
                    elif msg['role'] == 'assistant':
                        assistant_content = msg['content']

                if not user_content or not assistant_content:
                    print(f"行 {line_num}: 缺少user或assistant消息，跳过")
                    continue

                # 解析轨迹
                user_id, visits = parse_trajectory_text(user_content)

                if user_id is None or not visits:
                    print(f"行 {line_num}: 无法解析轨迹，跳过")
                    continue

                # 解析ground truth
                ground_truth = parse_ground_truth(assistant_content)

                # 将ground truth作为最后一个visit添加（这样evaluate.py可以正常评测）
                if ground_truth is not None:
                    visits.append({
                        'poi_id': ground_truth,
                        'timestamp': '',  # 测试集不需要时间戳
                        'category': 'unknown',
                        'lat': 0.0,
                        'lon': 0.0
                    })

                converted.append({
                    'user_id': user_id,
                    'visits': visits,
                    'num_visits': len(visits)
                })

            except Exception as e:
                print(f"行 {line_num}: 解析错误 - {e}")
                continue

    # 保存转换后的文件
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n转换完成!")
    print(f"输入: {input_path}")
    print(f"输出: {output_path}")
    print(f"共转换 {len(converted)} 条记录")

    # 统计信息
    total_visits = sum(item['num_visits'] for item in converted)
    unique_users = len(set(item['user_id'] for item in converted))
    print(f"涉及 {unique_users} 个用户, 共 {total_visits} 个访问记录")


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent
    input_path = base_dir / "data" / "nyc_test.jsonl"
    output_path = base_dir / "data" / "nyc_test_converted.jsonl"

    convert_test_file(str(input_path), str(output_path))