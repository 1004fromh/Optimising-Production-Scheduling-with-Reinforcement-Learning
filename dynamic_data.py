import random
import pandas as pd
import numpy as np
import os

# ==== 参数设定 ====
#T_max = 1000                      # 时间范围
jobs = [20, 30, 40, 50, 60, 70]           # 作业数量列表
num_sets = 10                      # 每个作业数量生成几组数据
urgent_ratio = 0.2                # 紧急任务比例
num_machines = 5                  # 机器总数

os.makedirs("dyna_data", exist_ok=True)

for num_jobs in jobs:
    T_max = int(num_jobs * 20)  # 每个 job 占据平均 20 个时间单位空间
    for i in range(num_sets):
        # 设置随机种子（也可以使用 i 或 time-based seed）
        np.random.seed()
        random.seed()

        # ==== 到达时间 ====
        arrival_times = np.random.randint(0, T_max, size=num_jobs)

        # ==== 紧急任务标记 ====
        is_urgent = np.zeros(num_jobs, dtype=int)
        urgent_indices = np.random.choice(num_jobs, size=int(urgent_ratio * num_jobs), replace=False)
        is_urgent[urgent_indices] = 1

        # ==== 不可重入操作序列 ====
        job_ops = []
        for _ in range(num_jobs):
            num_ops = random.randint(3, min(5, num_machines))  # 保证 num_ops <= num_machines
            machines = random.sample(range(num_machines), k=num_ops)
            ops = [(m, int(np.clip(np.random.normal(50, 15), 10, 90))) for m in machines]
            job_ops.append(ops)

        # ==== 构建 DataFrame ====
        rows = []
        for job_id, (arr_time, urgent, ops) in enumerate(zip(arrival_times, is_urgent, job_ops)):
            for op_id, (machine_id, proc_time) in enumerate(ops):
                rows.append({
                    "job_id": job_id,
                    "op_id": op_id,
                    "machine_id": machine_id,
                    "processing_time": proc_time,
                    "arrival_time": arr_time,
                    "is_urgent": urgent
                })

        df = pd.DataFrame(rows)
        output_path = f"dyna_data/dyna_data_{num_jobs}_set{i}.csv"
        df.to_csv(output_path, index=False)
        print(f"✅ 生成：{output_path}")
