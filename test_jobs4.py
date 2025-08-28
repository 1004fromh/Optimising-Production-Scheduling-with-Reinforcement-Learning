import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dqn3_3 import (
    DynamicJobShopEnv,
    DQNAgent,
    train,
    save_and_plot_schedule,
    load_dynamic_job_data,
)

# ===== Config =====
job_sizes = [70]
runs_per_size = 10
episodes = 1000
data_dir = "dyna_data"
out_root = "benchmark_resultsfin70/"

os.makedirs(out_root, exist_ok=True)

# 全局收集
all_makespans_by_size = {}            # {job_size: [10 makespans]}
reward_means_by_size = {}             # {job_size: np.array(mean_rewards_per_episode)}
reward_stds_by_size = {}              # {job_size: np.array(std_rewards_per_episode)}

for job_size in job_sizes:
    print(f"\n=== Evaluating {job_size} jobs ({runs_per_size} runs) ===")

    reward_curves_all_runs = []   # list of list
    makespans_all_runs = []
    urgent_ratios_all_runs = []
    run_meta = []

    best_makespan = float("inf")
    best_log = None
    best_last_arrival = None

    for run in range(runs_per_size):
        print(f"▶ Run {run + 1}/{runs_per_size} for job={job_size}")
        csv_path = os.path.join(data_dir, f"dyna_data_{job_size}_set{run}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing dataset: {csv_path}")

        job_data, urgent_flags, arrival_times, num_machines = load_dynamic_job_data(csv_path)

        env = DynamicJobShopEnv(job_data, urgent_flags, arrival_times, num_machines)
        agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)

        rewards, makespans_ep, urgent_rates_ep = train(env, agent, episodes=episodes)
        reward_curves_all_runs.append(list(rewards))

        makespan = max(env.job_end_time)
        urgent_done = sum(
            env.urgent_flags[i]
            for i in range(env.num_jobs)
            if env.job_indices[i] >= len(env.job_data[i])
        )
        urgent_ratio = urgent_done / (sum(env.urgent_flags) + 1e-6)

        makespans_all_runs.append(makespan)
        urgent_ratios_all_runs.append(urgent_ratio)
        run_meta.append({
            "run": run + 1,
            "data_file": csv_path,
            "last_arrival": max(arrival_times),
            "final_makespan": makespan,
            "final_urgent_ratio": urgent_ratio
        })

        if makespan < best_makespan:
            best_makespan = makespan
            best_log = env.schedule_log
            best_last_arrival = max(arrival_times)

    # ---- 本尺寸统计：对 reward 做对齐后求均值/标准差 ----
    # 允许防御：若有极端情况某些 run 少于 episodes，就以最短长度对齐
    min_len = min(len(r) for r in reward_curves_all_runs)
    rewards_mat = np.array([r[:min_len] for r in reward_curves_all_runs], dtype=float)
    reward_mean = rewards_mat.mean(axis=0)
    reward_std = rewards_mat.std(axis=0)

    reward_means_by_size[job_size] = reward_mean
    reward_stds_by_size[job_size] = reward_std
    all_makespans_by_size[job_size] = makespans_all_runs

    # ---- 输出目录 ----
    out_dir = os.path.join(out_root, f"jobs_{job_size}")
    os.makedirs(out_dir, exist_ok=True)

    # 1) 最佳 run 甘特图
    if best_log is not None:
        save_and_plot_schedule(
            best_log,
            output_dir=out_dir,
            save_csv=True,
            save_fig=True,
            last_arrival_time=best_last_arrival
        )

    # 2) 10 次 reward 曲线
    figA = plt.figure(figsize=(10, 6))
    for idx, rewards in enumerate(reward_curves_all_runs, start=1):
        plt.plot(rewards[:min_len], label=f"Run {idx}")
    plt.title(f"Reward Curves (Job Size = {job_size}, {runs_per_size} Runs)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reward_curves.png"), dpi=300)
    plt.close(figA)

    # 2.1) 本尺寸 Reward 均值(+/-1 std) 图
    figA2 = plt.figure(figsize=(10, 6))
    x = np.arange(min_len)
    plt.plot(x, reward_mean, label="Mean Reward")
    # 阴影标准差：默认颜色，无需指定
    plt.fill_between(x, reward_mean - reward_std, reward_mean + reward_std, alpha=0.2)
    plt.title(f"Mean Reward ±1σ (Job Size = {job_size})")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reward_mean_std.png"), dpi=300)
    plt.close(figA2)

    # 3) 每次 run 的 makespan 柱状图
    figB = plt.figure(figsize=(10, 6))
    plt.bar(range(1, runs_per_size + 1), makespans_all_runs)
    plt.title(f"Makespan per Run (Job Size = {job_size})")
    plt.xlabel("Run")
    plt.ylabel("Makespan")
    plt.xticks(range(1, runs_per_size + 1))
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "makespan_runs.png"), dpi=300)
    plt.close(figB)

    # 4) 单尺寸箱型图
    figC = plt.figure(figsize=(6, 6))
    plt.boxplot(makespans_all_runs, vert=True, labels=[f"Jobs {job_size}"])
    plt.title("Makespan Distribution")
    plt.ylabel("Makespan")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "makespan_boxplot.png"), dpi=300)
    plt.close(figC)

    # 5) 保存 CSV + JSON
    summary_df = pd.DataFrame({
        "run": list(range(1, runs_per_size + 1)),
        "makespan": makespans_all_runs,
        "urgent_ratio": urgent_ratios_all_runs
    })
    summary_df.to_csv(os.path.join(out_dir, "summary_runs.csv"), index=False)

    # 本尺寸 reward 均值/标准差 CSV
    reward_df = pd.DataFrame({
        "episode": np.arange(min_len),
        "reward_mean": reward_mean,
        "reward_std": reward_std
    })
    reward_df.to_csv(os.path.join(out_dir, "reward_mean_std.csv"), index=False)

    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

# === 全局对比 1：不同 job_size 的 makespan 箱型图 ===
figD = plt.figure(figsize=(10, 6))
plt.boxplot([all_makespans_by_size[size] for size in job_sizes],
            vert=True,
            labels=[f"Jobs {s}" for s in job_sizes])
plt.title("Makespan Distribution Across Job Sizes")
plt.ylabel("Makespan")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(out_root, "makespan_boxplot_all_sizes.png"), dpi=300)
plt.close(figD)

# === 全局对比 2：不同 job_size 的 reward 平均曲线（按各自 min_len 对齐）
# 先用每个 job_size 自己的长度；为了能同图对比，使用所有尺寸的最小 min_len
global_min_len = min(len(reward_means_by_size[s]) for s in job_sizes)
figE = plt.figure(figsize=(10, 6))
for s in job_sizes:
    mean_curve = reward_means_by_size[s][:global_min_len]
    plt.plot(np.arange(global_min_len), mean_curve, label=f"Jobs {s}")
plt.title("Mean Reward Curves Across Job Sizes")
plt.xlabel("Episode")
plt.ylabel("Mean Reward")
plt.grid(True)
plt.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(out_root, "reward_mean_curves_all_sizes.png"), dpi=300)
plt.close(figE)

# 可选：导出全局 reward 均值/标准差 CSV（截到 global_min_len，便于横向对比）
all_mean_df = pd.DataFrame({"episode": np.arange(global_min_len)})
for s in job_sizes:
    all_mean_df[f"jobs_{s}_mean"] = reward_means_by_size[s][:global_min_len]
    all_mean_df[f"jobs_{s}_std"]  = reward_stds_by_size[s][:global_min_len]
all_mean_df.to_csv(os.path.join(out_root, "reward_mean_std_all_sizes.csv"), index=False)

print("All job sizes finished. Results saved in", out_root)
print("  - makespan_boxplot_all_sizes.png")
print("  - reward_mean_curves_all_sizes.png")
print("  - reward_mean_std_all_sizes.csv")
