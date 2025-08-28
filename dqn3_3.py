import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import random
import math
from collections import deque
import gym
from gym import spaces
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

# === 环境类 ===
class DynamicJobShopEnv(gym.Env):
    def __init__(self, job_data, urgent_flags, arrival_times, num_machines):
        self.job_data = job_data
        self.urgent_flags = urgent_flags
        self.arrival_times = arrival_times
        self.num_jobs = len(job_data)
        self.prev_completed = np.zeros(self.num_jobs, dtype=bool)  # 标记每个job是否已计过超时罚
        self.num_machines = num_machines
        self.max_arrival = max(arrival_times)
        self.urgent_deadlines = [a + 800 for a in arrival_times]
        self.breakdown_prob = 0.01
        # self.temperature = 0.5  # 可调节：越小越贪婪，越大越均匀（推荐初始值 0.5 ~ 1.0）
        self.repair_time_range = (10, 30)
        self.action_space = spaces.Discrete(self.num_jobs)
        self.observation_space = spaces.Box(low=0, high=1,
            shape=(self.num_jobs * 6 + self.num_machines * 3 + 2,), dtype=np.float32)
        self.schedule_log = []  # ⬅️ 初始化调度日志
        self.reset()

    def reset(self):
        # === 新增：清理所有可能跨 run 残留的变量 ===
        self.prev_completed = np.zeros(self.num_jobs, dtype=bool)  # 标记每个job是否已计过超时罚
        self.prev_makespan = 0
        self.prev_reward = 0.0
        self.prev_overtime = np.zeros(self.num_jobs, dtype=float)
        self.reward_history = []  # 清空历史奖励
        self.best_makespan = float("inf")  # 避免跨 run 影响
        self.best_schedule = None
        self.time = 0
        self.prev_total_overtime = 0.0  # 上一步所有急件的总超时
        self.prev_busy_time_sum = 0.0  # 上一步所有机器累计忙时总和
        self.job_indices = [0] * self.num_jobs
        self.job_end_time = [0] * self.num_jobs
        self.machine_end_time = [0] * self.num_machines
        self.total_machine_time = [0] * self.num_machines
        self.machine_broken_until = [0] * self.num_machines
        self.prev_makespan = 0
        self.prev_reward = 0
        self.done = False
        self.schedule_log = []
        # === NEW: 归一化与时间/去重基准 ===
        self.total_work = sum(d for job in self.job_data for _, d in job)
        self.lb_makespan = max(1.0, self.total_work / max(1, self.num_machines))  # 经典下界：Σp / m
        self.prev_time = 0  # 用于计算 delta_t 的基准
        if not hasattr(self, "_completed_once"):
            self._completed_once = [False] * self.num_jobs  # 只在首次完工时计一次迟到罚
        self.prev_completed_ops = 0
        self.prev_ontime_urgent = 0
        self.prev_total_overtime = 0.0
        self.prev_total_machine_time = 0.0
        self.prev_time = 0
        self.prev_decay = np.zeros(self.num_jobs, dtype=float)
        self.prev_overtime = np.zeros(self.num_jobs, dtype=float)
        self._prev_ontime_urgent = 0  # 上一步按时完成的急件数
        self._prev_overdue_urgent = 0  # 上一步已逾期的急件数（含已完成迟到或未完成已过期）
        if not hasattr(self, "_completed_once"):
            self._completed_once = [False] * self.num_jobs
        if not hasattr(self, "global_best_makespan"):
            self.global_best_makespan = float("inf")
        self.total_work = sum(d for job in self.job_data for _, d in job)
        self.lb_makespan = max(1.0, self.total_work / max(1, self.num_machines))
        # return self._get_state()
        return self._get_state(), {"mask": self._get_action_mask()}

    def _get_state(self):
        job_ops = np.array(self.job_indices) / self.num_machines
        job_urgent = np.array(self.urgent_flags, dtype=np.float32)
        job_arrival = np.array(self.arrival_times) / (self.max_arrival + 1)
        remaining_times = [sum(d for _, d in self.job_data[j][self.job_indices[j]:]) for j in range(self.num_jobs)]
        max_remain = max(remaining_times) if max(remaining_times) > 0 else 1
        job_remaining = np.array(remaining_times) / max_remain
        # max_remain = max(remaining_times) if remaining_times else 1
        # job_remaining = np.array(remaining_times) / max_remain
        job_urgency = np.array([
            max(0, (self.urgent_deadlines[j] - self.time) / 200)
            if self.urgent_flags[j] and self.job_indices[j] < len(self.job_data[j]) else 0
            for j in range(self.num_jobs)
        ])
        job_finish_time = []
        for j in range(self.num_jobs):
            if self.job_indices[j] < len(self.job_data[j]):
                est = max(self.time, self.job_end_time[j])
                for m, d in self.job_data[j][self.job_indices[j]:]:
                    est = max(est, self.machine_end_time[m]) + d
                job_finish_time.append(est)
            else:
                job_finish_time.append(self.job_end_time[j])
        job_finish_norm = np.array(job_finish_time) / (max(job_finish_time) + 1)
        util = np.array([t / (self.time + 1) for t in self.total_machine_time])
        broken = np.array([1.0 if self.time < t else 0.0 for t in self.machine_broken_until])
        queue = [0] * self.num_machines
        for j in range(self.num_jobs):
            if self.job_indices[j] < len(self.job_data[j]) and self.time >= self.arrival_times[j]:
                m, _ = self.job_data[j][self.job_indices[j]]
                queue[m] += 1
        max_q = max(queue) if max(queue) > 0 else 1
        queue = np.array(queue) / max_q
        time_feat = np.array([self.time / 500, np.clip(self.prev_reward, -1, 1)])
        return np.concatenate([job_ops, job_urgent, job_arrival, job_remaining, job_urgency,
                               job_finish_norm, util, broken, queue, time_feat]).astype(np.float32)

    def get_available_jobs(self):
        available = []
        for j in range(self.num_jobs):
            if self.job_indices[j] >= len(self.job_data[j]):
                continue  # 作业已完成
            if self.time < self.arrival_times[j]:
                continue  # 作业尚未到达
            m, _ = self.job_data[j][self.job_indices[j]]
            if self.time < self.machine_end_time[m] or self.time < self.machine_broken_until[m]:
                continue  # 所需机器忙或故障
            available.append(j)
        return available

    def _get_action_mask(self):
        mask = np.zeros(self.num_jobs, dtype=np.float32)
        for j in self.get_available_jobs():
            mask[j] = 1.0
        # === NEW: 急件硬优先 ===
        # 如果存在“已就绪”的急件（mask[j]==1 且 urgent_flags[j]==True），只允许这些动作
        urgent_ready = [
            j for j in range(self.num_jobs)
            if mask[j] == 1 and self.urgent_flags[j]
        ]
        if len(urgent_ready) > 0:
            # 屏蔽所有非急件动作
            for j in range(self.num_jobs):
                if j not in urgent_ready:
                    mask[j] = 0
            return mask  # 直接返回，确保策略只能选急件
        return mask

    def _slack_of_job(self, j, finish_t=None):
        """
        估算作业 j 相对截止的剩余“余量”
        slack = deadline - 预计完工时间
        finish_t: 若传入，表示本步当前工序完成时间；否则用 self.job_end_time[j]
        预计完工时间 = 当前工序结束 + 余下工序加工时间之和（不含未来等待时间，乐观估计）
        """
        # 非急件返回 +inf，表示不限制
        if not self.urgent_flags[j]:
            return float("inf")

        # 当前这道工序的完成时刻
        if finish_t is None:
            finish_t = self.job_end_time[j]

        # 注意：在 step() 中，若该作业本步刚被安排了一个工序，通常已经做过 self.job_indices[j] += 1
        # 因此“余下工序”应从当前索引开始
        remain_ops = self.job_data[j][self.job_indices[j]:]
        remain_time = sum(d for _, d in remain_ops)

        expected_completion = finish_t + remain_time
        return self.urgent_deadlines[j] - expected_completion

    def compute_reward(self, scheduled_jobs):
        # === 权重设置 ===
        alpha_makespan = 1.2  # 降低 makespan 权重，优先 urgent
        beta_urgency = 3.0  # 提高 urgent 权重（原本是 3.0）
        gamma_utilization = 1.5
        # === NEW: 轻量稳态项系数（尽量小，不篡改原项主导）===
        c_time = 0.010  # 每推进 1 个时间单位的小惩罚（对齐“别拖延”）
        k_late_step = 2.0  # 作业完工当步的逾期惩罚强度（归一化后）
        w_ms_norm = 10.0  # 终局的 makespan 归一化惩罚权重（小幅度，和你原终局项并存）
        w_urgent_ratio = 12.0  # 终局按时急件比例的额外小奖励（与原有终局急件项并存）
        terminal_bonus = 6.0
        overtime_penalty = 0.025  # 减半惩罚

        reward = 0.0

        # === Makespan 奖励 ===
        makespan = max(self.job_end_time)
        # === NEW: 时间推进惩罚（让拖延始终有代价）===
        delta_t = max(0, self.time - getattr(self, "prev_time", 0))
        reward -= c_time * delta_t
        if self.prev_makespan:
            delta = (self.prev_makespan - makespan) / (self.prev_makespan + 1e-6)
            makespan_score = max(0.0, delta)
        else:
            makespan_score = 0.0
        self.prev_makespan = makespan
        reward += alpha_makespan * makespan_score

        # === Urgency 奖励（指数衰减）===
        for i in scheduled_jobs:
            if self.urgent_flags[i]:
                arrival = self.arrival_times[i]
                delay = max(0, self.time - arrival)
                decay = np.exp(-0.05 * delay)
                reward += beta_urgency * decay

        # === 利用率奖励 ===
        utilization = sum(self.total_machine_time) / ((self.time + 1e-6) * self.num_machines)
        reward += gamma_utilization * utilization

        # === Terminal 奖励 ===
        if self.done:
            urgent_completed = sum(
                self.urgent_flags[i]
                for i in range(self.num_jobs)
                if self.job_indices[i] >= len(self.job_data[i]) and self.job_end_time[i] <= self.urgent_deadlines[i]
            )
            urgent_total = sum(self.urgent_flags)
            urgent_ratio = urgent_completed / (urgent_total + 1e-6)
            reward += terminal_bonus * urgent_ratio
            # 强化makespan的终局惩罚，与终局奖励叠加
            reward -= w_ms_norm * (makespan / self.lb_makespan)
            # Makespan 改进奖励
            if not hasattr(self, "best_makespan"):
                self.best_makespan = float("inf")

            if makespan < self.best_makespan:
                reward += 2.0
                self.best_makespan = makespan
            else:
                reward -= 1.5  # 降低惩罚力度


        # # === 超时惩罚（按超时程度）===
        # for i in range(self.num_jobs):
        #     if self.urgent_flags[i] and self.job_indices[i] >= len(self.job_data[i]):
        #         if self.job_end_time[i] > self.urgent_deadlines[i]:
        #             overtime = self.job_end_time[i] - self.urgent_deadlines[i]
        #             reward -= overtime_penalty * overtime
        # === 超时惩罚（只在“完成当步”扣一次）===
        if not hasattr(self, "prev_completed") or len(self.prev_completed) != self.num_jobs:
            self.prev_completed = np.zeros(self.num_jobs, dtype=bool)

        new_penalty = 0.0
        for i in range(self.num_jobs):
            # 急件 & 已全部完成
            if self.urgent_flags[i] and self.job_indices[i] >= len(self.job_data[i]):
                # 之前没记过罚 => 刚完成这一步
                if not self.prev_completed[i]:
                    overtime = max(0, self.job_end_time[i] - self.urgent_deadlines[i])
                    if overtime > 0:
                        new_penalty += overtime_penalty * overtime
                    self.prev_completed[i] = True  # 以后不再重复扣
        reward -= new_penalty

        # === 平滑奖励（历史融合）===
        if not hasattr(self, 'reward_history'):
            self.reward_history = []
        self.reward_history.append(reward)
        if len(self.reward_history) > 20:  # 增加平滑窗口大小
            avg_recent = np.mean(self.reward_history[-20:])
            reward = 0.5 * reward + 0.5 * avg_recent  # 增加历史奖励的权重
        # # === 平滑奖励（历史融合）===
        # if not hasattr(self, 'reward_history'):
        #     self.reward_history = []
        # self.reward_history.append(reward)
        # if len(self.reward_history) > 10:
        #     avg_recent = np.mean(self.reward_history[-10:])
        #     reward = 0.7 * reward + 0.3 * avg_recent

        # === NEW: 对本步新完成的急件，如逾期则小幅归一化惩罚（只扣一次）===
        for j in range(self.num_jobs):
            if (self.job_indices[j] >= len(self.job_data[j])) and (not self._completed_once[j]):
                self._completed_once[j] = True
                if self.urgent_flags[j]:
                    lateness = max(0.0, self.job_end_time[j] - self.urgent_deadlines[j])
                    if lateness > 0:
                        # 归一化，避免实例间尺度差异引起的发散
                        reward -= k_late_step * (lateness / self.lb_makespan)

        # === Slack-aware 微调：兼容 scheduled_jobs 为 int 或元组的两种格式 ===
        for item in scheduled_jobs:
            # 兼容两种结构：int（job id）或 (job, machine, start, end)
            if isinstance(item, (tuple, list)) and len(item) >= 4:
                j = item[0]
                finish_t = item[3]
            else:
                j = int(item)
                # 在 step() 里已经把该作业本步安排完，并更新了 job_end_time
                finish_t = self.job_end_time[j]

            if self.urgent_flags[j]:
                # 注意：在 step() 中已经 self.job_indices[j] += 1
                # 因此“剩余工序”应从当前索引开始
                remain_ops = self.job_data[j][self.job_indices[j]:]
                remain_time = sum(d for _, d in remain_ops)

                expected_completion = finish_t + remain_time
                slack = self.urgent_deadlines[j] - expected_completion  # >0 有余量，<0 注定迟到
                slack_norm = slack / max(1.0, getattr(self, "lb_makespan", 1.0))

                # 临界窗口：越靠近 deadline 且仍可按时完成 → 给小奖励；若已注定迟到 → 小惩罚
                if 0 < slack_norm < 0.05:
                    reward += 0.8
                elif slack_norm < 0:
                    reward -= 0.8

        # === 强制基准奖励：保证 urgent 完成率最低底线 ===
        if self.done:
            # === NEW: 终局因急件注定迟到而触发的重罚（与原终局项并存）===
            if getattr(self, "_urgent_broken", False):
                # 你原来是 -50，如要 100% 完成，建议更强：-100 或 -150
                reward -= 100.0
            urgent_total = sum(self.urgent_flags)
            urgent_ontime = sum(
                self.urgent_flags[i] and self.job_end_time[i] <= self.urgent_deadlines[i]
                for i in range(self.num_jobs)
            )
            urgent_late = urgent_total - urgent_ontime

            if urgent_total > 0:
                urgent_ratio = urgent_ontime / urgent_total
                reward += 40.0 * urgent_ratio  # 更强正向奖励
                reward -= 10.0 * (urgent_late / urgent_total)  # 惩罚减轻

                # ✅ 打印监控
                print(
                    f"[REWARD] makespan={makespan}, urgent_done={urgent_ontime}/{urgent_total}, urgent_ratio={urgent_ratio:.2f}, reward={reward:.2f}")
            # === NEW: 终局的轻量归一化项（与原终局项并存）===
            # 1) 按时急件比例的小额奖励（和你原来的终局急件奖励可共同存在）
            urgent_total = int(sum(self.urgent_flags))
            if urgent_total > 0:
                urgent_ontime = int(sum(
                    self.urgent_flags[i] and self.job_end_time[i] <= self.urgent_deadlines[i]
                    for i in range(self.num_jobs)
                ))
                urgent_ratio = urgent_ontime / (urgent_total + 1e-6)
                reward += w_urgent_ratio * urgent_ratio  # 小幅加成

            # 2) makespan 的归一化惩罚（不替换你已有的终局惩罚，只是小幅增强可学信号）
            #reward -= w_ms_norm * (makespan / self.lb_makespan)
            # === NEW: 终局“刷新全局最佳 makespan”微奖励（与原终局项并存）===
            if makespan < self.global_best_makespan:
                reward += 2.0  # best_improve_bonus，小即可，防止盖过你原有权重
                self.global_best_makespan = makespan

        self.prev_reward = reward
        # === NEW: 维护时间基准 ===
        self.prev_time = self.time
        return reward

    def step(self, action):
        available_jobs = self.get_available_jobs()
        if action not in available_jobs:
            return self._get_state(), -10.0, self.done, {"mask": self._get_action_mask()}

        j = action
        if self.job_indices[j] >= len(self.job_data[j]) or self.time < self.arrival_times[j]:
            return self._get_state(), -10.0, self.done, {}

        m, dur = self.job_data[j][self.job_indices[j]]
        if self.time < self.machine_broken_until[m] or self.time < self.machine_end_time[m]:
            return self._get_state(), -5.0, self.done, {}

        scheduled_jobs = []

        # === Schedule selected job ===
        start = self.time
        end = start + dur
        self.job_indices[j] += 1
        self.machine_end_time[m] = end
        self.job_end_time[j] = end
        self.total_machine_time[m] += dur
        self.schedule_log.append({
            "job": j, "op": self.job_indices[j] - 1, "machine": m,
            "start": start, "end": end, "urgent": self.urgent_flags[j]
        })
        if random.random() < self.breakdown_prob:
            self.machine_broken_until[m] = end + random.randint(*self.repair_time_range)
        scheduled_jobs.append(j)

        # === Parallel scheduling ===
        for k in range(self.num_jobs):
            if k == j or self.job_indices[k] >= len(self.job_data[k]) or self.time < self.arrival_times[k]:
                continue
            m2, dur2 = self.job_data[k][self.job_indices[k]]
            if self.time >= self.machine_end_time[m2] and self.time >= self.machine_broken_until[m2]:
                end2 = self.time + dur2
                self.job_indices[k] += 1
                self.machine_end_time[m2] = end2
                self.job_end_time[k] = end2
                self.total_machine_time[m2] += dur2
                self.schedule_log.append({
                    "job": k, "op": self.job_indices[k] - 1, "machine": m2,
                    "start": self.time, "end": end2, "urgent": self.urgent_flags[k]
                })
                if random.random() < self.breakdown_prob:
                    self.machine_broken_until[m2] = end2 + random.randint(*self.repair_time_range)
                scheduled_jobs.append(k)

        # Advance time
        self.time = min([t for t in self.machine_end_time if t > self.time], default=self.time + 1)

        self.done = all(self.job_indices[i] >= len(self.job_data[i]) for i in range(self.num_jobs))

        # === NEW: 若存在“已无法按时完成”的急件，立即结束并记重罚 ===
        lb = max(1.0, getattr(self, "lb_makespan", 1.0))
        hopeless = [
            j for j in range(self.num_jobs)
            if self.urgent_flags[j] and (self.job_indices[j] < len(self.job_data[j]))
               and (self._slack_of_job(j) < 0)  # 注定迟到
        ]
        urgent_slacks = [
            self._slack_of_job(j)
            for j in range(self.num_jobs)
            if self.urgent_flags[j] and (self.job_indices[j] < len(self.job_data[j]))
        ]
        if urgent_slacks and all(s < -20 for s in urgent_slacks):  # 给20裕量
            self.done = True
            self._urgent_broken = True
        else:
            self._urgent_broken = False

        reward = self.compute_reward(scheduled_jobs)

        return self._get_state(), reward, self.done, {
            "urgent_completed": sum(self.urgent_flags[i]
                                        for i in range(self.num_jobs)
                                        if self.job_indices[i] >= len(self.job_data[i]) and self.job_end_time[i] <= self.urgent_deadlines[i]),
            "mask": self._get_action_mask()
        }


#TODO 评估也可以看在一个时间有没有全部机器都没在工作，那是一个新的问题了
#TODO 循环 40jobs506070看哪个结果更好
#TODO 图画好看一点

def save_and_plot_schedule(schedule_log, output_dir="output", save_csv=True, save_fig=True, last_arrival_time=None):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(schedule_log)

    # ========== 数据检查 ==========
    job_op_count = df.groupby(["job", "op"]).size().reset_index()
    print(f"Total Scheduled Job-Op pairs: {len(job_op_count)}")
    print(f"Jobs in Schedule: {df['job'].nunique()}")

    if save_csv:
        df.to_csv(os.path.join(output_dir, "schedule_log.csv"), index=False)

    # ========== 绘图 ==========
    fig, ax = plt.subplots(figsize=(26, 10))  # 更宽高比例
    machine_y = {m: i for i, m in enumerate(sorted(df["machine"].unique()))}

    # 自定义颜色
    urgent_color = "#FF6F61"   # 柔和橙红
    normal_color = "#4A90E2"   # 柔和天蓝

    for _, row in df.iterrows():
        color = urgent_color if row["urgent"] else normal_color
        y_pos = machine_y[row["machine"]]
        bar_width = row["end"] - row["start"]

        ax.barh(
            y=y_pos,
            width=bar_width,
            left=row["start"],
            height=0.7,
            color=color,
            edgecolor="black"
        )

        # 添加任务标签
        if bar_width > 40:
            ax.text(
                row["start"] + bar_width / 2,
                y_pos,
                f"J{row['job']}-O{row['op']}",
                ha="center", va="center",
                fontsize=8,
                color="white" if row["urgent"] else "black",
                bbox=dict(facecolor="black" if row["urgent"] else "white", edgecolor="none", pad=0.3, alpha=0.6)
            )

    # 设置 Y 轴
    ax.set_yticks(list(machine_y.values()))
    ax.set_yticklabels([f"Machine {m}" for m in machine_y], fontsize=10)
    ax.set_xlabel("Simulation Time (Real Dispatch Time)", fontsize=12)
    ax.set_title("Dynamic Job Shop Scheduling Chart", fontsize=14, fontweight='bold')

    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    # 最后到达时间标记
    if last_arrival_time is not None:
        ax.axvline(x=last_arrival_time, color='green', linestyle='--', linewidth=1.2)
        ax.text(last_arrival_time + 5, len(machine_y) - 0.5, 'Last Arrival Time',
                color='green', fontsize=9, fontweight='bold')

    # 图例
    legend_elements = [
        mpatches.Patch(facecolor=urgent_color, edgecolor="black", label="Urgent Job"),
        mpatches.Patch(facecolor=normal_color, edgecolor="black", label="Normal Job")
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10)

    plt.tight_layout()

    if save_fig:
        plt.savefig(os.path.join(output_dir, "schedule_chart.png"), dpi=300)
    plt.show()
    # plt.close(fig)

# === 加载数据函数 ===
def load_dynamic_job_data(csv_path):
    df = pd.read_csv(csv_path)
    job_data, urgent_flags, arrival_times = [], [], []
    for _, group in df.groupby('job_id'):
        group = group.sort_values('op_id')
        ops = group[['machine_id', 'processing_time']].values.tolist()
        job_data.append([(int(m), int(d)) for m, d in ops])
        urgent_flags.append(int(group['is_urgent'].iloc[0]))
        arrival_times.append(int(group['arrival_time'].iloc[0]))
    num_machines = df['machine_id'].max() + 1
    return job_data, urgent_flags, arrival_times, num_machines

# === DQN 网络与代理 ===
class QNetwork(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 256), nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, out_dim)
        )

    def forward(self, x):
        return self.fc(x)

class ReplayBuffer:
    def __init__(self, max_size=100000):
        self.buffer = deque(maxlen=max_size)

    def push(self, *exp):
        self.buffer.append(tuple(exp))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return map(np.array, zip(*batch))

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = QNetwork(state_dim, action_dim).to(self.device)
        self.target = QNetwork(state_dim, action_dim).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.gamma = 0.92
        self.temperature = 1.0  # 初始探索程度，后续逐步降低
        self.tau = 0.02
        self.batch_size = 128
        self.loss_fn = nn.SmoothL1Loss()
        self.epsilon_start = 1.0
        self.epsilon_final = 0.05
        self.epsilon_decay = 3000
        self.epsilon = 1.0
        self.steps_done = 0
        self.warmup_steps = 3000

    def get_action(self, state, mask=None):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.model(state).detach().cpu().numpy().flatten()

        if mask is not None:
            if np.sum(mask) == 0:
                return np.random.randint(len(q_values))
            q_values[mask == 0] = -1e9

        # 只使用 Softmax + temperature
        temperature = self.temperature if hasattr(self, 'temperature') else 1.0
        logits = q_values / temperature
        logits = logits - np.max(logits)

        probs = np.exp(logits)
        probs_sum = np.sum(probs)

        if probs_sum == 0 or np.isnan(probs_sum):
            return np.random.choice(np.where(mask == 1)[0])

        probs = probs / probs_sum
        return np.random.choice(len(probs), p=probs)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.FloatTensor(s).to(self.device)
        a = torch.LongTensor(a).unsqueeze(1).to(self.device)
        r = torch.FloatTensor(r).unsqueeze(1).to(self.device)
        s2 = torch.FloatTensor(s2).to(self.device)
        d = torch.FloatTensor(d).unsqueeze(1).to(self.device)

        q = self.model(s).gather(1, a)
        with torch.no_grad():
            next_a = self.model(s2).argmax(1, keepdim=True)
            next_q = self.target(s2).gather(1, next_a)
            target = r + (1 - d) * self.gamma * next_q
        loss = self.loss_fn(q, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 3.0)
        self.optimizer.step()

        for t, m in zip(self.target.parameters(), self.model.parameters()):
            t.data.copy_(self.tau * m.data + (1 - self.tau) * t.data)

        self.steps_done += 1
        self.epsilon = self.epsilon_final + (self.epsilon_start - self.epsilon_final) * \
                       math.exp(-1. * self.steps_done / self.epsilon_decay)

# === 训练主函数 ===
def train(env, agent, episodes=1000):
    smoothed_makespan = deque(maxlen=10)
    rewards, makespans, urgent_rates = [], [], []
    best_makespan, best_urgent = float("inf"), 0

    for ep in range(episodes):
        state, info = env.reset()
        mask = info["mask"]
        total_reward, urgent_done = 0, 0
        total_urgent = sum(env.urgent_flags)
        done = False

        while not done:
            if not any(mask):
                # 若无任务可调度，则推进到下一个事件点
                env.time = min(
                    [t for t in env.machine_end_time if t > env.time],
                    default=env.time + 1
                )
                # 更新 mask（当前状态未变，但需合法动作更新）
                mask = env._get_action_mask()
                continue

            action = agent.get_action(state, mask)
            next_state, reward, done, info = env.step(action)
            next_mask = info.get("mask", np.ones(env.num_jobs, dtype=np.float32))
            urgent_done = info.get("urgent_completed", 0)

            agent.buffer.push(state, action, reward, next_state, done)
            agent.update()

            state = next_state
            mask = next_mask
            total_reward += reward

        rewards.append(total_reward)
        makespans.append(env.prev_makespan)
        urgent_rates.append(urgent_done / (total_urgent + 1e-6))

        if urgent_done > best_urgent or (urgent_done == best_urgent and env.prev_makespan < best_makespan):
            best_urgent, best_makespan = urgent_done, env.prev_makespan
            best_schedule = env.schedule_log.copy()
            torch.save(agent.model.state_dict(), f"best_model_ep{ep}.pth")
            print(f"New best model saved at episode {ep} (Urgent: {urgent_done}/{total_urgent}, Makespan: {env.prev_makespan})")

        print(f"Episode {ep}: Reward={total_reward:.2f}, Makespan={env.prev_makespan}, Urgent={urgent_done}/{total_urgent}, Epsilon={agent.epsilon:.3f}")
        smoothed_makespan.append(env.prev_makespan)
        avg_makespan = sum(smoothed_makespan) / len(smoothed_makespan)
        print(f"Episode {ep}: Reward={total_reward:.2f}, Makespan={env.prev_makespan} (Avg: {avg_makespan:.1f}), Urgent={urgent_done}/{total_urgent}, Epsilon={agent.epsilon:.3f}")
        agent.temperature = max(0.1, agent.temperature * 0.995)  # 逐步降温

    #可视化结果
    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1); plt.plot(rewards); plt.title("Rewards")
    plt.subplot(1, 3, 2); plt.plot(makespans); plt.title("Makespans")
    plt.subplot(1, 3, 3); plt.plot(urgent_rates); plt.title("Urgent Completion Rate")
    plt.tight_layout(); plt.show()

    if best_schedule:
        save_and_plot_schedule(best_schedule)
    return rewards, makespans, urgent_rates


# === 主程序入口 ===
if __name__ == "__main__":

    job_data, urgent_flags, arrival_times, num_machines = load_dynamic_job_data(
        "dyna_data/dyna_data_60_set3.csv")
    env = DynamicJobShopEnv(job_data, urgent_flags, arrival_times, num_machines)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    train(env, agent, episodes=1000)

