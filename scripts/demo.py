from dpcache.baselines import brute_force_schedule, greedy_schedule, uniform_schedule
from dpcache.dp import select_key_steps_exact, select_key_steps_paper
from dpcache.examples import counterexample_cost, readme_example_cost


def print_schedules(title, cost, T, K, M):
    print(title)
    methods = (
        ("等间隔固定调度", uniform_schedule),
        ("贪心", greedy_schedule),
        ("论文动态规划", select_key_steps_paper),
        ("精确动态规划", select_key_steps_exact),
        ("穷举", brute_force_schedule),
    )
    for name, method in methods:
        schedule = method(cost, T, K, M)
        print(f"  {name}: steps={schedule.steps} cost={schedule.cost}")


def readme_example():
    cost, T, K, M = readme_example_cost()
    print_schedules("README 手算例子", cost, T, K, M)


def counterexample():
    cost, T, K, M = counterexample_cost()
    print_schedules("论文动态规划的压缩状态反例", cost, T, K, M)


def main():
    readme_example()
    print()
    counterexample()


if __name__ == "__main__":
    main()
