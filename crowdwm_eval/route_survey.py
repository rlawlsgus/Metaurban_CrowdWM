"""How many scenarios generate a usable route? Prints route length per seed.

MetaUrban scores any route shorter than 2 m as an instant success, so a task
config that produces many of them would make SR meaningless.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_crowdwm as E

task = sys.argv[1] if len(sys.argv) > 1 else "socialnav"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12

ns = E.parse_args(["--task", task])
env = E.make_env(ns)
lens = []
try:
    for seed in range(n):
        env.reset(seed=seed)
        a = env.agents["default_agent"]
        traj = a.navigation.reference_trajectory
        L = float(traj.length) if traj is not None else 0.0
        lens.append(L)
        print("seed %3d  route_len=%7.2f m  %s" % (seed, L, "DEGENERATE" if L < 2 else ""))
finally:
    env.close()

bad = sum(1 for L in lens if L < 2)
print("\n%s: %d/%d degenerate (%.0f%%), median usable len=%.1f m"
      % (task, bad, len(lens), 100.0 * bad / max(1, len(lens)),
         sorted([L for L in lens if L >= 2])[len([L for L in lens if L >= 2]) // 2]
         if bad < len(lens) else 0.0))
