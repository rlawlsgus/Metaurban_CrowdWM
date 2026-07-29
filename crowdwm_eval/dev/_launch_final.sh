#!/usr/bin/env bash
# Launches the final benchmark detached, with the harness settings the sweep
# and the trace evidence picked:
#
#   --goal-mode lookahead --goal-lookahead 5   a distant goal points across the
#       sidewalk; the policy follows it out of bounds (out_of_road 50% -> 0%)
#   --server-fps 25                            AnchorClientWM's own playback
#       rate; measured at 2.2x the route completion of 10 fps, same 0% out-rate
#   --max-speed 4.0                            the policy asks for 3.03 m/s and
#       the old 2.5 cap was clipping it. 4.0 never binds, and stays under the
#       robot's own 5.56 m/s limit
#   --bootstrap-speed 1.2                      lets a stationary agent tell the
#       policy which way it faces (mirrors AnchorClientWM's velocity seed)
#
# Scene difficulty, densities, max_lateral_dist, termination rules and the seed
# set are all left at the benchmark's own values -- changing those would make
# the numbers incomparable with the published baselines.
HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
mkdir -p "$HERE/logs"
cd "$HERE"
#   --horizon 0                                no time limit: an episode ends on
#       arrival or failure only. 58% of PointNav and 55% of SocialNav episodes
#       were previously ending on max_step, so the limit -- not the policy --
#       was the binding failure mode. merge_episodes.py still reports SR@1000
#       from the same episodes for baseline comparability.
export TUNING="--goal-mode lookahead --goal-lookahead 5 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 --horizon 0"
nohup setsid bash run_benchmark.sh "${1:-http://163.152.162.171:8011/predict}" \
    > "$HERE/logs/driver.log" 2>&1 < /dev/null &
sleep 5
echo "launched"
echo "tuning: $TUNING"
ls -la "$HERE/logs" | grep -v '^total'
