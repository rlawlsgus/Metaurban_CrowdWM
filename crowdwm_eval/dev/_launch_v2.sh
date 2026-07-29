#!/usr/bin/env bash
# Final benchmark, run 2. Detached; logs to logs/<task>_<stamp>.log.
#
#   bash _launch_v2.sh [server_url]
#   TUNING="..." bash _launch_v2.sh     # override the settings below
#
# What changed since run 1, and why (README sections 5-6 has the measurements):
#
#   --goal-mode waypoint      The server's reply is a function of the goal and
#       --goal-lookahead 12   the image only -- velocity, remaining_time and the
#       (+ --goal-reach-      neighbour rows are parsed and echoed back but move
#        threshold 1.0)       the output not at all. So the goal schedule is the
#                             whole lever, and run 1 was using a shape that
#                             never occurs in training: a carrot pinned at 5 m
#                             that slides forward forever. Training goals shrink
#                             (median 8.5 m at the start of a clip, 1.1 m at the
#                             end). Holding a waypoint 12 m out and retargeting
#                             within 1 m puts |goal| at p25/p50/p95 =
#                             3.1/6.6/11.7 against the training set's
#                             3.5/6.1/14.6. It also buys speed: the anchor the
#                             server picks for a >=8 m goal runs 3.03 m/s, the
#                             one for a 5 m goal 2.74, for 1 m only 1.78.
#
#   remaining_time            Now re-initialised per leg as 0.9 x the distance
#                             to that leg's waypoint, which is what
#                             InitializeRemainingTime() does. Measuring it
#                             against the whole 119 m route instead put it at
#                             105 -- six times anything in training. (The server
#                             ignores it either way; this is for correctness.)
#
#   --stall-steps 600         End an episode whose route progress has flatlined.
#                             Run 1 had 8 of 42 episodes burn the full 6000-step
#                             backstop -- 10 minutes of wall clock each -- while
#                             jammed against scenery. They scored as failures
#                             then and they score as failures now; this only
#                             stops them eating the clock.
#
#   --horizon 0               No env time limit: an episode ends on arrival or
#                             failure. merge_episodes.py still reports SR@1000
#                             from the same records for baseline comparability.
#                             Note that 1000 steps is 100 s for a 119 m route,
#                             i.e. it demands 1.19 m/s sustained, above the
#                             1.00 m/s median walking speed in the training set.
#
# Scene difficulty, densities, max_lateral_dist, termination rules and the seed
# set stay at the benchmark's own values. In particular --density-ped is NOT
# raised to chase neighbour occupancy: the server does not read the neighbour
# rows, so it would buy nothing and cost comparability.
#   --use-render              Opens the MetaUrban window through WSLg so the run
#   --window-size 1280 720    can be watched live. This does not touch the
#                             score: same physics, same seeds, and the policy
#                             still eats the separate 256x128 third-person
#                             capture, not the window. It costs wall clock,
#                             because Panda3D now draws the window on every
#                             step as well. Set GUI=0 to turn it off.
#                             The window closes and reopens once per chunk
#                             (every 20 episodes) -- that is the process
#                             restart doing its job, not a crash.
HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
mkdir -p "$HERE/logs"
cd "$HERE"

# A non-interactive `wsl -- bash script.sh` starts with DISPLAY unset, so the
# window would silently fail to open. WSLg always publishes :0.
export DISPLAY="${DISPLAY:-:0}"

GUI="${GUI:-1}"
RENDER=""
[ "$GUI" != "0" ] && RENDER="--use-render --window-size ${WIN_W:-1280} ${WIN_H:-720}"

export TUNING="${TUNING:---goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 --horizon 0 --stall-steps 600} $RENDER"
nohup setsid bash run_benchmark.sh "${1:-http://163.152.162.171:8011/predict}" \
    > "$HERE/logs/driver.log" 2>&1 < /dev/null &
sleep 5
echo "launched (driver pid $(pgrep -f run_benchmark.sh | head -1))"
echo "tuning: $TUNING"
[ -n "$RENDER" ] && echo "display: $DISPLAY (window appears once the first scene finishes loading, ~40 s)"
echo
echo "status : wsl -d Ubuntu-22.04 -- bash $HERE/_status.sh"
echo "tail   : wsl -d Ubuntu-22.04 -- tail -f \$(ls -1t $HERE/logs/socialnav_2*.log | head -1)"
