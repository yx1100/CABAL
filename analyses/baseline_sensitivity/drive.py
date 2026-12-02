import os, sys, json, time, subprocess
W = os.path.dirname(os.path.abspath(__file__))
which = sys.argv[1]; ncfg = int(sys.argv[2]); budget = float(sys.argv[3]) if len(sys.argv) > 3 else 120
slices = [(0, 300), (300, 600), (600, 900), (900, 1100)]
t0 = time.time(); done = 0
for lo, hi in slices:
    for i in range(ncfg):
        if os.path.exists(f"{W}/parts/{which}_{i}_{lo}.json"): continue
        if time.time() - t0 > budget: print("PAUSE"); sys.exit(0)
        out = subprocess.run([sys.executable, f"{W}/part.py", which, str(i), f"{lo}:{hi}"], capture_output=True, text=True)
        print(out.stdout.strip()[-200:], out.stderr.strip()[-300:], flush=True); done += 1
left = sum(not os.path.exists(f"{W}/parts/{which}_{i}_{lo}.json") for lo, _ in slices for i in range(ncfg))
print("ALL DONE" if left == 0 else f"left {left}")
