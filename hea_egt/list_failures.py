import json
import sys

variant = sys.argv[1] if len(sys.argv) > 1 else "M1"
for r in json.load(open(f"results/search_{variant}.json")):
    if not r["success"]:
        comp = {k: round(v * 100) for k, v in r["composition"].items()}
        print(f"{r['alloy']:<14} {r['method']} {r['run']} | pred={r['predicted']:<8} cert={r['certified_nash']} "
              f"consistent={r.get('framework_model_consistent')} margin={r['ess_margin']:+.3f} "
              f"repl={r['replicator']:<6} reward={r['best_reward']:.2f} {comp} T={r['T']:.0f}")
