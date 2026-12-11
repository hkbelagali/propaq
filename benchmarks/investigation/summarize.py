"""Summarize matched runs and phase-counter residuals without overattributing them."""
import json
import sys
from collections import defaultdict
from pathlib import Path

for arg in sys.argv[1:]:
    path = Path(arg)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    hardware = next(e for e in events if e['event'] == 'hardware')
    print(f"{hardware['host']}, {hardware['cpu']}, {hardware['threads']} workers")
    grouped = defaultdict(dict)
    for event in events:
        if event['event'] == 'measurement':
            grouped[event['workload']][event['variant']] = event
    for workload, variants in grouped.items():
        print(workload)
        for name, event in variants.items():
            phases = event['phases'][0] if event['phases'] else {}
            accounted = sum(phases.get(k, 0) for k in ('scan_s', 'absorb_s', 'claims_s', 'reclaim_s'))
            residual = event['profile_wall'] - accounted
            print(f"  {name:8s} median={event['median']:.6f}s terms={event['terms']:,} value={event['value']:.16g}")
            print(f"    profile={event['profile_wall']:.6f}s phases={accounted:.6f}s residual={residual:.6f}s"
                  f" visited={phases.get('visited')} emitted={phases.get('emitted')} declined={phases.get('declined')}")
        if 'native' in variants and 'action' in variants and 'rotation' in variants:
            native, action, rotation = (variants[k] for k in ('native', 'action', 'rotation'))
            print(f"  action/native={action['median']/native['median']:.3f}"
                  f" action/rotation={action['median']/rotation['median']:.3f}"
                  f" rotation/native={rotation['median']/native['median']:.3f}")
    print('Complete:', any(e['event'] == 'complete' for e in events))
