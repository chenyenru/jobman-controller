import json,re,sys
r=json.load(open(sys.argv[1]))
for o in r['top_operations']:
    n=re.sub(r"\[.*","",o['name']).replace('by_program/','')[:80]
    print(f"{o['total_self_time_ms']:9.1f} ms {o['total_self_time_percent']:>7} | {o['bound_by']:8s} | intensity {float(o['operational_intensity_flop_per_byte']):6.2f} | max mem BW util {o['max_mem_bw_utilization_percent']:>7} | compute {o['compute_efficiency_percent']:>7} | {n}")
