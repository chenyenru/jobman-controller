import json,re,sys
t=json.load(open(sys.argv[1]))
for k,v in t.items():
    if isinstance(v,list):
        print("==",k)
        for o in v[:12]:
            n=re.sub(r"\[.*","",o.get("name","")).replace("by_program/","")[:90]
            print(f"  {o.get('total_self_time_ms',0):10.1f} ms  x{o.get('occurrences')}  {o.get('category','')[:14]:14s}  flops {o.get('flops',0):.2e}  bytes {o.get('bytes_accessed',0):.2e}  {n}")
r=json.load(open(sys.argv[2]))
def walk(o,p=""):
    if isinstance(o,dict):
        for k,v in o.items():walk(v,p+"/"+k)
    elif isinstance(o,list):print(p,"list[",len(o),"]",(list(o[0].keys())[:25] if o and isinstance(o[0],dict) else ""))
    else:print(p,"=",str(o)[:140])
walk(r)
