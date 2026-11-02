import json,sys
for l in open(sys.argv[1]):
    d=json.loads(l); print("gs://%s/%s#%s"%(d["bucket"],d["name"],d["generation"]))
