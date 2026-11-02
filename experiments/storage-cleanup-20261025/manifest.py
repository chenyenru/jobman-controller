import json,sys,subprocess,urllib.request,urllib.parse
tok=subprocess.check_output(["gcloud","auth","print-access-token"]).decode().strip()
out=open(sys.argv[1],"w")
for line in open(sys.argv[2]):
    if not line.strip():continue
    bucket,prefix=line.split(None,1);prefix=prefix.strip();pt=None;n=s=0
    while True:
        q={"prefix":prefix,"fields":"items(name,size,generation,updated),nextPageToken","maxResults":"1000"}
        if pt:q["pageToken"]=pt
        d=json.load(urllib.request.urlopen(urllib.request.Request(f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?"+urllib.parse.urlencode(q),headers={"Authorization":"Bearer "+tok})))
        for it in d.get("items",[]):
            out.write(json.dumps({"bucket":bucket,"target":prefix,**it})+"\n");n+=1;s+=int(it["size"])
        pt=d.get("nextPageToken")
        if not pt:break
    print(f"{s/2**30:8.1f} GiB {n:6d} obj gs://{bucket}/{prefix}")
