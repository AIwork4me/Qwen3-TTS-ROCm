import hashlib, json, os, subprocess, sys
REPO="AIwork4me/Qwen3-TTS-ROCm"; COMMIT="bbf91d898a0e4f4b51fd58cd92b7911458f1a864"
PACK=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
def gh(path):
    r=subprocess.run(["gh","api",path],capture_output=True,text=True)
    if r.returncode!=0: raise SystemExit(r.stderr[:300])
    return json.loads(r.stdout)
def blob_sha(p):
    d=open(p,"rb").read()
    return hashlib.sha1(b"blob %d\x00" % len(d) + d).hexdigest()
tree=gh(f"/repos/{REPO}/git/trees/{COMMIT}?recursive=1")
entries={e["path"]: e["sha"] for e in tree["tree"] if e["type"]=="blob" and e["path"].startswith("research/QTT-GRAPH-1.2/")}
ok=bad=0; missing=[]
for path, sha in entries.items():
    rel=path[len("research/QTT-GRAPH-1.2/"):]
    p=os.path.join(PACK, rel)
    if not os.path.exists(p): missing.append(rel); continue
    if blob_sha(p)==sha: ok+=1
    else: bad+=1; print("MISMATCH", rel)
local=set()
for dp,dns,fns in os.walk(PACK):
    for fn in fns:
        local.add(os.path.relpath(os.path.join(dp,fn),PACK).replace("\\","/"))
remote={p[len("research/QTT-GRAPH-1.2/"):] for p in entries}
out={"commit":COMMIT,"remote_files":len(entries),"verified_identical":ok,"mismatch":bad,
     "in_remote_not_local":missing,"local_not_in_commit":sorted(local-remote)}
print(json.dumps(out, indent=1)[:1800])
json.dump(out, open(os.path.join(PACK,"reports","REMOTE_VERIFICATION.json"),"w",encoding="utf-8"), indent=1)
