import hashlib, json, os, subprocess
REPO="AIwork4me/Qwen3-TTS-ROCm"; COMMIT="85dbd339a8ef03f2ce2dc4cd950cb077bc1f0bd3"
PACK=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
def gh(p):
    r=subprocess.run(["gh","api",p],capture_output=True,text=True)
    if r.returncode!=0: raise SystemExit(r.stderr[:300])
    return json.loads(r.stdout)
def blob_sha(p):
    d=open(p,"rb").read(); return hashlib.sha1(b"blob %d\x00"%len(d)+d).hexdigest()
tree=gh(f"/repos/{REPO}/git/trees/{COMMIT}?recursive=1")
entries={e["path"]: e["sha"] for e in tree["tree"] if e["type"]=="blob" and e["path"].startswith("research/QTT-GRAPH-1.2/")}
ok=bad=0; miss=[]
for path,sha in entries.items():
    rel=path[len("research/QTT-GRAPH-1.2/"):]; p=os.path.join(PACK,rel)
    if not os.path.exists(p): miss.append(rel); continue
    if blob_sha(p)==sha: ok+=1
    else: bad+=1; print("MISMATCH", rel)
print(json.dumps({"commit":COMMIT,"remote_files":len(entries),"identical":ok,"mismatch":bad,
                  "in_remote_not_local":miss}, indent=1))
r=subprocess.run(["gh","pr","view","9","--repo",REPO,"--json","state,isDraft,headRefOid",
                  "--jq","{state:.state,draft:.isDraft,head:.headRefOid}"],capture_output=True,text=True)
print(r.stdout.strip())
