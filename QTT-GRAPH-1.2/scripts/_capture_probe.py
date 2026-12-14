import torch
import time
print("start", flush=True)
a = torch.zeros(1024, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): a.add_(1)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
print("warm ok", flush=True)
g = torch.cuda.CUDAGraph()
t0 = time.time()
with torch.cuda.graph(g):
    a.add_(1)
torch.cuda.synchronize()
print("capture ok in", round(time.time()-t0,3), flush=True)
g.replay(); torch.cuda.synchronize()
print("replay ok", float(a[0]))
