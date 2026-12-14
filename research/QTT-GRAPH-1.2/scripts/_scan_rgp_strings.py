
import re
import sys
import collections
p = sys.argv[1]
data = open(p,'rb').read()
print("size", len(data))
# find printable runs
runs = [(m.start(), m.group().decode('latin1')) for m in re.finditer(rb'[\x20-\x7e]{8,}', data)]
print("ascii runs >=8:", len(runs))
kw = re.compile(r'(kernel|Cijk|MIOpen|elementwise|gemm|Gemm|flash|sdpa|unroll|void |triton|hip_|at::|__amd|copy_|fill|cat_|add_|bmm|softmax|layer_norm|conv)', re.I)
hits = [r for r in runs if kw.search(r[1])]
print("kernel-ish runs:", len(hits))
for off,s in hits[:40]:
    print(hex(off), len(s), s[:120].replace('\x00',''))
print("=== chunk-id like 4-byte uppercase tokens ===")
cnt = collections.Counter()
for m in re.finditer(rb'[A-Z0-9]{4}', data):
    cnt[m.group()] += 1
for k,v in cnt.most_common(40):
    print(k.decode('latin1'), v)
