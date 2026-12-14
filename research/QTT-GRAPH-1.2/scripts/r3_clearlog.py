import re
import sys
p=sys.argv[1]
t=open(p,encoding='utf-8',errors='replace').read()
parts=[x.strip() for x in re.split(r'[\r\n]+',t)]
keep=[x for x in parts if x and not re.match(r'^\[[#>\s]*\]\s*\d+%',x) and not x.startswith('[ARGV')]
for x in keep[:120]:
    print(x[:180])
