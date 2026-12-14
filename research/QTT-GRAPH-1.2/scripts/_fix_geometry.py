import json
p = r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/kernel_sequence/graph_nodes_f4.json'
d = json.load(open(p, encoding='utf-8'))
g = d['graph']
g['geometry_histogram'] = "NOT_AVAILABLE"
g['distinct_geometries'] = "NOT_AVAILABLE"
g['geometry_note'] = ("hipGraphKernelNodeGetParams returned values outside any valid dim3 range with the "
                      "struct layout used (blockDim read as a heap pointer), i.e. the ABI of the params "
                      "struct in this HIP build does not match the documented layout. Node COUNT and node "
                      "TYPE are reliable (they come from hipGraphGetNodes/hipGraphNodeGetType); the launch "
                      "geometry is therefore reported as NOT_AVAILABLE rather than as plausible-looking noise.")
json.dump(d, open(p, 'w', encoding='utf-8'), indent=1)
print(json.dumps(g['types']), g['nodes'], g['kernel_nodes'])
