import numpy as np
import glob
import os
base = os.path.join(os.environ['REPO'], 'research', 'QTT-GRAPH-1.2', 'reference', 'runs')
for p in sorted(glob.glob(os.path.join(base, '*_codes.npy')))[:6]:
    a = np.load(p)
    print(os.path.basename(p), a.shape, a.dtype)
    print('   2150 anywhere:', int((a == 2150).sum()), ' per-column:', [int((a[:, j] == 2150).sum()) for j in range(a.shape[1])][:4])
    print('   last frame:', a[-1].tolist()[:6], '... min/max cb0:', int(a[:,0].min()), int(a[:,0].max()))
    # look for a plausible end-of-speech marker: repeated pad code?
    print('   last 3 frames cb0:', a[-3:, 0].tolist(), 'tail codes unique:', len(set(a[-10:,0].tolist())))
