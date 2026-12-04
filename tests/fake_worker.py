"""Stand-in for the model worker in GUI tests: writes a phantom chamber label map whose LV size varies by phase.

Never used by the application. Labels follow heartchambers_highres codes (3 = LV, 5 = RV, 2 = LA)."""

import json
import re
import sys

import numpy as np
import SimpleITK as sitk

args = sys.argv[1:]
inp = args[args.index("--input") + 1]
out = args[args.index("--output") + 1]
idx = int(re.search(r"phase_(\d+)", inp).group(1))
print("@@EVENT " + json.dumps({"event": "versions", "device": "cpu"}), flush=True)
ct = sitk.ReadImage(inp)
k, j, i = sitk.GetArrayViewFromImage(ct).shape
z, y, x = np.mgrid[:k, :j, :i]
lab = np.zeros((k, j, i), np.uint8)
r_lv = 7 + 3 * abs(np.cos(np.pi * idx / 6))  # largest at phase 0, smallest at phase 3
r_rv = 6 + 2 * abs(np.cos(np.pi * (idx - 1) / 6))
lab[(x - i // 2 + 8) ** 2 + (y - j // 2) ** 2 + (z - k // 2) ** 2 < r_lv**2] = 3
lab[(x - i // 2 - 9) ** 2 + (y - j // 2) ** 2 + (z - k // 2) ** 2 < r_rv**2] = 5
for n in range(3):
    print(f" {33 * (n + 1)}%|###      | {n + 1}/3 [00:01<00:01,  1.00it/s]", flush=True)
img = sitk.GetImageFromArray(lab)
img.CopyInformation(ct)
sitk.WriteImage(img, out)
print("@@EVENT " + json.dumps({"event": "done", "text": "fake", "device": "cpu"}), flush=True)
