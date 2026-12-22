"""Step 4 (prep): resample the paint and height rasters along the drive (the "strips" used by s4b-s4d)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT  # noqa: E402
from frenet import RefLine, grid, sample_strip  # noqa: E402
import s2_ground_map as s2  # noqa: E402
import s4d_curbs as C  # noqa: E402


def main():
    r = RefLine(s2.load_poses())
    g = grid()
    p = np.load(os.path.join(OUT, "bev", "paint.npy")).astype(np.float32)
    st, _ = sample_strip(p, g, 0.05, r)
    np.save(os.path.join(OUT, "strip_paint.npy"), st.astype(np.float16))
    H, Gr = C.height_strips(r, g)
    np.save(os.path.join(OUT, "strip_height.npy"), H)
    np.save(os.path.join(OUT, "strip_height_grad.npy"), Gr.astype(np.float16))
    print("strips", st.shape)


if __name__ == "__main__":
    main()
