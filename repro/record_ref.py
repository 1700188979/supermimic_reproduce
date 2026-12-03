import os
import sys, numpy as np, mujoco, imageio.v2 as imageio
from pathlib import Path
clip = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
XML = '/mnt/workspace/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
mf = clip if clip.endswith('.npz') else f'/mnt/workspace/data/LAFAN1/{clip}.npz'
z = np.load(mf, allow_pickle=False)
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
ren = mujoco.Renderer(m, 480, 640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = m.body('pelvis').id
cam.distance, cam.azimuth, cam.elevation = 4.5, 90, -8
frames = []
for t in range(min(steps, z['joint_pos'].shape[0])):
    d.qpos[0:3] = z['root_pos_w'][t]
    d.qpos[3:7] = z['root_quat_w'][t]
    d.qpos[7:] = z['joint_pos'][t]
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera=cam)
    frames.append(ren.render())
out = Path('/mnt/workspace/video') / os.environ.get('VIDEO_TAG', 'reference'); out.mkdir(exist_ok=True, parents=True)
dst = out / f"{(max([int(p.name[:3]) for p in out.glob('*.mp4') if p.name[:3].isdigit()] + [0]) + 1):03d}_ref_{Path(clip).stem}.mp4"
imageio.mimsave(dst, frames, fps=25)
print('saved', out / f'ref_{clip}.mp4', len(frames), flush=True)
