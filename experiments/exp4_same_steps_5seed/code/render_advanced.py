"""학습된 개선 모델의 영상 및 스텝별 보상/속도 CSV 생성."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse
from pathlib import Path
import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import pandas as pd
import torch
import progress_env
from compare_advanced import build_network, greedy_action

p=argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--out', default='/content/drive/MyDrive/강화학습팀플/DQN_발전형4종_비교실험')
a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
assert ckpt['obs_dim']==8, '개선 환경에서 재학습한 모델을 사용하세요.'
net=build_network(ckpt['obs_dim'],ckpt['action_dim'], ckpt.get('dueling',False)); net.load_state_dict(ckpt['state_dict']); net.eval()
env=gym.make('ProgressCar-v0', rough=True)
obs,_=env.reset(seed=a.seed); raw=env.unwrapped
cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
cam.distance=2.4; cam.azimuth=130; cam.elevation=-30
rows=[]; total=0.0
stem=f'{Path(a.checkpoint).stem}_drive_seed{a.seed}'
with mujoco.Renderer(raw.model,height=480,width=800) as renderer, imageio.get_writer(str(out/f'{stem}.mp4'),fps=10) as writer:
    for step in range(200):
        action=greedy_action(net,obs)
        obs,r,term,trunc,info=env.step(action); total+=r
        x,y,z=raw.data.qpos[:3]
        rows.append(dict(step=step+1,x=x,y=y,z=z,action=action,reward=r,cumulative_reward=total,**info))
        cam.lookat[:]=[x+0.45,y,z]; renderer.update_scene(raw.data,camera=cam)
        writer.append_data(renderer.render().copy())
        if term or trunc: break
env.close(); pd.DataFrame(rows).to_csv(out/f'{stem}.csv',index=False)
print('저장:',out/stem,'누적 보상:',total)
