"""7차: 매개변수로 바꿀 수 있는 산악지형.

원본 rough_road.py(v1)와 모형2(v2)는 아래 식의 특정 매개변수 값이다(PRESETS).
- terrain_height(x, y): 현재 매개변수(_params)로 계산한다. progress_env.py가 이 함수로
  전방 경사를 관측하므로, 환경은 스텝마다 자기 지형을 set_params로 다시 지정한다.
- make_terrain_xml(): 원본과 같은 MJCF. 실행 중 지형을 바꿀 때는 환경이
  model.hfield_data와 높이 배율 model.hfield_size[0, 2]를 함께 바꾼다.
"""
import numpy as np

X_MIN, X_MAX = -2.0, 22.0
Y_MIN, Y_MAX = -2.0, 2.0
NX = 481
NY = 81

HILL_HEIGHT = 0.075
STEEP_HILL_HEIGHT = 0.09   # 스트레스 테스트: 언덕 높이 +20% (학습에 쓰지 않음)
ROUGH_HEIGHT = 0.012
SIDE_HEIGHT = 0.025

PRESETS = {
    "v1": dict(hill=HILL_HEIGHT, P=2.8, warp=0.0, phase=0.0, Pr=0.8, sr=1.0, phr=0.0,
               Ps=2.1, ss=1.0, phs=0.0, phm=0.0),
    "v2": dict(hill=HILL_HEIGHT, P=3.2, warp=0.35, phase=0.6, Pr=0.9, sr=-1.0, phr=1.2,
               Ps=2.4, ss=-1.0, phs=0.8, phm=1.0),
}

_params = dict(PRESETS["v1"])


def set_params(params):
    _params.clear()
    _params.update(params)


def get_params():
    return dict(_params)


def sample_params(rng, hill=HILL_HEIGHT):
    """무작위 지형 분포. 언덕 높이(=최대 경사 수준)는 고정하고 모양·위치만 바꾼다."""
    two_pi = 2 * np.pi
    return dict(hill=float(hill),
                P=float(rng.uniform(2.4, 3.6)),
                warp=float(rng.uniform(0.0, 0.4)),
                phase=float(rng.uniform(0, two_pi)),
                Pr=float(rng.uniform(0.7, 1.0)),
                sr=float(rng.choice([-1.0, 1.0])),
                phr=float(rng.uniform(0, two_pi)),
                Ps=float(rng.uniform(1.9, 2.6)),
                ss=float(rng.choice([-1.0, 1.0])),
                phs=float(rng.uniform(0, two_pi)),
                phm=float(rng.uniform(0, two_pi)))


def terrain_height(x, y, p=None):
    p = _params if p is None else p
    t = np.clip((x - 0.4) / 0.8, 0, 1)
    envelope = t**2 * (3 - 2*t)                       # 출발 지점은 평평
    hills = p["hill"] * (1 - np.cos(2*np.pi*x/p["P"] + p["warp"]*np.sin(2*np.pi*x/5.0) + p["phase"]))
    roughness = ROUGH_HEIGHT * (1 + np.sin(2*np.pi*x/p["Pr"] + p["sr"]*3*y + p["phr"]))
    sideways = SIDE_HEIGHT * (1 + np.sin(2*np.pi*x/p["Ps"] + p["ss"]*4*y + p["phs"]))
    mountain_sides = 0.30 * (1 - np.exp(-(y/0.85)**2)) * (0.6 + 0.4*np.sin(x*1.5 + p["phm"])**2)
    return envelope * (hills + roughness + sideways + mountain_sides)


def height_grid(p=None):
    xs = np.linspace(X_MIN, X_MAX, NX)
    ys = np.linspace(Y_MIN, Y_MAX, NY)
    X, Y = np.meshgrid(xs, ys)
    return xs, terrain_height(X, Y, p)


def hfield_values(p=None):
    """(정규화 높이, 높이 배율) — 원본 make_terrain_xml과 같은 방식(배율 = 지형 최대 높이).
    반환 배열은 MuJoCo model.hfield_data 순서(행 = y 오름차순)이다.
    XML elevation은 행 순서가 반대이므로 make_terrain_xml에서 뒤집어 쓴다."""
    _, Z = height_grid(p)
    z_max = float(Z.max())
    # XML elevation과 같은 값이 되도록 소수점 7자리로 반올림
    return np.round(Z / z_max, 7).ravel(), z_max


def make_terrain_xml():
    xs, Z = height_grid()
    z_max = float(Z.max())
    elevation = " ".join(f"{v:.7f}" for v in (Z / z_max)[::-1].ravel())
    asset_xml = f"""
    <hfield name="mountain_terrain" nrow="{NY}" ncol="{NX}"
            size="12 2 {z_max} 0.1" elevation="{elevation}"/>
    """
    ground_xml = """
    <geom name="floor" type="hfield" hfield="mountain_terrain" pos="10 0 0"
          rgba=".43 .35 .24 1" friction="1 .005 .0001"/>
    """
    # 차선(보이기만 함): 모델을 만들 때의 지형 기준
    lane_x = np.linspace(0, 20, 801)
    lane_z = np.interp(lane_x, xs, Z[NY // 2]) + 0.005
    lane = [f'<geom name="lane_{i}" type="capsule" fromto="{lane_x[i]} 0 {lane_z[i]} '
            f'{lane_x[i+1]} 0 {lane_z[i+1]}" size=".009" rgba=".15 .85 .25 1" '
            f'contype="0" conaffinity="0"/>' for i in range(len(lane_x) - 1)]
    return asset_xml, ground_xml + "\n".join(lane)
