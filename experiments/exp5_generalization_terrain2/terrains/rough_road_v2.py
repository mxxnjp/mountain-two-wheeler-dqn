
import numpy as np

# 산악지형 설정
X_MIN, X_MAX = -2.0, 22.0
Y_MIN, Y_MAX = -2.0, 2.0

NX = 481
NY = 81

# 지형 난이도
HILL_HEIGHT = 0.075
ROUGH_HEIGHT = 0.012
SIDE_HEIGHT = 0.025



def terrain_height(x, y):

    # 출발 지점은 평평하게 유지
    t = np.clip((x - 0.4) / 0.8, 0, 1)
    envelope = t**2 * (3 - 2*t)

    # 모형 2: 언덕의 간격과 위치 변경
    hills = HILL_HEIGHT * (
        1 - np.cos(
            2 * np.pi * x / 3.2
            + 0.35 * np.sin(2 * np.pi * x / 5.0)
            + 0.6
        )
    )

    # 모형 2: 작은 노면 굴곡 변경
    roughness = ROUGH_HEIGHT * (
        1 + np.sin(
            2 * np.pi * x / 0.9 - 3*y + 1.2
        )
    )

    # 모형 2: 좌우 비대칭 지형 변경
    sideways = SIDE_HEIGHT * (
        1 + np.sin(
            2 * np.pi * x / 2.4 - 4*y + 0.8
        )
    )

    # 도로 주변 산악지형
    mountain_sides = (
        0.30
        * (1 - np.exp(-(y / 0.85)**2))
        * (0.6 + 0.4 * np.sin(x * 1.5 + 1.0)**2)
    )

    return envelope * (
        hills
        + roughness
        + sideways
        + mountain_sides
    )


def make_terrain_xml():

    xs = np.linspace(X_MIN, X_MAX, NX)
    ys = np.linspace(Y_MIN, Y_MAX, NY)

    X, Y = np.meshgrid(xs, ys)

    Z = terrain_height(X, Y)

    z_max = float(Z.max())

    # MuJoCo 높이 필드 데이터
    heights = Z / z_max

    elevation = " ".join(
        f"{v:.7f}"
        for v in heights[::-1].ravel()
    )

    asset_xml = f"""
    <hfield name="mountain_terrain"
            nrow="{NY}"
            ncol="{NX}"
            size="12 2 {z_max} 0.1"
            elevation="{elevation}"/>
    """

    # 평평한 바닥 대신 연속적인 산악지형
    ground_xml = """
    <geom name="floor"
          type="hfield"
          hfield="mountain_terrain"
          pos="10 0 0"
          rgba=".43 .35 .24 1"
          friction="1 .005 .0001"/>
    """

    # 지형 표면을 따라 이어지는 차선
    lane = []

    center_height = Z[NY // 2]

    lane_x = np.linspace(0, 20, 801)

    lane_z = np.interp(
        lane_x, xs, center_height
    ) + 0.005

    for i in range(len(lane_x) - 1):

        x1 = lane_x[i]
        x2 = lane_x[i + 1]

        z1 = lane_z[i]
        z2 = lane_z[i + 1]

        lane.append(f"""
        <geom name="lane_{i}"
              type="capsule"
              fromto="{x1} 0 {z1} {x2} 0 {z2}"
              size=".009"
              rgba=".15 .85 .25 1"
              contype="0"
              conaffinity="0"/>
        """)

    return asset_xml, ground_xml + "\n".join(lane)
