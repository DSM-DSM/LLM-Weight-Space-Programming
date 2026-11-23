# -*- coding: utf-8 -*-
"""Atari Breakout 像素编码器：210x160x3 RGB 单帧 -> 10x10x6 = 600 维语义网格。

设计目标
--------
与 MinAtar 实验的网络输入维度完全一致（600 维），因此 600->32->32->4 的网络结构
可以照搬，只是输出从 6 个动作改成 4 个（NOOP/FIRE/RIGHT/LEFT）。

六通道定义（本文件为像素路线的核心实现）
--------------------------------------
ch0 挡板      : 只允许写在场地下两行（网格第 8、9 行）；实测挡板像素行 189..192
                全部落在第 9 行，故实际是第 9 行；第 8 行恒零（见下方「行映射」）
ch1 球        : 球占据的网格格 = 1
ch2 砖块      : 真实 6 行 x 18 列砖块阵列按「像素面积占比」压到 10x10
ch3 球轨迹    : 上一帧球所在格（需要状态，用 AtariEncoder 类）
ch4 挡板列灰阶: 整平面填 挡板网格列号 / 9（MinAtar 的 gauge 通道思想，见文档说明）
ch5 球列灰阶  : 整平面填 球网格列号 / 9；球不在场时整平面为 0

几何常量全部来自实测（见 atari_encoder.json 的 geometry 段）
--------------------------------------------------------
    观测        (210,160,3) uint8，单帧，未堆叠
    场地内部    行 17..188，列 8..151（四周是灰色墙 (142,142,142)：上墙行 17..31，
                左右墙各 8 列 0..7 / 152..159，底部装饰块在列 0..7 与 152..159）
    砖块带      行 57..92 = 6 行 x 6 像素；列 8..151 = 18 格 x 8 像素
    挡板        行 189..192（4 行），宽 16 像素，贴右墙时被右墙裁到 8..15 像素
    球          2 宽 x 4 高像素

关于球的颜色（本编码器最关键的一条实测结论）
------------------------------------------------
Atari 2600 的球对象与场地（playfield）共用颜色寄存器 COLUPF，所以球的渲染颜色 = 它
当前所在扫描线的场地颜色：
  * 球在砖块带（行 57..92）内时，被画成该行砖块的颜色 —— 与砖块同色，肉眼区分不出；
  * 球在砖块带以下时，场地颜色是红 (200,72,72) —— 与挡板同色（挡板是 sprite，同样是红）。
因此**不能**只按"红色 2x4 小块"找球，必须：
  (1) 先按 8x6 对齐 cell 判定砖块在场/空缺（砖块只有整块存在与整块消失两种状态）；
  (2) 在前景（非黑、非灰墙）里扣掉在場砖块的整块矩形；
  (3) 残下的 2x4 小块才是球 —— 不管它是红还是某行砖色。
球整个压在仍存在的砖块下面时（碰撞前一帧）像素上完全看不见，只能靠"可见部分高度不足
4 行 + 相邻方向有砖块"把被遮的 1~3 行补回来（见 detect_ball 的遮挡推断）。

另外两条实测标定（detect_ball 里都标了依据）：
  * 球贴砖块带下沿时，球上方会多出一行与砖块同色的渲染残留（连通块高 5 行），去掉即球本体；
  * 球矩形整个落在砖块带（行 57..92）内时，渲染位置比 RAM 推导的像素位置高 1 行，
    检测里补 +1 行（132/132 帧一致）。

坐标映射（本文件的选择，报告里有理由）
------------------------------------
    grid_row = clip((y - 17) // 18, 0, 9)      # 行 17..196 共 180 行 -> 10 行，18 px/行
    grid_col = clip((x - 8) * 10 // 144, 0, 9) # 列 8..151 共 144 列 -> 10 列，14.4 px/列

    选「场地内部到 0..9 的整除映射」而不是任务书举例的 x*10//160：
    x*10//160 会把列 0..7 与 152..159 这两条墙也算进网格，实际可玩列 8..151 只能覆盖
    网格列 0..9 中的 0.05..9.44，边缘列含大面积死区；而 144/10 = 14.4 px 恰好约等于
    挡板宽度 16 px 的 1 格，挡板通常落在 1~2 格、球恰好 1 格，语义最干净。
    整除（floor）而不是四舍五入：保证每个像素只属于唯一一格，砖块格边界（8 px）
    与网格边界（14.4 px）不会产生二义性，也便于用 bincount 做面积占比。

用法
----
    from atari_encode import AtariEncoder, encode_flat
    enc = AtariEncoder()
    x6 = enc.encode(obs)        # (10,10,6) float32，同时更新球轨迹历史
    x600 = enc.flatten(obs)     # (600,) float32
    d = enc.detect(obs)         # {'ball': {...}|None, 'paddle': {...}|None, 'bricks': (6,18) bool}

    enc.reset()                 # 每局开始调用，清空球轨迹
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- 颜色与几何常量
# 这些都是实测值（atari_encoder.json -> geometry / validation 有对应证据）
BALL_COLOR = (200, 72, 72)          # 球与挡板同色：红 (200,72,72)
WALL_COLOR = (142, 142, 142)        # 墙与比分字体：灰
BRICK_ROW_COLORS = (                # 砖块 6 行，自上而下的颜色
    (200, 72, 72),                  # 第 0 行（最上）与球同色 —— 这是本编码器最棘手的一处
    (198, 108, 58),
    (180, 122, 48),
    (162, 162, 42),
    (72, 160, 72),
    (66, 72, 200),
)

FIELD_ROW_LO, FIELD_ROW_HI = 17, 188     # 场地内部行范围（含砖块带与球活动区）
FIELD_COL_LO, FIELD_COL_HI = 8, 151      # 场地内部列范围
PAD_ROW_LO, PAD_ROW_HI = 189, 192        # 挡板像素行
PAD_SCAN_ROW_LO, PAD_SCAN_ROW_HI = 192, 192  # 挡板检测只看最后一排像素（球最高可到行 191）
PAD_WIDTH_MAX = 16                       # 挡板标准宽度
BRICK_ROW_LO = 57                        # 砖块带起始行
BRICK_ROW_H = 6                          # 每行砖块 6 px 高
BRICK_COL_LO = 8                         # 砖块带起始列
BRICK_CELL_W = 8                         # 每块砖 8 px 宽
BRICK_N_ROW, BRICK_N_COL = 6, 18

N_ROW, N_COL, N_CH = 10, 10, 6
FLAT_DIM = N_ROW * N_COL * N_CH

# 网格化：行 17..196 -> 0..9（18 px/行），列 8..151 -> 0..9（14.4 px/列）
GRID_ROW_OFFSET, GRID_ROW_SPAN = FIELD_ROW_LO, 180      # 17 .. 196
GRID_COL_OFFSET, GRID_COL_SPAN = FIELD_COL_LO, 144      # 8 .. 151

PADDLE_ROWS = (8, 9)   # 通道 0 只允许写在这两行


# ---------------------------------------------------------------- 预计算索引
def _build_cell_index():
    """(210,160) 每像素所属网格格的线性编号 row*10+col（不在场内则为 -1）。"""
    h, w = 210, 160
    rows = np.arange(h)
    cols = np.arange(w)
    gr = (rows - GRID_ROW_OFFSET) * N_ROW // GRID_ROW_SPAN
    gr = np.clip(gr, 0, N_ROW - 1)
    gc = (cols - GRID_COL_OFFSET) * N_COL // GRID_COL_SPAN
    gc = np.clip(gc, 0, N_COL - 1)
    ok_row = (rows >= GRID_ROW_OFFSET) & (rows < GRID_ROW_OFFSET + GRID_ROW_SPAN)
    ok_col = (cols >= GRID_COL_OFFSET) & (cols <= FIELD_COL_HI)
    idx = np.where(ok_row[:, None] & ok_col[None, :],
                   gr[:, None] * N_COL + gc[None, :], -1)
    return idx.astype(np.int32)


CELL_IDX = _build_cell_index()                       # (210,160) int32
_CELL_FLAT = CELL_IDX.reshape(-1)
_CELL_VALID = _CELL_FLAT >= 0
_CELL_VALID_IDX = _CELL_FLAT[_CELL_VALID]            # 场内像素的格编号
_CELL_TOTAL = np.bincount(_CELL_VALID_IDX, minlength=N_ROW * N_COL).astype(np.float32)
_CELL_TOTAL[_CELL_TOTAL == 0] = 1.0                  # 防零除（每格都有像素，这里只是保险）


def pixels_to_grid(values):
    """把 (210,160) 的像素级数值按「面积占比」压成 (10,10)。

    values 可以是 bool（砖块掩码）或 float（例如危险带强度）。
    返回 (10,10) float32，每格 = 该格内像素值之和 / 该格像素总数。
    """
    v = np.asarray(values, dtype=np.float32).reshape(-1)
    acc = np.bincount(_CELL_VALID_IDX, weights=v[_CELL_VALID], minlength=N_ROW * N_COL)
    return (acc / _CELL_TOTAL).astype(np.float32).reshape(N_ROW, N_COL)


def map_row(y):
    """像素行 -> 网格行（0..9），越界夹紧。"""
    return int(np.clip((y - GRID_ROW_OFFSET) * N_ROW // GRID_ROW_SPAN, 0, N_ROW - 1))


def map_col(x):
    """像素列 -> 网格列（0..9），越界夹紧。"""
    return int(np.clip((x - GRID_COL_OFFSET) * N_COL // GRID_COL_SPAN, 0, N_COL - 1))


# ---------------------------------------------------------------- 单帧检测
def _runs(mask_1d, offset=0):
    """一维布尔数组的连续 True 段，返回 [(start_abs, end_abs)]。"""
    idx = np.nonzero(mask_1d)[0]
    if idx.size == 0:
        return []
    out = []
    s = p = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i == p + 1:
            p = i
        else:
            out.append((s + offset, p + offset))
            s = p = i
    out.append((s + offset, p + offset))
    return out


def _label(mask):
    """4-连通标记（纯 numpy，避免依赖 scipy）。返回 [(row0,row1,col0,col1,area)]。"""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for r0 in range(h):
        row = mask[r0]
        if not row.any():
            continue
        for c0 in np.nonzero(row)[0]:
            c0 = int(c0)
            if seen[r0, c0]:
                continue
            stack = [(r0, c0)]
            seen[r0, c0] = True
            rmin = rmax = r0
            cmin = cmax = c0
            area = 0
            while stack:
                r, c = stack.pop()
                area += 1
                if r < rmin:
                    rmin = r
                if r > rmax:
                    rmax = r
                if c < cmin:
                    cmin = c
                if c > cmax:
                    cmax = c
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
            comps.append((rmin, rmax, cmin, cmax, area))
    return comps


def detect_bricks(obs):
    """真实 6x18 砖块阵列：每块砖 8x6 像素，颜色按行给定。

    返 bool (6,18)：块内该行颜色像素数 >= 24（48 的一半）即存在。
    砖块要么整块存在要么整块消失（实测无「半块砖」），所以阈值很安全。
    """
    o = np.asarray(obs)
    present = np.zeros((BRICK_N_ROW, BRICK_N_COL), dtype=bool)
    for r in range(BRICK_N_ROW):
        r0 = BRICK_ROW_LO + r * BRICK_ROW_H
        color = np.array(BRICK_ROW_COLORS[r], dtype=o.dtype)
        band = np.all(o[r0:r0 + BRICK_ROW_H] == color, axis=2)
        for c in range(BRICK_N_COL):
            c0 = BRICK_COL_LO + c * BRICK_CELL_W
            present[r, c] = band[:, c0:c0 + BRICK_CELL_W].sum() >= 24
    return present


def bricks_to_pixel_mask(present):
    """把 6x18 布尔砖块阵列还原成 (210,160) 像素掩码（只覆盖砖块带）。"""
    mask = np.zeros((210, 160), dtype=bool)
    for r in range(BRICK_N_ROW):
        r0 = BRICK_ROW_LO + r * BRICK_ROW_H
        for c in range(BRICK_N_COL):
            if present[r, c]:
                c0 = BRICK_COL_LO + c * BRICK_CELL_W
                mask[r0:r0 + BRICK_ROW_H, c0:c0 + BRICK_CELL_W] = True
    return mask


def detect_paddle(obs):
    """挡板：场地内最宽的红色水平游程。

    只看行 192（挡板最后一排像素）：球 4 px 高、落到底时最低一行可以到行 191，
    球与挡板同色，把 189~191 任何一行算进来都会在球贴板时把游程往左/右多算 1~2 px
    （实测 200 局里 5 帧 -> 改用 192 后 0 帧）。挡板本身 4 行高，用最后一排足够。

    返回 {'left','right','width','center','grid_col'} 或 None。
    贴右墙时被裁窄（最窄 8 px），但左沿始终精确 —— 左沿就是 RAM[72]-47。
    """
    o = np.asarray(obs)
    band = np.all(o[PAD_SCAN_ROW_LO:PAD_SCAN_ROW_HI + 1] == np.array(BALL_COLOR, dtype=o.dtype), axis=2)
    cols = np.zeros(160, dtype=bool)
    cols[FIELD_COL_LO:FIELD_COL_HI + 1] = band[:, FIELD_COL_LO:FIELD_COL_HI + 1].any(axis=0)
    rr = _runs(cols)
    if not rr:
        return None
    left, right = max(rr, key=lambda t: t[1] - t[0])
    return {
        "left": int(left),
        "right": int(right),
        "width": int(right - left + 1),
        "center": float((left + right) / 2.0),
        "grid_col": map_col(int((left + right) // 2)),
    }


def _fg_mask(o):
    """前景 = 非黑、非灰墙。灰 (142,142,142) 只属于墙与比分字体。"""
    black = np.all(o == 0, axis=2)
    gray = np.all(o == WALL_COLOR, axis=2)
    return ~black & ~gray


def _cov(mask, r0, r1, c0, c1):
    """矩形 [r0..r1]x[c0..c1] 是否全部落在 mask 内（越界算不覆盖）。"""
    if r0 < 0 or c0 < 0 or r1 >= mask.shape[0] or c1 >= mask.shape[1]:
        return False
    return bool(mask[r0:r1 + 1, c0:c1 + 1].all())


def detect_ball(obs, bricks=None):
    """球：场地内 2x4 的连通小块，先用砖块 cell 扣掉砖块，再找连通块。

    为什么不能只找红色：球与砖块共用颜色寄存器，进砖块带后球被画成该行砖色（详见
    模块文档「关于球的颜色」）。找不到时返回 None —— 这是"球完全被遮住"（藏在墙后
    或整个压在仍存在的砖块下面），像素上确实不可见，不做无根据的填补。

    遮挡推断：球若只露出 1~3 行，则缺的行一定贴在砖块一侧；若上方被砖块覆盖则球矩形
    上移，下方覆盖则下移。宽度同理（球 2 px，缺 1 列时补到被砖块覆盖的那一侧）。

    返回 {'left','right','top','bottom','w','h','area','center_x','center_y',
          'grid_row','grid_col','occluded_top','occluded_bottom','occluded_side'} 或 None。
    """
    o = np.asarray(obs)
    if bricks is None:
        bricks = detect_bricks(o)
    brick_mask = bricks_to_pixel_mask(bricks)
    cand = _fg_mask(o) & ~brick_mask
    field = np.zeros(cand.shape, dtype=bool)
    field[FIELD_ROW_LO:FIELD_ROW_HI + 1, FIELD_COL_LO:FIELD_COL_HI + 1] = True
    cand &= field

    best = None
    for (r0, r1, c0, c1, area) in _label(cand):
        h, w = r1 - r0 + 1, c1 - c0 + 1
        # 球体是 2x4；砖块是 8x6。h 允许到 5：球贴着砖块带下沿时，球上方会多出一行
        # 与砖块同色的渲染残留（实测 148/24906 帧），去掉这一行就是球本体。
        if h <= 5 and w <= 3 and area <= 12:
            if best is None or (area, r0) > (best[4], best[0]):
                best = (r0, r1, c0, c1, area)
    if best is None:
        return None
    r0, r1, c0, c1, area = best
    ghost_top = False
    if (r1 - r0 + 1) == 5:
        r0 += 1
        ghost_top = True
    top, bottom, left, right = r0, r1, c0, c1
    occ_top = occ_bot = occ_side = False

    # 高度不足 4 行：缺的行要么贴在砖块一侧，要么被「挡板带起点 189」截掉
    if (r1 - r0 + 1) < 4:
        miss = 4 - (r1 - r0 + 1)
        above = _cov(brick_mask, r0 - miss, r0 - 1, c0, c1)
        below = _cov(brick_mask, r1 + 1, r1 + miss, c0, c1)
        if above and not below:
            top, occ_top = r0 - miss, True
        elif below and not above:
            bottom, occ_bot = r1 + miss, True
        elif above and below:
            top, occ_top = r0 - miss, True      # 两侧都被砖块盖住：默认向上，标记不可判定
            occ_bot = True
        else:
            # 两侧都没有砖块：只可能是被场地底边（行 189 起是挡板带）截断，球体向下延伸
            bottom = r1 + miss
    # 宽度不足 2 列：缺的列只可能在砖块一侧（贴墙裁剪时可见沿本来就只有 1 列，保持不动）
    if (c1 - c0 + 1) < 2:
        left_cov = (c0 - 1 >= FIELD_COL_LO) and _cov(brick_mask, top, top + 3, c0 - 1, c0 - 1)
        right_cov = (c1 + 1 <= FIELD_COL_HI) and _cov(brick_mask, top, top + 3, c1 + 1, c1 + 1)
        if left_cov and not right_cov:
            left, occ_side = c0 - 1, True
        elif right_cov and not left_cov:
            right, occ_side = c1 + 1, True
        elif left_cov and right_cov:
            left, occ_side = c0 - 1, "ambiguous"   # 两侧都被砖块盖住：按左沿补，标记不可判定

    # 砖块带内的渲染标定：球矩形整个落在砖块带（行 57..92）内时，实测渲染位置比
    # RAM 推导的像素位置高 1 行（132/132 帧一致，见 atari_encoder.json 的 calibration），
    # 这里补 +1 行。
    band_shift = False
    band_lo, band_hi = BRICK_ROW_LO, BRICK_ROW_LO + BRICK_ROW_H * BRICK_N_ROW - 1
    if top >= band_lo and top + 3 <= band_hi:
        top += 1
        band_shift = True
    bottom = top + 3

    return {
        "left": int(left), "right": int(right), "top": int(top), "bottom": int(bottom),
        "w": int(right - left + 1), "h": int(bottom - top + 1), "area": int(area),
        "center_x": float((left + right) / 2.0), "center_y": float((top + bottom) / 2.0),
        "grid_row": map_row(int((top + bottom) // 2)),
        "grid_col": map_col(int((left + right) // 2)),
        "occluded_top": bool(occ_top), "occluded_bottom": bool(occ_bot),
        "occluded_side": occ_side, "ghost_row_stripped": ghost_top,
        "band_shift_applied": band_shift,
    }


def detect(obs):
    """一次拿到球/挡板/砖块，供校验脚本与编码器共用。"""
    o = np.asarray(obs)
    bricks = detect_bricks(o)
    return {
        "ball": detect_ball(o, bricks),
        "paddle": detect_paddle(o),
        "bricks": bricks,
        "bricks_left": int(bricks.sum()),
    }


# ---------------------------------------------------------------- 编码
def encode_one(obs, bricks=None, paddle=None, ball=None):
    """无状态编码：不给球轨迹历史（通道 3 全零）。返回 (10,10,6) float32。"""
    o = np.asarray(obs)
    if o.shape != (210, 160, 3):
        raise ValueError(f"obs 形状应为 (210,160,3)，实际 {o.shape}")
    if bricks is None:
        bricks = detect_bricks(o)
    if paddle is None:
        paddle = detect_paddle(o)
    if ball is None:
        ball = detect_ball(o, bricks)

    out = np.zeros((N_ROW, N_COL, N_CH), dtype=np.float32)

    # ch0 挡板：只写场地下两行；实测挡板落在第 9 行
    if paddle is not None:
        r = map_row((PAD_ROW_LO + PAD_ROW_HI) // 2)
        if r not in PADDLE_ROWS:
            r = PADDLE_ROWS[-1]
        c_lo, c_hi = map_col(paddle["left"]), map_col(paddle["right"])
        out[r, c_lo:c_hi + 1, 0] = 1.0

    # ch2 砖块：像素面积占比
    out[:, :, 2] = pixels_to_grid(bricks_to_pixel_mask(bricks))

    # ch1 球 / ch5 球列灰阶
    if ball is not None:
        out[ball["grid_row"], ball["grid_col"], 1] = 1.0
        out[:, :, 5] = float(ball["grid_col"]) / float(N_COL - 1)

    # ch4 挡板列灰阶（gauge：整平面同一个灰度 = 列号/9）
    if paddle is not None:
        out[:, :, 4] = float(paddle["grid_col"]) / float(N_COL - 1)

    return out


class AtariEncoder:
    """带球轨迹状态（通道 3 = 上一帧球所在格）的编码器。每局开始调用 reset()。"""

    def __init__(self):
        self.prev_ball = None
        self.frames = 0

    def reset(self):
        self.prev_ball = None
        self.frames = 0

    def detect(self, obs):
        return detect(obs)

    def encode(self, obs):
        """(210,160,3) -> (10,10,6) float32，并更新球轨迹历史。"""
        d = detect(obs)
        x = encode_one(obs, d["bricks"], d["paddle"], d["ball"])
        # ch3 球轨迹：上一帧球所在格（不是本帧；本帧信息已在 ch1）
        if self.prev_ball is not None:
            r, c = self.prev_ball
            x[r, c, 3] = 1.0
        self.prev_ball = None if d["ball"] is None else (d["ball"]["grid_row"], d["ball"]["grid_col"])
        self.frames += 1
        return x

    def flatten(self, obs):
        """直接给网络用的 600 维输入（float32，行优先、通道最内层）。"""
        return self.encode(obs).reshape(-1)


def encode_flat(obs, prev_ball=None):
    """函数式接口（无状态）：返回 (600,) float32；prev_ball=(row,col) 时填通道 3。"""
    x = encode_one(obs)
    if prev_ball is not None:
        r, c = prev_ball
        x[r, c, 3] = 1.0
    return x.reshape(-1)


# ---------------------------------------------------------------- 自检
def _self_check():
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/Breakout-v5")
    enc = AtariEncoder()
    obs, info = env.reset(seed=0)
    enc.reset()
    x = enc.encode(obs)
    print("obs", obs.shape, obs.dtype, "-> encode", x.shape, x.dtype,
          "flat", x.reshape(-1).shape, "sum", float(x.sum()))
    d = enc.detect(obs)
    print("reset detect: ball", d["ball"], "paddle", d["paddle"], "bricks", d["bricks_left"])
    # 发球并走几步，确认球出现
    for t in range(6):
        obs, r, term, trunc, info = env.step(1 if t == 0 else 0)
        d = enc.detect(obs)
        x = enc.encode(obs)
        ram = np.asarray(env.unwrapped.ale.getRAM())
        ball_px = None if d["ball"] is None else (d["ball"]["left"], d["ball"]["top"])
        truth = None if ram[101] + 9 < 17 or ram[101] + 9 > 188 else (
            int(ram[99]) - 49, int(ram[101]) + 9)
        print(f"t={t} ball_px={ball_px} ram_truth={truth} pad={None if d['paddle'] is None else d['paddle']['left']}"
              f" ram72={int(ram[72])} ch_nonzero={[int((x[:, :, c] > 0).sum()) for c in range(6)]}")
    env.close()


if __name__ == "__main__":
    _self_check()
