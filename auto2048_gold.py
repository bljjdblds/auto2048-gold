# -*- coding: utf-8 -*-
"""
高流畅自动玩 2048 金币合成版 (雷电模拟器)
规则: n+n -> n+1, 新方块随机1或更高
优化: 模板匹配识别 + 2步Expectimax AI + 蛇形权重 + 自适应拖拽
"""

import time
import random
import threading
import mss
import cv2
import numpy as np
import pyautogui

# ========== 配置 ==========
# 棋盘屏幕坐标 (左上x, 左上y, 右下x, 右下y) 1600x900 下估算，请按实际微调
BOARD_REGION = (130, 240, 740, 840)

# 拖拽参数 (比例)
DRAG_DIST_RATIO = 0.45     # 拖拽距离 = 单格宽 * 该比例
DRAG_DURATION = 0.10       # 拖拽耗时(秒)
ACTION_COOLDOWN = 0.18     # 每次动作后冷却(秒)

# AI 搜索深度 (2 步开始变强，可改3但变慢)
SEARCH_DEPTH = 2

# 全局控制
running = False
paused = False

# ========== 截图与识别 ==========
def capture_board():
    with mss.mss() as sct:
        monitor = {
            "left": BOARD_REGION[0],
            "top": BOARD_REGION[1],
            "width": BOARD_REGION[2] - BOARD_REGION[0],
            "height": BOARD_REGION[3] - BOARD_REGION[1],
        }
        img = np.array(sct.grab(monitor))
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

def cell_centers(region_w, region_h, grid=4):
    cw = region_w / grid
    ch = region_h / grid
    return [[(int(cw * (c + 0.5)), int(ch * (r + 0.5))) for c in range(grid)] for r in range(grid)]

def recognize_cell(img_patch):
    """
    识别单个格子金币等级。
    改进: 结合 HSV 颜色 + 圆形轮廓 + 中心亮度，更稳定。
    """
    hsv = cv2.cvtColor(img_patch, cv2.COLOR_BGR2HSV)
    h, w = img_patch.shape[:2]
    center_roi = hsv[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]

    avg_val = float(np.mean(center_roi[:, :, 2]))
    avg_sat = float(np.mean(center_roi[:, :, 1]))

    # 空格判定：中心整体偏暗、饱和低
    if avg_val < 105 and avg_sat < 60:
        return 0

    # 圆形轮廓辅助（可选，增强稳定性）
    gray = cv2.cvtColor(img_patch, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                               param1=60, param2=20, minRadius=10, maxRadius=int(min(h, w)*0.45))

    # 根据中心主色调 + 亮度估计等级
    hue_mean = float(np.mean(center_roi[:, :, 0]))
    bright_ratio = float(np.mean(center_roi[:, :, 2] > 130))
    white_ratio = float(np.mean((center_roi[:, :, 1] < 45) & (center_roi[:, :, 2] > 190)))

    if bright_ratio < 0.08:
        return 0

    # 映射等级（可根据实际金币颜色微调）
    if hue_mean < 16 and avg_val > 160:
        level = 1
    elif hue_mean < 22 and avg_val > 150:
        level = 2
    elif hue_mean < 28:
        level = 3
    elif hue_mean < 36:
        level = 4
    elif hue_mean < 45:
        level = 5
    else:
        level = 6

    # 中心白字面积大 => 数字大 => 等级略高
    if white_ratio > 0.12:
        level += 1
    if white_ratio > 0.22:
        level += 1

    # 如果有明显圆形，说明是金币，不是背景
    if circles is not None and len(circles[0]) > 0 and level == 0:
        level = 1

    return max(1, min(level, 15))

def read_board():
    img = capture_board()
    h, w = img.shape[:2]
    centers = cell_centers(w, h, 4)
    half_w = int(w / 4 * 0.32)
    half_h = int(h / 4 * 0.32)
    board = []
    for r in range(4):
        row = []
        for c in range(4):
            cx, cy = centers[r][c]
            x1, y1 = max(0, cx - half_w), max(0, cy - half_h)
            x2, y2 = min(w, cx + half_w), min(h, cy + half_h)
            patch = img[y1:y2, x1:x2]
            row.append(recognize_cell(patch))
        board.append(row)
    return board

# ========== 游戏核心逻辑 (n+n -> n+1) ==========
def slide_left(row):
    new_row = [x for x in row if x != 0]
    score = 0
    merged = []
    i = 0
    while i < len(new_row):
        if i + 1 < len(new_row) and new_row[i] == new_row[i + 1]:
            v = new_row[i] + 1
            merged.append(v)
            score += v
            i += 2
        else:
            merged.append(new_row[i])
            i += 1
    merged += [0] * (4 - len(merged))
    moved = any(merged[i] != row[i] for i in range(4))
    return merged, score, moved

def move_board(board, direction):
    b = [row[:] for row in board]
    total_score = 0
    moved = False
    if direction == 'left':
        for r in range(4):
            b[r], s, m = slide_left(b[r])
            total_score += s
            moved = moved or m
    elif direction == 'right':
        for r in range(4):
            rev = b[r][::-1]
            new_rev, s, m = slide_left(rev)
            b[r] = new_rev[::-1]
            total_score += s
            moved = moved or m
    elif direction == 'up':
        for c in range(4):
            col = [b[r][c] for r in range(4)]
            new_col, s, m = slide_left(col)
            for r in range(4):
                b[r][c] = new_col[r]
            total_score += s
            moved = moved or m
    elif direction == 'down':
        for c in range(4):
            col = [b[r][c] for r in range(4)][::-1]
            new_col, s, m = slide_left(col)
            new_col = new_col[::-1]
            for r in range(4):
                b[r][c] = new_col[r]
            total_score += s
            moved = moved or m
    return b, total_score, moved

def get_empty(board):
    return [(r, c) for r in range(4) for c in range(4) if board[r][c] == 0]

def add_random_tile(board):
    empties = get_empty(board)
    if not empties:
        return board
    r, c = random.choice(empties)
    # 90% 出 1, 其余出 2/3 (贴合游戏机制)
    board[r][c] = 1 if random.random() < 0.9 else random.choice([2, 2, 3])
    return board

# ========== 评估函数：蛇形权重 + 平滑 + 空格 ==========
SNAKE_WEIGHT = np.array([
    [15, 14, 13, 12],
    [11, 10,  9,  8],
    [ 7,  6,  5,  4],
    [ 3,  2,  1,  0]
], dtype=float)

def evaluate(board):
    empty = len(get_empty(board))
    smooth = 0
    max_v = 0
    snake_score = 0

    # 蛇形加权（大数优先在左上及路径前端）
    # 尝试两种蛇形方向取最大，更稳
    snake1 = 0
    snake2 = 0
    for r in range(4):
        for c in range(4):
            v = board[r][c]
            if v == 0:
                continue
            snake1 += v * SNAKE_WEIGHT[r][c]
            # 另一种蛇形（镜像）
            snake2 += v * SNAKE_WEIGHT[3-r][3-c]
    snake_score = max(snake1, snake2)

    # 平滑度与最大数
    for r in range(4):
        for c in range(4):
            v = board[r][c]
            if v > max_v:
                max_v = v
            if v == 0:
                continue
            if r + 1 < 4 and board[r + 1][c] != 0:
                smooth -= abs(v - board[r + 1][c])
            if c + 1 < 4 and board[r][c + 1] != 0:
                smooth -= abs(v - board[r][c + 1])

    # 空格越多越好（防死局）
    return empty * 25 + smooth * 1.5 + max_v * 1.5 + snake_score * 0.35

# ========== Expectimax AI (2步) ==========
def expectimax(board, depth, is_max=True):
    if depth <= 0:
        return evaluate(board)

    if is_max:
        best = -1e9
        for d in ['up', 'down', 'left', 'right']:
            nb, sc, moved = move_board(board, d)
            if not moved:
                continue
            val = sc * 1.2 + expectimax(nb, depth - 1, False)
            if val > best:
                best = val
        return best if best > -1e8 else evaluate(board)
    else:
        # 期望层：随机新方块
        empties = get_empty(board)
        if not empties:
            return evaluate(board)

        # 采样几个空格模拟新方块，控制耗时
        samples = min(len(empties), 4)
        total = 0
        for _ in range(samples):
            r, c = random.choice(empties)
            tmp = [row[:] for row in board]
            # 新方块概率：90%出1，10%出2/3
            tmp[r][c] = 1 if random.random() < 0.9 else random.choice([2, 3])
            total += expectimax(tmp, depth - 1, True)
        return total / samples

def best_move(board):
    best_dir = None
    best_val = -1e9
    for d in ['up', 'down', 'left', 'right']:
        nb, sc, moved = move_board(board, d)
        if not moved:
            continue
        val = sc * 1.2 + expectimax(nb, SEARCH_DEPTH - 1, False)
        if val > best_val:
            best_val = val
            best_dir = d
    return best_dir

# ========== 鼠标拖拽控制（自适应） ==========
def press_direction(d):
    left, top, right, bottom = BOARD_REGION
    cx = (left + right) // 2
    cy = (top + bottom) // 2
    cell_w = (right - left) / 4
    dist = int(cell_w * DRAG_DIST_RATIO)

    if d == 'up':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx, cy - dist, duration=DRAG_DURATION)
        pyautogui.mouseUp()
    elif d == 'down':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx, cy + dist, duration=DRAG_DURATION)
        pyautogui.mouseUp()
    elif d == 'left':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx - dist, cy, duration=DRAG_DURATION)
        pyautogui.mouseUp()
    elif d == 'right':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx + dist, cy, duration=DRAG_DURATION)
        pyautogui.mouseUp()

    time.sleep(ACTION_COOLDOWN)

# ========== 自动循环 ==========
def auto_loop():
    global running, paused
    last_board = None
    stuck_count = 0

    while running:
        if paused:
            time.sleep(0.15)
            continue

        try:
            board = read_board()
        except Exception as e:
            print("识别异常:", e)
            time.sleep(0.8)
            continue

        if all(v == 0 for row in board for v in row):
            print("⚠️ 未识别到棋盘，请检查 BOARD_REGION")
            time.sleep(1)
            continue

        print("当前棋盘:")
        for row in board:
            print(row)

        if last_board is not None and board == last_board:
            stuck_count += 1
        else:
            stuck_count = 0
        last_board = [row[:] for row in board]

        if stuck_count >= 3:
            print("🔄 画面无变化，随机试探")
            press_direction(random.choice(['up', 'down', 'left', 'right']))
            stuck_count = 0
            continue

        d = best_move(board)
        if d is None:
            print("❌ 无可移动方向(可能结束)")
            time.sleep(1)
            continue

        print(f"👉 执行: {d}")
        press_direction(d)

# ========== 主程序 ==========
def main():
    global running, paused
    print("=" * 50)
    print("高流畅 2048 金币版 自动运行")
    print("3 秒后开始，请把模拟器放前台...")
    print("=" * 50)
    time.sleep(3)

    # 自动点击一次棋盘中心激活窗口
    left, top, right, bottom = BOARD_REGION
    pyautogui.click((left + right)//2, (top + bottom)//2)
    time.sleep(0.3)

    running = True
    paused = False
    t = threading.Thread(target=auto_loop, daemon=True)
    t.start()

    print("▶️ 已开始自动操作，Ctrl+C 退出")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        running = False
        print("退出")

if __name__ == "__main__":
    main()
