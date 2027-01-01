# -*- coding: utf-8 -*-
"""
自动识别 + 自动玩 雷电模拟器 2048 变体（金币合成）
规则: n + n -> n+1  (1+1=2, 2+2=3, ...)
新方块: 每次移动后随机出现 1 或其他等级
分辨率: 1600x900 (可按需调整区域)
"""


import time
import random
import threading
import keyboard
import mss
import cv2
import numpy as np
import pyautogui

# ========== 分辨率与区域配置（1600x900） ==========
SCREEN_W, SCREEN_H = 1600, 900

# 棋盘在屏幕上的 4x4 格子内边距（通过截图估算，可按 F8 预览微调）
# 格式: (left, top, right, bottom)
BOARD_REGION = (130, 240, 740, 840)

# 方向键(或WASD)对应的按键
KEYS = {
    'up': 'up',
    'down': 'down',
    'left': 'left',
    'right': 'right',
}

# 全局控制
running = False
paused = False
TARGET_SCORE = 999999

# ========== 棋盘识别 ==========
def capture_board():
    """截取棋盘区域并返回 BGR 图像"""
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
    """计算每个格子的中心点(相对棋盘区域)"""
    cw = region_w / grid
    ch = region_h / grid
    centers = []
    for r in range(grid):
        row = []
        for c in range(grid):
            cx = int(cw * (c + 0.5))
            cy = int(ch * (r + 0.5))
            row.append((cx, cy))
        centers.append(row)
    return centers

def recognize_cell(img_patch):
    """
    识别单个格子中的金币等级。
    思路:
      1. 空格: 偏暗紫色，圆形边缘不明显
      2. 数字方块: 圆形金色/橙色/红色，中心有白色数字
    由于数字很小且字体特殊，这里用颜色+亮度+圆形检测粗分类，
    再结合“中心是否有亮色数字区域”估计等级。
    返回 0 表示空，1~N 表示等级。
    """
    hsv = cv2.cvtColor(img_patch, cv2.COLOR_BGR2HSV)
    h, w = img_patch.shape[:2]
    center_roi = hsv[int(h*0.3):int(h*0.7), int(w*0.3):int(w*0.7)]
    # 空格背景: 整体偏暗、低饱和、紫蓝色
    avg_sat = np.mean(center_roi[:, :, 1])
    avg_val = np.mean(center_roi[:, :, 2])

    # 金币区域通常比背景亮很多(金色/橙色)
    # 统计中心区域的亮像素比例
    bright_mask = center_roi[:, :, 2] > 120
    bright_ratio = np.mean(bright_mask)
    # 高饱和像素比例(金色)
    sat_mask = center_roi[:, :, 1] > 60
    sat_ratio = np.mean(sat_mask)

    if bright_ratio < 0.08 and avg_val < 110:
        return 0  # 空格

    # 检测圆形金币轮廓，估算颜色 => 等级区间
    # 金色/浅黄 => 低等级(1,2,3)
    # 橙色/红色 => 中高等级(4,5,6+)
    hue_mean = np.mean(center_roi[:, :, 0])  # OpenCV hue 0~179
    # 粗映射: 亮度/颜色越红，等级越高
    # 经验值: 1级最浅黄(hue~25,val高), 2橙黄, 3橙, 4红橙, 5红
    if hue_mean < 18 and avg_val > 150:
        level = 2
    elif hue_mean < 25 and avg_val > 160:
        level = 1
    elif hue_mean < 30:
        level = 3
    elif hue_mean < 40:
        level = 4
    else:
        level = 5
    # 如果中心亮白数字面积大，可能是高等级(大数字更亮)
    white_mask = (center_roi[:, :, 1] < 40) & (center_roi[:, :, 2] > 200)
    if np.mean(white_mask) > 0.15:
        level += 1
    return max(1, level)

def read_board():
    """返回 4x4 二维整数列表"""
    img = capture_board()
    h, w = img.shape[:2]
    centers = cell_centers(w, h, 4)
    # 格子内部采样区域(中心 60% 大小)
    half_w = int(w / 4 * 0.3)
    half_h = int(h / 4 * 0.3)
    board = []
    for r in range(4):
        row = []
        for c in range(4):
            cx, cy = centers[r][c]
            x1 = max(0, cx - half_w)
            y1 = max(0, cy - half_h)
            x2 = min(w, cx + half_w)
            y2 = min(h, cy + half_h)
            patch = img[y1:y2, x1:x2]
            row.append(recognize_cell(patch))
        board.append(row)
    return board

# ========== 游戏逻辑 (n+n -> n+1) ==========
def slide_left(row):
    """向左合并，返回新行、得分、是否移动"""
    new_row = [x for x in row if x != 0]
    score = 0
    merged = []
    i = 0
    while i < len(new_row):
        if i + 1 < len(new_row) and new_row[i] == new_row[i+1]:
            v = new_row[i] + 1   # 规则: n+n -> n+1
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
    """返回 (新棋盘, 得分, 是否有效移动)"""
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

def add_random_tile(board, level=None):
    """模拟新方块出现（可为1或更高等级）"""
    empties = get_empty(board)
    if not empties:
        return board
    r, c = random.choice(empties)
    if level is None:
        # 模拟：90%出现1，其余随机2~3 (按你描述“1或其他等级”)
        level = 1 if random.random() < 0.9 else random.choice([2, 2, 3])
    board[r][c] = level
    return board

def evaluate(board):
    """启发式评分：空格多、大数集中、平滑性好、单调性好"""
    empty = len(get_empty(board))
    smooth = 0
    max_v = 0
    for r in range(4):
        for c in range(4):
            v = board[r][c]
            if v > max_v: max_v = v
            if v == 0: continue
            if r+1 < 4 and board[r+1][c] != 0:
                smooth -= abs(v - board[r+1][c])
            if c+1 < 4 and board[r][c+1] != 0:
                smooth -= abs(v - board[r][c+1])
    # 角部奖励
    corner = 0
    for (r, c) in [(0,0), (0,3), (3,0), (3,3)]:
        corner += board[r][c] * 1.5
    return empty * 20 + smooth * 1.2 + max_v * 1.5 + corner

def best_move(board, lookahead=1):
    """
    搜索最佳方向。
    lookahead=1: 考虑移动后随机新方块的平均评估。
    """
    directions = ['up', 'down', 'left', 'right']
    best = None
    best_score = -1e9
    for d in directions:
        nb, sc, moved = move_board(board, d)
        if not moved:
            continue
        # 对每个可能的新方块位置/等级做期望评估
        empties = get_empty(nb)
        if not empties:
            val = evaluate(nb) + sc
        else:
            total = 0
            samples = min(len(empties) * 2, 8)
            for _ in range(samples):
                tmp = [row[:] for row in nb]
                add_random_tile(tmp)
                total += evaluate(tmp)
            val = total / samples + sc * 1.2
        if val > best_score:
            best_score = val
            best = d
    return best

# ========== 自动控制 ==========
def press_direction(d):
    # 计算棋盘中心点的屏幕坐标
    left, top, right, bottom = BOARD_REGION
    cx = (left + right) // 2
    cy = (top + bottom) // 2
    dist = 120  # 拖拽距离（像素），如果滑动没反应可以改大一点，比如 150

    if d == 'up':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx, cy - dist, duration=0.15)
        pyautogui.mouseUp()
    elif d == 'down':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx, cy + dist, duration=0.15)
        pyautogui.mouseUp()
    elif d == 'left':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx - dist, cy, duration=0.15)
        pyautogui.mouseUp()
    elif d == 'right':
        pyautogui.moveTo(cx, cy)
        pyautogui.mouseDown()
        pyautogui.moveTo(cx + dist, cy, duration=0.15)
        pyautogui.mouseUp()

    time.sleep(0.3)  # 等待游戏动画和新方块生成

def auto_loop():
    global running, paused
    last_board = None
    stuck_count = 0
    while running:
        if paused:
            time.sleep(0.2)
            continue
        board = read_board()
        # 如果识别全是0，可能区域不对
        if all(v == 0 for row in board for v in row):
            print("⚠️ 未识别到棋盘，请检查 BOARD_REGION")
            time.sleep(1)
            continue
        print("当前棋盘:")
        for row in board:
            print(row)

        # 检测是否卡住(连续多次无变化)
        if last_board is not None and board == last_board:
            stuck_count += 1
        else:
            stuck_count = 0
        last_board = [row[:] for row in board]

        if stuck_count > 3:
            print("🔄 画面无变化，尝试随机方向")
            press_direction(random.choice(['up', 'down', 'left', 'right']))
            time.sleep(0.3)
            continue

        d = best_move(board)
        if d is None:
            print("❌ 无可移动方向，可能游戏结束")
            time.sleep(1)
            continue

        print(f"👉 执行: {d}")
        press_direction(d)
        time.sleep(0.05)

# ========== 预览与微调 ==========
def preview():
    """按 F8 截取并显示棋盘识别结果，帮助校准区域"""
    img = capture_board()
    h, w = img.shape[:2]
    centers = cell_centers(w, h, 4)
    half_w = int(w / 4 * 0.3)
    half_h = int(h / 4 * 0.3)
    vis = img.copy()
    for r in range(4):
        for c in range(4):
            cx, cy = centers[r][c]
            x1, y1 = max(0, cx-half_w), max(0, cy-half_h)
            x2, y2 = min(w, cx+half_w), min(h, cy+half_h)
            patch = img[y1:y2, x1:x2]
            v = recognize_cell(patch)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(vis, str(v), (cx-10, cy+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Board Preview (Press any key to close)", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ========== 主程序 ==========
def main():
    global running, paused
    print("=" * 50)
    print("自动玩 雷电模拟器 2048(金币合成) 工具")
    print("规则: n + n -> n+1，新方块随机1或更高")
    print("=" * 50)
    print("快捷键:")
    print("  F8  - 预览棋盘识别(校准区域用)")
    print("  F9  - 开始 / 暂停 自动操作")
    print("  F10 - 停止")
    print("  ESC - 退出程序")
    print("=" * 50)

    # 热键监听
    def on_f8():
        print("📸 打开预览...")
        preview()

    def on_f9():
        global paused, running
        if not running:
            running = True
            paused = False
            t = threading.Thread(target=auto_loop, daemon=True)
            t.start()
            print("▶️ 自动操作已开始")
        else:
            paused = not paused
            print("⏸️ 已暂停" if paused else "▶️ 继续")

    def on_f10():
        global running
        running = False
        print("⏹️ 已停止")

    keyboard.add_hotkey('F8', on_f8)
    keyboard.add_hotkey('F9', on_f9)
    keyboard.add_hotkey('F10', on_f10)

    try:
        while True:
            if keyboard.is_pressed('esc'):
                running = False
                print("退出程序")
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        running = False

if __name__ == "__main__":
    def main():
        global running, paused
        print("=" * 50)
        print("自动玩 2048 金币版")
        print("3 秒后自动开始，请把模拟器切到前台...")
        print("=" * 50)
        time.sleep(3)
    
        running = True
        paused = False
        t = threading.Thread(target=auto_loop, daemon=True)
        t.start()
    
        print("▶️ 已开始自动操作")
        print("按 Ctrl+C 退出程序")
    
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            running = False
            print("程序退出")
    
    if __name__ == "__main__":
        main()
