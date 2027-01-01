# -*- coding: utf-8 -*-
"""
自动玩雷电模拟器 2048 金币合成版
- 自动识别雷电模拟器进程窗口 (dnplayer.exe / LDPlayer)
- 鼠标拖拽跟随窗口位置
- F8 启动, F9 暂停/继续, F10 退出
"""

import time
import random
import threading
import sys
import mss
import cv2
import numpy as np
import pyautogui
import keyboard
import win32gui
import win32process
import psutil

# ========== 配置 ==========
# 雷电模拟器常见进程名列表 (不同版本可能不同)
LD_PROCESS_NAMES = ["dnplayer.exe", "LdVBoxHeadless.exe", "LDPlayer.exe", "dnmultiplayer.exe"]
# 窗口标题关键词（备用）
LD_WINDOW_KEYWORDS = ["雷电模拟器", "LDPlayer", "夜神模拟器", "MuMu"]

# 棋盘在模拟器窗口内的相对位置比例 (根据你的 1600x900 截图估算，可按需微调)
# 格式: (left_ratio, top_ratio, right_ratio, bottom_ratio)
BOARD_RATIO = (0.06, 0.22, 0.52, 0.90)

DRAG_DIST_RATIO = 0.45     # 拖拽距离 = 单格宽 * 该比例
DRAG_DURATION = 0.10
ACTION_COOLDOWN = 0.18
SEARCH_DEPTH = 2

# 全局状态
running = False
paused = False
exit_flag = False
hwnd_game = None

# ========== 窗口查找 ==========
def find_ldplayer_window():
    """查找雷电模拟器主窗口句柄"""
    result = []

    def enum_callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc = psutil.Process(pid)
            pname = proc.name().lower()
        except Exception:
            return
        # 进程名匹配
        if any(p.lower() in pname for p in LD_PROCESS_NAMES):
            result.append((hwnd, title, pname))
        # 标题关键词匹配
        elif any(k in title for k in LD_WINDOW_KEYWORDS):
            result.append((hwnd, title, pname))

    win32gui.EnumWindows(enum_callback, None)
    if not result:
        return None
    # 选第一个可见的、面积较大的
    hwnd, title, pname = result[0]
    print(f"[窗口] 找到模拟器: hwnd={hwnd}, title='{title}', process='{pname}'")
    return hwnd

def get_game_region(hwnd):
    """根据窗口句柄获取棋盘在屏幕上的绝对坐标 (left, top, right, bottom)"""
    if hwnd is None or not win32gui.IsWindow(hwnd):
        return None
    try:
        # 获取客户区矩形（不含标题栏和边框）
        rect = win32gui.GetClientRect(hwnd)
        # 客户区左上角转为屏幕坐标
        pt = win32gui.ClientToScreen(hwnd, (0, 0))
        cw = rect[2] - rect[0]
        ch = rect[3] - rect[1]
        if cw <= 0 or ch <= 0:
            return None
        left = pt[0] + int(cw * BOARD_RATIO[0])
        top = pt[1] + int(ch * BOARD_RATIO[1])
        right = pt[0] + int(cw * BOARD_RATIO[2])
        bottom = pt[1] + int(ch * BOARD_RATIO[3])
        return (left, top, right, bottom)
    except Exception as e:
        print("获取窗口区域失败:", e)
        return None

# ========== 截图与识别 ==========
def capture_board(region):
    left, top, right, bottom = region
    with mss.mss() as sct:
        monitor = {"left": left, "top": top, "width": right - left, "height": bottom - top}
        img = np.array(sct.grab(monitor))
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

def cell_centers(w, h, grid=4):
    cw, ch = w / grid, h / grid
    return [[(int(cw*(c+0.5)), int(ch*(r+0.5))) for c in range(grid)] for r in range(grid)]

def recognize_cell(img_patch):
    hsv = cv2.cvtColor(img_patch, cv2.COLOR_BGR2HSV)
    h, w = img_patch.shape[:2]
    roi = hsv[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
    avg_val = float(np.mean(roi[:, :, 2]))
    avg_sat = float(np.mean(roi[:, :, 1]))
    if avg_val < 105 and avg_sat < 60:
        return 0
    hue_mean = float(np.mean(roi[:, :, 0]))
    bright_ratio = float(np.mean(roi[:, :, 2] > 130))
    white_ratio = float(np.mean((roi[:, :, 1] < 45) & (roi[:, :, 2] > 190)))
    if bright_ratio < 0.08:
        return 0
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
    if white_ratio > 0.12:
        level += 1
    if white_ratio > 0.22:
        level += 1
    return max(1, min(level, 15))

def read_board(region):
    img = capture_board(region)
    h, w = img.shape[:2]
    centers = cell_centers(w, h, 4)
    half_w, half_h = int(w/4*0.32), int(h/4*0.32)
    board = []
    for r in range(4):
        row = []
        for c in range(4):
            cx, cy = centers[r][c]
            x1, y1 = max(0, cx-half_w), max(0, cy-half_h)
            x2, y2 = min(w, cx+half_w), min(h, cy+half_h)
            row.append(recognize_cell(img[y1:y2, x1:x2]))
        board.append(row)
    return board

# ========== 游戏逻辑 (n+n -> n+1) ==========
def slide_left(row):
    new_row = [x for x in row if x != 0]
    score, merged, i = 0, [], 0
    while i < len(new_row):
        if i+1 < len(new_row) and new_row[i] == new_row[i+1]:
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
    total_score, moved = 0, False
    if direction == 'left':
        for r in range(4):
            b[r], s, m = slide_left(b[r])
            total_score += s; moved |= m
    elif direction == 'right':
        for r in range(4):
            rev = b[r][::-1]
            nr, s, m = slide_left(rev)
            b[r] = nr[::-1]
            total_score += s; moved |= m
    elif direction == 'up':
        for c in range(4):
            col = [b[r][c] for r in range(4)]
            nc, s, m = slide_left(col)
            for r in range(4): b[r][c] = nc[r]
            total_score += s; moved |= m
    elif direction == 'down':
        for c in range(4):
            col = [b[r][c] for r in range(4)][::-1]
            nc, s, m = slide_left(col)
            nc = nc[::-1]
            for r in range(4): b[r][c] = nc[r]
            total_score += s; moved |= m
    return b, total_score, moved

def get_empty(board):
    return [(r, c) for r in range(4) for c in range(4) if board[r][c] == 0]

# ========== 评估函数 ==========
SNAKE_WEIGHT = np.array([[15,14,13,12],[11,10,9,8],[7,6,5,4],[3,2,1,0]], dtype=float)

def evaluate(board):
    empty = len(get_empty(board))
    smooth, max_v = 0, 0
    snake1, snake2 = 0, 0
    for r in range(4):
        for c in range(4):
            v = board[r][c]
            if v > max_v: max_v = v
            if v == 0: continue
            snake1 += v * SNAKE_WEIGHT[r][c]
            snake2 += v * SNAKE_WEIGHT[3-r][3-c]
            if r+1 < 4 and board[r+1][c] != 0: smooth -= abs(v - board[r+1][c])
            if c+1 < 4 and board[r][c+1] != 0: smooth -= abs(v - board[r][c+1])
    return empty * 25 + smooth * 1.5 + max_v * 1.5 + max(snake1, snake2) * 0.35

def expectimax(board, depth, is_max=True):
    if depth <= 0:
        return evaluate(board)
    if is_max:
        best = -1e9
        for d in ['up','down','left','right']:
            nb, sc, moved = move_board(board, d)
            if not moved: continue
            val = sc * 1.2 + expectimax(nb, depth-1, False)
            if val > best: best = val
        return best if best > -1e8 else evaluate(board)
    else:
        empties = get_empty(board)
        if not empties: return evaluate(board)
        samples = min(len(empties), 4)
        total = 0
        for _ in range(samples):
            r, c = random.choice(empties)
            tmp = [row[:] for row in board]
            tmp[r][c] = 1 if random.random() < 0.9 else random.choice([2,3])
            total += expectimax(tmp, depth-1, True)
        return total / samples

def best_move(board):
    best_dir, best_val = None, -1e9
    for d in ['up','down','left','right']:
        nb, sc, moved = move_board(board, d)
        if not moved: continue
        val = sc * 1.2 + expectimax(nb, SEARCH_DEPTH-1, False)
        if val > best_val:
            best_val, best_dir = val, d
    return best_dir

# ========== 拖拽控制（跟随窗口） ==========
def press_direction(d):
    global hwnd_game
    region = get_game_region(hwnd_game)
    if region is None:
        print("⚠️ 无法获取模拟器窗口位置")
        return
    left, top, right, bottom = region
    cx, cy = (left + right)//2, (top + bottom)//2
    cell_w = (right - left) / 4
    dist = int(cell_w * DRAG_DIST_RATIO)

    pyautogui.moveTo(cx, cy)
    pyautogui.mouseDown()
    if d == 'up':    pyautogui.moveTo(cx, cy - dist, duration=DRAG_DURATION)
    elif d == 'down': pyautogui.moveTo(cx, cy + dist, duration=DRAG_DURATION)
    elif d == 'left': pyautogui.moveTo(cx - dist, cy, duration=DRAG_DURATION)
    elif d == 'right': pyautogui.moveTo(cx + dist, cy, duration=DRAG_DURATION)
    pyautogui.mouseUp()
    time.sleep(ACTION_COOLDOWN)

# ========== 自动循环 ==========
def auto_loop():
    global running, paused, exit_flag, hwnd_game
    last_board = None
    stuck = 0
    while not exit_flag:
        if paused or not running:
            time.sleep(0.15)
            continue
        # 每次循环都确认窗口还在
        if hwnd_game is None or not win32gui.IsWindow(hwnd_game):
            hwnd_game = find_ldplayer_window()
            if hwnd_game is None:
                print("⚠️ 未找到雷电模拟器窗口，等待中...")
                time.sleep(1)
                continue
        region = get_game_region(hwnd_game)
        if region is None:
            time.sleep(0.5)
            continue
        try:
            board = read_board(region)
        except Exception as e:
            print("识别异常:", e)
            time.sleep(0.8)
            continue
        if all(v == 0 for row in board for v in row):
            print("⚠️ 未识别到棋盘，请检查 BOARD_RATIO")
            time.sleep(1)
            continue

        # 打印当前棋盘（可注释掉减少刷屏）
        # for row in board: print(row)

        if last_board is not None and board == last_board:
            stuck += 1
        else:
            stuck = 0
        last_board = [row[:] for row in board]

        if stuck >= 3:
            d = random.choice(['up','down','left','right'])
            print(f"🔄 卡住，随机试探 {d}")
            press_direction(d)
            stuck = 0
            continue

        d = best_move(board)
        if d is None:
            print("❌ 无可移动方向(可能游戏结束)")
            time.sleep(1)
            continue
        print(f"👉 执行: {d}")
        press_direction(d)
        time.sleep(0.02)

# ========== 快捷键回调 ==========
def on_start():
    global running, paused, exit_flag, hwnd_game
    if exit_flag:
        return
    print("\n[F8] 启动自动玩")
    hwnd_game = find_ldplayer_window()
    if hwnd_game is None:
        print("⚠️ 未找到雷电模拟器，请先打开模拟器")
        return
    if not running:
        running = True
        paused = False
        t = threading.Thread(target=auto_loop, daemon=True)
        t.start()
    else:
        # 已经在运行，就切回继续
        paused = False
        print("[F8] 继续运行")

def on_pause():
    global paused, running
    if not running:
        print("[F9] 尚未启动，请先按 F8")
        return
    paused = not paused
    print("[F9] 已暂停" if paused else "[F9] 继续")

def on_exit():
    global running, paused, exit_flag
    running = False
    paused = True
    exit_flag = True
    print("[F10] 退出程序")
    time.sleep(0.5)
    sys.exit(0)

# ========== 主程序 ==========
def main():
    print("=" * 55)
    print("自动玩 雷电模拟器 2048金币版 (窗口跟随 + 热键控制)")
    print("=" * 55)
    print("F8  - 启动 / 继续自动玩")
    print("F9  - 暂停 / 继续")
    print("F10 - 退出程序")
    print("=" * 55)
    print("请先打开雷电模拟器并进入游戏，再按 F8")
    print("窗口可随意移动，程序会自动跟随")

    keyboard.add_hotkey('F8', on_start)
    keyboard.add_hotkey('F9', on_pause)
    keyboard.add_hotkey('F10', on_exit)

    try:
        while not exit_flag:
            time.sleep(0.2)
    except KeyboardInterrupt:
        exit_flag = True
        print("退出")

if __name__ == "__main__":
    main()
