import pygame
import numpy as np
import random
import sys
import math

# ----------------------------
# 全局参数
# ----------------------------
W, H = 700, 400
GROUND_H = 50
PLAYER_X = 120
PLAYER_W, PLAYER_H = 30, 40
OBSTACLE_W = 15
COIN_SIZE = 12
GRAVITY = 0.8
JUMP_VEL = -12
GAME_SPEED = 5

# 跳跃成本
JUMP_COST = 0.5  # 每次跳跃扣除的分数
MISS_OPPORTUNITY_PENALTY = 2.0  # 近距离不跳的惩罚

# Q-learning
ALPHA = 0.25
GAMMA = 0.98
EPSILON = 1.0
EPS_DECAY = 0.98
MIN_EPS = 0.02

# 状态维度：coin_height 改为 4（0-3），next_obs_zone 改为 3（0-2）
Q = np.zeros((3, 2, 4, 3, 2))  # [zone][on_ground][coin_height][next_obs_zone][action]

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Jump Game - Q-Learning Agent with Coins")
clock = pygame.time.Clock()
font_large = pygame.font.SysFont("Arial", 48, bold=True)
font_medium = pygame.font.SysFont("Arial", 28)
font_small = pygame.font.SysFont("Arial", 20)


# ----------------------------
# 角色类（小人）
# ----------------------------
class Player:
    def __init__(self):
        self.reset()
        # 动画相关
        self.leg_phase = 0
        self.arm_phase = 0
        self.eye_blink = 0
        self.color = (100, 150, 255)
        self.hat_color = (200, 50, 50)

    def reset(self):
        self.y = H - GROUND_H - PLAYER_H
        self.vy = 0
        self.on_ground = True

    def jump(self):
        if self.on_ground:
            self.vy = JUMP_VEL
            self.on_ground = False
            self.leg_phase = 0

    def update(self):
        self.vy += GRAVITY
        self.y += self.vy
        if self.y >= H - GROUND_H - PLAYER_H:
            self.y = H - GROUND_H - PLAYER_H
            self.vy = 0
            self.on_ground = True

        if self.on_ground:
            self.leg_phase += 0.3
            self.arm_phase = self.leg_phase
        else:
            self.leg_phase = 0
            self.arm_phase = math.pi / 4

        if random.random() < 0.01:
            self.eye_blink = 5
        if self.eye_blink > 0:
            self.eye_blink -= 1

    def draw(self, surf):
        x = PLAYER_X
        y = self.y

        # 阴影
        shadow_width = PLAYER_W * 0.8
        shadow_height = 8
        shadow_x = x + PLAYER_W // 2 - shadow_width // 2
        shadow_y = H - GROUND_H - 5
        shadow_surf = pygame.Surface((shadow_width, shadow_height), pygame.SRCALPHA)
        shadow_surf.fill((0, 0, 0, 50))
        surf.blit(shadow_surf, (shadow_x, shadow_y))

        # 身体
        body_rect = pygame.Rect(x + 5, y + 10, PLAYER_W - 10, PLAYER_H - 15)
        pygame.draw.ellipse(surf, self.color, body_rect)

        # 头部
        head_radius = 12
        head_x = x + PLAYER_W // 2
        head_y = y + 8
        pygame.draw.circle(surf, (255, 220, 180), (head_x, head_y), head_radius)

        # 帽子
        hat_points = [
            (head_x - 12, head_y - 8),
            (head_x + 12, head_y - 8),
            (head_x + 8, head_y - 18),
            (head_x - 8, head_y - 18)
        ]
        pygame.draw.polygon(surf, self.hat_color, hat_points)
        pygame.draw.circle(surf, (255, 255, 0), (head_x, head_y - 20), 4)

        # 眼睛
        eye_y = head_y - 2
        if self.eye_blink > 0:
            pygame.draw.line(surf, (0, 0, 0), (head_x - 4, eye_y), (head_x - 1, eye_y), 2)
            pygame.draw.line(surf, (0, 0, 0), (head_x + 1, eye_y), (head_x + 4, eye_y), 2)
        else:
            pygame.draw.circle(surf, (0, 0, 0), (head_x - 3, eye_y), 2)
            pygame.draw.circle(surf, (0, 0, 0), (head_x + 3, eye_y), 2)
            pygame.draw.circle(surf, (255, 255, 255), (head_x - 4, eye_y - 1), 1)
            pygame.draw.circle(surf, (255, 255, 255), (head_x + 2, eye_y - 1), 1)

        # 嘴巴
        if self.on_ground:
            pygame.draw.arc(surf, (200, 100, 100), (head_x - 5, head_y + 1, 10, 6), 0, math.pi, 2)
        else:
            pygame.draw.circle(surf, (200, 100, 100), (head_x, head_y + 4), 3)
            pygame.draw.circle(surf, (255, 200, 200), (head_x, head_y + 4), 2)

        # 手臂
        # 左臂
        left_shoulder = (x + 5, y + 18)
        left_hand = (left_shoulder[0] - 8, left_shoulder[1] + 5 + math.sin(self.arm_phase) * 8)
        pygame.draw.line(surf, self.color, left_shoulder, left_hand, 4)

        # 右臂
        right_shoulder = (x + PLAYER_W - 5, y + 18)
        right_hand = (right_shoulder[0] + 8, right_shoulder[1] + 5 + math.sin(self.arm_phase + math.pi) * 8)
        pygame.draw.line(surf, self.color, right_shoulder, right_hand, 4)

        # 腿
        # 左腿
        left_hip = (x + 8, y + PLAYER_H - 10)
        left_foot = (left_hip[0] - 5 + math.sin(self.leg_phase) * 5, left_hip[1] + 15)
        pygame.draw.line(surf, (80, 80, 200), left_hip, left_foot, 5)

        # 右腿
        right_hip = (x + PLAYER_W - 8, y + PLAYER_H - 10)
        right_foot = (right_hip[0] + 5 + math.sin(self.leg_phase + math.pi) * 5, right_hip[1] + 15)
        pygame.draw.line(surf, (80, 80, 200), right_hip, right_foot, 5)

        # 鞋子
        pygame.draw.ellipse(surf, (139, 69, 19), (left_foot[0] - 5, left_foot[1] - 3, 10, 6))
        pygame.draw.ellipse(surf, (139, 69, 19), (right_foot[0] - 5, right_foot[1] - 3, 10, 6))


class Obstacle:
    def __init__(self, x):
        self.x = x
        self.h = random.choice([40, 50, 60])  # 最大高度60像素，保证可跳越
        self.color = (180, 40, 40)
        self.dark_color = (120, 20, 20)

    def update(self, speed):
        self.x -= speed

    def draw(self, surf):
        pygame.draw.rect(surf, self.color, (self.x, H - GROUND_H - self.h, OBSTACLE_W, self.h))
        for i in range(0, self.h, 10):
            y_pos = H - GROUND_H - self.h + i
            pygame.draw.line(surf, self.dark_color,
                             (self.x + 2, y_pos),
                             (self.x + OBSTACLE_W - 2, y_pos), 1)
        pygame.draw.line(surf, (220, 100, 100),
                         (self.x, H - GROUND_H - self.h),
                         (self.x, H - GROUND_H), 2)

    def collide(self, player_y):
        if self.x <= PLAYER_X + PLAYER_W and self.x + OBSTACLE_W >= PLAYER_X:
            if player_y + PLAYER_H > H - GROUND_H - self.h:
                return True
        return False


class Coin:
    def __init__(self, x):
        self.x = x
        height_options = [H - GROUND_H - PLAYER_H - 20,
                          H - GROUND_H - PLAYER_H - 60,
                          H - GROUND_H - PLAYER_H - 100]
        self.y = random.choice(height_options)
        self.collected = False
        self.radius = COIN_SIZE // 2
        self.rotation = random.uniform(0, 2 * math.pi)
        self.sparkle_timer = 0

    def update(self, speed):
        self.x -= speed
        self.rotation += 0.1
        self.sparkle_timer += 1

    def draw(self, surf):
        if not self.collected:
            center = (int(self.x + COIN_SIZE // 2), int(self.y + COIN_SIZE // 2))

            sparkle = math.sin(self.sparkle_timer * 0.2) * 0.3 + 0.7

            pygame.draw.circle(surf, (255, 215, 0), center, self.radius)
            inner_color = (255, 255, int(100 + 155 * sparkle))
            pygame.draw.circle(surf, inner_color, center, self.radius - 2)

            font = pygame.font.SysFont("Arial", 10, bold=True)
            dollar = font.render("$", True, (100, 80, 0))
            dollar_rect = dollar.get_rect(center=center)
            surf.blit(dollar, dollar_rect)

            highlight_x = center[0] - 2 + math.cos(self.rotation) * 3
            highlight_y = center[1] - 2 + math.sin(self.rotation) * 3
            pygame.draw.circle(surf, (255, 255, 255),
                               (int(highlight_x), int(highlight_y)), 2)

    def collide(self, player_y):
        if self.collected:
            return False
        if (self.x <= PLAYER_X + PLAYER_W and self.x + COIN_SIZE >= PLAYER_X and
                self.y <= player_y + PLAYER_H and self.y + COIN_SIZE >= player_y):
            return True
        return False


def get_zone(distance):
    """距离离散化为三个区域"""
    if distance == float('inf'):
        return 0  # 远（没有障碍物）
    elif distance > 120:
        return 0  # 远（大于120像素）
    elif distance > 60:
        return 1  # 中（60-120像素）
    else:
        return 2  # 近（小于60像素）


def get_state(obstacles, coins, player):
    # 最近的障碍物距离区域
    min_obs_dist = float('inf')
    for obs in obstacles:
        if obs.x > PLAYER_X:
            min_obs_dist = min(min_obs_dist, obs.x - PLAYER_X)
    obs_zone = get_zone(min_obs_dist)

    # 下一个障碍物的距离区域
    next_obs_zone = obs_zone

    # 最近的金币高度级别
    min_coin_dist = float('inf')
    coin_height_level = 0  # 0表示没有金币
    coin_y = None

    # 找到最近的金币
    for coin in coins:
        if not coin.collected and coin.x > PLAYER_X:
            dist = coin.x - PLAYER_X
            if dist < min_coin_dist:
                min_coin_dist = dist
                coin_y = coin.y

    if coin_y is not None:
        # 根据金币高度分类：1=低，2=中，3=高
        if coin_y > H - GROUND_H - PLAYER_H - 40:  # 低
            coin_height_level = 1
        elif coin_y > H - GROUND_H - PLAYER_H - 80:  # 中
            coin_height_level = 2
        else:  # 高
            coin_height_level = 3
    else:
        coin_height_level = 0  # 没有金币

    on_ground = int(player.on_ground)

    return obs_zone, on_ground, coin_height_level, next_obs_zone


# ----------------------------
# UI 界面函数
# ----------------------------
def draw_start_screen():
    screen.fill((30, 30, 50))
    title = font_large.render("JUMP GAME WITH COINS", True, (255, 255, 255))
    rule1 = font_small.render("• Control a cute character", True, (200, 200, 200))
    rule2 = font_small.render("• Avoid red obstacles by jumping", True, (200, 200, 200))
    rule3 = font_small.render("• Collect yellow coins for extra points", True, (255, 215, 0))
    rule4 = font_small.render("• The AI learns using Q-Learning", True, (200, 200, 200))
    start = font_medium.render("Press ANY KEY or CLICK to START", True, (100, 255, 100))

    # 在标题旁边画个小人
    temp_player = Player()
    temp_player.y = 180
    temp_player.draw(screen)

    screen.blit(title, (W // 2 - title.get_width() // 2, 60))
    screen.blit(rule1, (W // 2 - rule1.get_width() // 2, 140))
    screen.blit(rule2, (W // 2 - rule2.get_width() // 2, 170))
    screen.blit(rule3, (W // 2 - rule3.get_width() // 2, 200))
    screen.blit(rule4, (W // 2 - rule4.get_width() // 2, 230))
    screen.blit(start, (W // 2 - start.get_width() // 2, 300))
    pygame.display.flip()


def draw_game_over(score, coins_collected):
    overlay = pygame.Surface((W, H), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    screen.blit(overlay, (0, 0))

    text1 = font_large.render("GAME OVER", True, (255, 50, 50))
    text2 = font_medium.render(f"Score: {int(score)} (Coins: {coins_collected})", True, (255, 255, 255))
    text3 = font_small.render("Restarting in 2 seconds...", True, (200, 200, 200))

    # 画一个悲伤的小人
    sad_player = Player()
    sad_player.y = H // 2 + 50
    sad_player.draw(screen)

    screen.blit(text1, (W // 2 - text1.get_width() // 2, H // 2 - 60))
    screen.blit(text2, (W // 2 - text2.get_width() // 2, H // 2 + 10))
    screen.blit(text3, (W // 2 - text3.get_width() // 2, H // 2 + 60))
    pygame.display.flip()


# ----------------------------
# 主状态机
# ----------------------------
def main():
    global EPSILON

    player = Player()
    obstacles = []
    coins = []
    frame = 0
    episode = 0
    score = 0
    coins_collected = 0
    game_state = "start"
    game_over_timer = 0

    while True:
        current_time = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if game_state == "start":
                if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                    game_state = "playing"

        if game_state == "start":
            draw_start_screen()
            clock.tick(60)
            continue

        if game_state == "game_over":
            draw_game_over(score, coins_collected)
            if current_time - game_over_timer >= 2000:
                player.reset()
                obstacles.clear()
                coins.clear()
                score = 0
                coins_collected = 0
                frame = 0
                episode += 1
                EPSILON = max(MIN_EPS, EPSILON * EPS_DECAY)
                game_state = "playing"
            clock.tick(60)
            continue

        # Main Game Loop
        if frame % 80 == 0:
            obstacles.append(Obstacle(W + 30))

        if frame % 50 == 0 and random.random() < 0.7:
            coins.append(Coin(W + 50))

        for obs in obstacles[:]:
            obs.update(GAME_SPEED)
            if obs.x + OBSTACLE_W < 0:
                obstacles.remove(obs)

        for coin in coins[:]:
            coin.update(GAME_SPEED)
            if coin.x + COIN_SIZE < 0:
                coins.remove(coin)

        obs_zone, on_ground, coin_height_level, next_obs_zone = get_state(obstacles, coins, player)

        # 动作选择
        if player.on_ground:
            if random.random() < EPSILON:
                action = random.choice([0, 1])
            else:
                action = np.argmax(Q[obs_zone][on_ground][coin_height_level][next_obs_zone])
        else:
            action = 0

        # 执行跳跃并应用跳跃成本
        if action == 1:
            player.jump()
            # 应用跳跃成本（只有实际执行跳跃时才扣除）
            reward_adjustment = -JUMP_COST
        else:
            reward_adjustment = 0

        player.update()

        # 碰撞检测和奖励
        done = False
        reward = 0.01  # 基础存活奖励

        for obs in obstacles:
            if obs.collide(player.y):
                reward = -10
                done = True
                break

        for coin in coins[:]:
            if not coin.collected and coin.collide(player.y):
                coin.collected = True
                coins_collected += 1
                score += 10
                reward += 2.0
                coins.remove(coin)

        for obs in obstacles:
            if not hasattr(obs, 'passed'):
                obs.passed = False
            if not obs.passed and obs.x + OBSTACLE_W < PLAYER_X:
                obs.passed = True
                reward += 5.0
                score += 1

        # 错失机会惩罚：障碍物很近且在地面但不跳
        if obs_zone == 2 and player.on_ground and action == 0:
            reward -= MISS_OPPORTUNITY_PENALTY

        # 加上跳跃成本
        reward += reward_adjustment

        # Q-learning 更新
        if player.on_ground:
            next_obs_zone, next_on_ground, next_coin_height, next_next_obs_zone = get_state(obstacles, coins, player)
            best_next = np.argmax(Q[next_obs_zone][1][next_coin_height][next_next_obs_zone])
            td_target = reward + GAMMA * Q[next_obs_zone][1][next_coin_height][next_next_obs_zone][best_next]
            Q[obs_zone][on_ground][coin_height_level][next_obs_zone][action] += ALPHA * (
                        td_target - Q[obs_zone][on_ground][coin_height_level][next_obs_zone][action])

        # 渲染
        screen.fill((135, 206, 235))

        # 云朵
        for i in range(3):
            cloud_x = (frame * 0.5 + i * 200) % (W + 100) - 100
            pygame.draw.ellipse(screen, (255, 255, 255, 180), (cloud_x, 50, 60, 25))
            pygame.draw.ellipse(screen, (255, 255, 255, 180), (cloud_x + 20, 35, 50, 30))

        # 地面
        pygame.draw.rect(screen, (34, 139, 34), (0, H - GROUND_H, W, GROUND_H))
        for i in range(0, W, 30):
            pygame.draw.line(screen, (50, 100, 50), (i, H - GROUND_H), (i + 15, H - GROUND_H + 10), 2)

        # 绘制游戏对象
        for obs in obstacles:
            obs.draw(screen)
        for coin in coins:
            coin.draw(screen)
        player.draw(screen)

        # HUD - 显示奖励信息
        info = f"Episode: {episode} | Score: {int(score)} | Coins: {coins_collected} | ε: {EPSILON:.2f}"
        state_info = f"State: Obs={obs_zone} CoinLvl={coin_height_level}"
        reward_info = f"Reward: {reward:.2f}"
        screen.blit(font_small.render(info, True, (0, 0, 0)), (10, 10))
        screen.blit(font_small.render(state_info, True, (100, 100, 100)), (10, 30))
        screen.blit(font_small.render(reward_info, True, (200, 100, 0)), (10, 50))

        pygame.display.flip()
        clock.tick(60)
        frame += 1

        if done:
            game_state = "game_over"
            game_over_timer = current_time


if __name__ == "__main__":
    main()