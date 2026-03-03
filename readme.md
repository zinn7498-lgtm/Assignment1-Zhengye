# Jump Game with Q-Learning

A side-scrolling parkour game where an AI agent learns to jump over obstacles and collect coins using the Q-learning reinforcement learning algorithm.

## Project Overview

This project was developed as part of CDS524 Assignment 1 - Reinforcement Learning Game Design. It demonstrates how a tabular Q-learning agent can learn to navigate a dynamic environment with multiple competing objectives: avoiding obstacles while opportunistically collecting coins.

Demo Video: https://www.youtube.com/watch?v=wly4KIlUOSc


## Game Rules

- The agent automatically moves from left to right at a constant speed
- Red obstacles of varying heights (40-60 pixels) appear from the right side
- Yellow coins appear at three different heights: low, medium, and high
- The agent can only jump when on the ground (no mid-air jumps)
- Each successfully cleared obstacle: +1 score
- Each collected coin: +10 score
- Game ends immediately upon collision with any obstacle
- Goal: Maximize survival time and total score by balancing obstacle avoidance and coin collection

## Q-Learning Implementation

### State Space
The state is defined by four key variables, resulting in 72 discrete states:

| Variable | Categories | Description |
|----------|------------|-------------|
| Obstacle Zone | 0 (far), 1 (medium), 2 (near) | Distance to nearest obstacle (>120px, 60-120px, <60px) |
| Ground Status | 0 (airborne), 1 (grounded) | Whether agent is on ground |
| Coin Height | 0 (none), 1 (low), 2 (medium), 3 (high) | Height level of nearest coin |
| Next Obstacle Zone | 0 (far), 1 (medium), 2 (near) | Distance to next obstacle |

### Action Space
- 0: Do nothing
- 1: Jump (only effective when grounded)

### Reward Structure

| Event | Reward | Purpose |
|-------|--------|---------|
| Survival | +0.01 per frame | Encourage longevity |
| Coin Collected | +2.0 | Positive reinforcement for collection |
| Obstacle Cleared | +5.0 | Reward correct jump timing |
| Jump Cost | -0.5 | Discourage meaningless jumps |
| Missed Opportunity | -2.0 | Penalize not jumping when obstacle is near |
| Collision | -10.0 | Strongly discourage unsafe behavior |

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning Rate (α) | 0.25 | How much new information overrides old |
| Discount Factor (γ) | 0.98 | Importance of future rewards |
| Initial Epsilon (ε) | 1.0 | Start with pure exploration |
| Epsilon Decay | 0.98 per episode | Gradually reduce exploration |
| Minimum Epsilon | 0.02 | Maintain some exploration |

### Q-Learning Update Formula

Q(s,a) = Q(s,a) + α × [r + γ × maxQ(s') - Q(s,a)]

Where:
- Q(s,a): Current Q-value for state s and action a
- α: Learning rate
- r: Reward received
- γ: Discount factor
- maxQ(s'): Maximum Q-value for next state

## Game Design

### Class Structure

Game Class: Manages main loop, rendering, and episode reset logic
Player Class: Animated character with physics, leg/arm animations, eye blinking, and facial expressions
Obstacle Class: Random heights (40-60px), textured appearance, movement, and collision detection
Coin Class: Three height levels, rotating animation, sparkling effects, and collection detection
Trainer Logic: State retrieval, action selection, reward collection, and Q-table updates

### User Interface

Start Screen: Dark blue background with title, cute character illustration, rules display, and start prompt

Gameplay Interface: Sky-blue background with animated clouds, textured green ground, fully animated player character with hat, blinking eyes, changing mouth expression, swinging arms and legs, rotating and sparkling coins with $ symbols, HUD displaying episode number, score, coins collected, epsilon value, state information, and real-time reward

Game Over Screen: Semi-transparent overlay, GAME OVER message, final score with coins collected count, sad-faced character, auto-restart after 2 seconds

## How to Run

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Installation

1. Clone the repository:
git clone [your-repository-link]
cd "Assignment1-Zhengye"

2. Install dependencies:
pip install -r requirements.txt

3. Run the game:
python jumper_qlearning.py

4. Press any key or click to start training

## Dependencies

pygame==2.6.1
numpy==1.26.0

## Challenges and Solutions

### Challenge 1: Unreasonable Obstacle Height
Problem: Initially set maximum obstacle height to 120 pixels, equal to agent's theoretical jump height, leaving only a single frame for success.
Solution: Reduced maximum height to 60 pixels, ensuring task solvability and accelerating convergence.

### Challenge 2: Meaningless Jumps
Problem: Agent performed random jumps while airborne, missing opportunities to avoid obstacles.
Solution: Constrained action selection and Q-learning updates to ground states only and introduced jump cost (-0.5).

### Challenge 3: Reward Structure Flaw
Problem: Only survival and coin rewards caused agent to perceive meaningless jumps as positive.
Solution: Added jump cost (-0.5) and missed opportunity penalty (-2.0).

### Challenge 4: Continuous State Difficulty
Problem: Agent struggled to choose correct frame among many between obstacles.
Solution: Discretized obstacle distance into three zones (far/medium/near).

## Results

After implementing the solutions above, the agent consistently learns robust jumping behavior within 50-100 episodes, successfully balancing obstacle avoidance with strategic coin collection.

## Project Structure

Assignment1-Zhengye/
├── jumper_qlearning.py        # Main game and Q-learning implementation
├── README.md                  # Project documentation
├── requirements.txt           # Dependencies
└── media/                     # Screenshots
    ├── start_screen.png
    ├── gameplay.png
    └── game_over.png

## Author

Zhengye
- Student ID: [5525108]
- Course: CDS524 Machine Learning for Business
- Assignment 1

## License

This project is submitted for academic purposes as part of CDS524 Assignment 1.
