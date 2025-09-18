import numpy as np
import pandas as pd
import gymnasium as gym       # pip install gymnasium     # popular library: RLlib
from gymnasium import spaces
import matplotlib.pyplot as plt

# Q-Learning Agent
class QLearningAgent:
    def __init__(self, num_states, num_actions, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.1):
        self.num_states = num_states
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.q_table = np.zeros((num_states, num_actions))

    def choose_action(self, state, training=True):
        if training and np.random.rand() < self.exploration_rate:
            return np.random.choice(self.num_actions)
        state = int(np.clip(state, 0, self.num_states - 1))
        return np.argmax(self.q_table[state, :])

    def update_q_table(self, state, action, reward, next_state):
        state = int(np.clip(state, 0, self.num_states - 1))
        action = int(np.clip(action, 0, self.num_actions - 1))
        next_state = int(np.clip(next_state, 0, self.num_states - 1))

        old_q_value = self.q_table[state, action]
        next_max = np.max(self.q_table[next_state, :])

        new_q_value = (1 - self.learning_rate) * old_q_value + self.learning_rate * (
            reward + self.discount_factor * next_max
        )
        self.q_table[state, action] = new_q_value

# Custom Stock Trading Environment
class StockTradingEnv(gym.Env):
    def __init__(self, prices, initial_capital=50000):
        super(StockTradingEnv, self).__init__()
        self.prices = prices
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.num_days = len(prices)
        self.num_states = self.num_days
        self.num_actions = 3  # 0: Sell, 1: Hold, 2: Buy

        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Discrete(self.num_states)

        self.current_step = 0
        self.actions = []

    def reset(self, seed=None, options=None):
        self.capital = self.initial_capital
        self.current_step = 0
        self.actions = []
        return self.current_step, {}

    def step(self, action):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        price = self.prices[self.current_step]

        if action == 2:  # Buy
            self.capital -= price
        elif action == 0:  # Sell
            self.capital += price

        self.actions.append(action)
        self.current_step += 1

        done = self.current_step >= self.num_days - 1
        reward = 0
        if done:
            reward = self.capital - self.initial_capital

        next_state = min(self.current_step, self.num_states - 1)
        return next_state, reward, done, False, {}

    def render(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.prices, label="Price")

        buy_x, buy_y = [], []
        sell_x, sell_y = [], []
        hold_x, hold_y = [], []

        for step in range(1, len(self.actions) + 1):
            action = self.actions[step - 1]
            price = self.prices[step]
            if action == 2:
                buy_x.append(step)
                buy_y.append(price)
            elif action == 0:
                sell_x.append(step)
                sell_y.append(price)
            else:
                hold_x.append(step)
                hold_y.append(price)

        if buy_x:
            plt.scatter(buy_x, buy_y, color='green', marker='^', label='Buy')
        if sell_x:
            plt.scatter(sell_x, sell_y, color='red', marker='v', label='Sell')
        if hold_x:
            plt.scatter(hold_x, hold_y, color='blue', marker='o', label='Hold')

        plt.title('Stock Prices with Trading Actions')
        plt.xlabel('Day')
        plt.ylabel('Price')
        plt.legend()
        plt.grid()
        plt.show()

# Training function
def train_q_model(env, agent, num_episodes=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.update_q_table(state, action, reward, next_state)
            state = next_state

# Testing function
def test_q_model(env, agent):
    state, _ = env.reset()
    done = False
    total_reward = 0
    while not done:
        action = agent.choose_action(state, training=False)
        next_state, reward, done, _, _ = env.step(action)
        total_reward += reward
        state = next_state
    return total_reward, env.actions

# Main Execution
if __name__ == "__main__":
    df = pd.read_csv("UPPER.csv")
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='s')

    prices = df['Close'].dropna().tolist()  # Use all prices for now
    print(f"Loaded {len(prices)} prices")

    if len(prices) == 0:
        raise ValueError("No price data available. Check CSV or date filtering.")

    env = StockTradingEnv(prices=prices, initial_capital=100000)
    agent = QLearningAgent(num_states=env.num_states, num_actions=env.num_actions)

    print("Training Q-Learning agent...")
    train_q_model(env, agent, num_episodes=1000)

    print("Testing Q-Learning agent...")
    total_reward, actions = test_q_model(env, agent)
    print(f"Total reward after test: {total_reward}")
    env.render()