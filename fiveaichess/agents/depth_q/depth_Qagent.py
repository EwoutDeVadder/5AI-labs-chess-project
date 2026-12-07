import random,util,math

from fiveaichess.agents.agent import Agent

class QAgent(Agent):
    def __init__(self, actions, alpha=0.1, gamma=0.95, epsilon=0.1):
        self.q = util.Counter()     # (state, action) -> value, default 0
        self.actions = actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def act(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        return max(self.actions, key=lambda a: self.q[(state, a)])

    def update(self, s, a, r, s_next, done):
        best_next = 0 if done else max(self.q[(s_next, a2)] for a2 in self.actions)
        target = r + self.gamma * best_next
        self.q[(s, a)] += self.alpha * (target - self.q[(s, a)])