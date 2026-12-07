import random,util,math

from fiveaichess.agents.agent import Agent

class QAgent:

    name = "Depth worth Q agent"

    author: "Ewout De Vadder, William Villey"

    def __init__(self, utility: Utility, time_limit_move: float ,actions=("CONTINUE", "EXIT"), alpha=0.1, gamma=0.95, epsilon=0.1):
        self.q = util.Counter()     # (state, action) -> value, default 0
        self.actions = actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

        super().__init__(utility, time_limit_move)

    def act(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        return max(self.actions, key=lambda a: self.q[(state, a)])

    def update(self, state, action, reward, next_state, done):
        if done: best_next = 0
        else: best_next = max(self.q[(next_state, a)] for a in self.actions)


        target = reward + self.gamma * best_next
        self.q[(state, action)] += self.alpha * (target - self.q[(state, action)])

