import random,util,math

class QAgent:

    name = "Depth value Qagent"

    author: "Ewout De Vadder, William Villey"

    def __init__(self, actions=("CONTINUE", "EXIT"), alpha=0.1, gamma=0.95, epsilon=0.1):
        self.q = util.Counter()     # (state, action) -> value, default 0
        self.actions = actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon


    def policy(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        return max(self.actions, key=lambda a: self.q[(state, a)])

    def update(self, state, action, reward, next_state, done):
        if done: best_next = 0
        else: best_next = max(self.q[(next_state, a)] for a in self.actions)


        target = reward + self.gamma * best_next
        self.q[(state, action)] += self.alpha * (target - self.q[(state, action)])
