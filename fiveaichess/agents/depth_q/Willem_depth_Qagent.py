import random, json

class QAgent:

    name = "Depth value Qagent"

    author = "Ewout De Vadder, William Villey"

    def __init__(self, actions=("CONTINUE", "EXIT"), alpha=0.1, gamma=0.95, epsilon=0.1):
        self.q = {}     # (state, action) -> value, default 0
        self.actions = actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def value(self, state, action):
        return self.q.get((state, action), 0.0) # a (state, action) that was never seen is worth 0

    def policy(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        return max(self.actions, key=lambda a: self.value(state, a))

    def update(self, state, action, reward, next_state, done):
        if done: best_next = 0
        else: best_next = max(self.value(next_state, a) for a in self.actions)

        target = reward + self.gamma * best_next
        old = self.value(state, action)
        self.q[(state, action)] = old + self.alpha * (target - old)

    def save(self, path):
        rows = [[list(state), action, value] for (state, action), value in sorted(self.q.items())]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)

    def load(self, path):
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        self.q = {(tuple(state), action): value for state, action, value in rows}