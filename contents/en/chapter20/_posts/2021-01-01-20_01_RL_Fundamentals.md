---
layout: post
title: 20-01 Reinforcement Learning Fundamentals
chapter: '20'
order: 2
owner: Deep Learning Course
lang: en
categories:
- chapter20
---

How does an agent learn the optimal route through a maze without ever seeing a map of the transition probabilities $$P(s' \mid s, a)$$? In 1989, Chris Watkins proved that **Q-Learning**—updating a simple lookup table $$Q(s, a)$$ by nudging it toward $$r + \gamma \max_{a'} Q(s', a')$$—is guaranteed to converge to the globally optimal action-value function $$Q^*$$ even while the agent follows an exploratory $$\epsilon$$-greedy policy. That off-policy bootstrapping trick is the ancestor of every value-based deep RL algorithm.

## Key ideas: Bellman Equations, TD Learning, and Q-Learning

- **Part 1 — Bellman Expectation vs. Bellman Optimality**: Distinguishes evaluating a fixed policy ($$V^\pi$$) from solving for the optimal policy ($$V^*, Q^*$$) via the $$\max_a$$ operator.
- **Part 2 — Temporal-Difference (TD) Bootstrapping**: Updates value estimates after *every single step* using the TD error $$\delta_t = r + \gamma \max_{a'} Q(s', a') - Q(s, a)$$ rather than waiting for episode termination (Monte Carlo).
- **Part 3 — On-Policy (SARSA) vs. Off-Policy (Q-Learning)**: Contrasts learning the value of the exploratory policy actually executed (SARSA, safer near cliffs) against learning the greedy optimal policy from exploratory trajectories (Q-Learning).
- **Part 4 — Exploration Scheduling ($$\epsilon$$-Greedy)**: Guarantees infinite visitation of all state–action pairs early in training while annealing $$\epsilon \to 0$$ so the deployed policy exploits what it learned.

### Worked example: One Exact Q-Learning Update Step

Suppose an agent is in state $$s_1$$, takes action $$a = \text{Right}$$, receives reward $$r = -1$$, and lands in state $$s_2$$. Current table values are:
$$Q(s_1, \text{Right}) = 4.0, \qquad Q(s_2, \text{Left}) = 2.0, \qquad Q(s_2, \text{Right}) = 8.0,$$
with learning rate $$\alpha = 0.25$$ and discount factor $$\gamma = 0.9$$.

1. **Compute the TD target $$y = r + \gamma \max_{a'} Q(s_2, a')$$**:
   $$y = -1 + 0.9 \times \max(2.0, 8.0) = -1 + 7.2 = 6.2.$$
2. **Compute the Temporal-Difference (TD) error $$\delta$$**:
   $$\delta = y - Q(s_1, \text{Right}) = 6.2 - 4.0 = +2.2.$$
3. **Update $$Q(s_1, \text{Right})$$**:
   $$Q_{\text{new}}(s_1, \text{Right}) = 4.0 + 0.25(2.2) = 4.0 + 0.55 = 4.55.$$
4. **Takeaway**: Because the next state $$s_2$$ has a high value ($8.0$), Q-Learning pulls $$Q(s_1, \text{Right})$$ upward by $+0.55$ even though the immediate step cost $-1$—propagating future reward backward one step at a time.

# Reinforcement Learning: Learning from Interaction

![Reinforcement Learning Diagram]({{ site.baseurl }}/img/chapter_img/chapter20/reinforcement_learning_diagram.png)
*Hình ảnh: Sơ đồ Reinforcement Learning với agent, environment, actions và rewards*

## 1. Concept Overview

Reinforcement learning represents a fundamentally different learning paradigm than the supervised and unsupervised learning we've studied. Instead of learning from labeled examples or discovering patterns in unlabeled data, RL agents learn by interacting with an environment, taking actions, observing outcomes, and receiving rewards. The agent's goal is to discover a policy—a strategy for choosing actions—that maximizes cumulative reward over time. This trial-and-error learning with delayed rewards mirrors how humans and animals learn many skills: we try actions, experience consequences, and gradually improve our behavior to achieve desired outcomes.

Understanding RL requires appreciating what makes it challenging compared to supervised learning. In supervised learning, we have correct answers for every input—the model learns from examples of optimal behavior. In RL, we only have rewards indicating how good outcomes were, not which specific actions were optimal. The agent must explore different actions to discover which lead to high rewards, creating an exploration-exploitation tradeoff: should we exploit known good actions or explore potentially better alternatives? Moreover, rewards are often delayed—an action's consequences might not be apparent until many steps later (in chess, moves early in the game affect victory or defeat much later). Credit assignment becomes challenging: which of the many actions taken contributed to the final reward?

The mathematical framework of Markov Decision Processes provides elegant formalization of sequential decision-making under uncertainty. States represent the environment's configuration, actions are choices available to the agent, transitions describe how actions change states (potentially stochastically), and rewards provide learning signal. The Markov property—that the future depends only on the present state, not the full history—simplifies analysis while being approximately true for many real-world problems when states are chosen appropriately. Value functions quantify the expected future reward from states or state-action pairs, providing targets for learning. Policies map states to actions, with the optimal policy selecting actions maximizing expected cumulative reward.

The connection to deep learning through Deep Reinforcement Learning enables RL to scale to high-dimensional state spaces like images and large action spaces. Neural networks approximate value functions or policies, learning from experience through gradient descent. This combination has achieved remarkable success: AlphaGo mastering Go through self-play, Atari game playing from pixels, robotic manipulation learning from trial and error, and sophisticated language model alignment through reinforcement learning from human feedback (RLHF). Understanding RL fundamentals provides foundation for these deep RL methods covered in the next chapter.

## 2. Mathematical Foundation

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#060b18;" src="{{ site.baseurl }}/public/videos/reels/rl-isometric-mdp-explore.mp4"></video>
</div>

61-second narrated visual walkthrough (Vietnamese voiceover): animating the Agent–Environment loop $$(s_t, a_t, r_{t+1}, s_{t+1})$$, contrasting short-sighted vs far-sighted discount factor $$\gamma \in [0, 1]$$, balancing Exploration and Exploitation via $$\varepsilon$$-greedy, and raising a 3D isometric Q-Learning value hill via Bellman backups.

A Markov Decision Process (MDP) is defined by the tuple $$(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$$:

- $$\mathcal{S}$$: State space (all possible environment configurations)
- $$\mathcal{A}$$: Action space (choices available to agent)
- $$\mathcal{P}$$: Transition function $$P(s_{t+1}\vert s_t, a_t)$$ (dynamics)
- $$\mathcal{R}$$: Reward function $$R(s_t, a_t, s_{t+1})$$ (feedback)
- $$\gamma \in [0,1)$$: Discount factor (balancing immediate vs future rewards)

The agent follows a policy $$\pi(a\vert s)$$—probability of action $$a$$ in state $$s$$. The goal is finding optimal policy $$\pi^*$$ maximizing expected return:

$$J(\pi) = \mathbb{E}_{\tau \sim \pi}\left[\sum_{t=0}^\infty \gamma^t r_t\right]$$

where $$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$$ is a trajectory.

### Value Functions

The state value function quantifies expected return starting from state $$s$$:

$$V^\pi(s) = \mathbb{E}_{\pi}\left[\sum_{t=0}^\infty \gamma^t r_t \mid s_0 = s\right]$$

The action-value function (Q-function) includes the first action:

$$Q^\pi(s,a) = \mathbb{E}_{\pi}\left[\sum_{t=0}^\infty \gamma^t r_t \mid s_0 = s, a_0 = a\right]$$

These satisfy Bellman equations expressing recursive relationships:

$$V^\pi(s) = \sum_a \pi(a|s) \sum_{s'} P(s'|s,a)[R(s,a,s') + \gamma V^\pi(s')]$$

$$Q^\pi(s,a) = \sum_{s'} P(s'|s,a)[R(s,a,s') + \gamma \sum_{a'} \pi(a'|s') Q^\pi(s', a')]$$

The optimal value functions satisfy Bellman optimality equations:

$$V^*(s) = \max_a \sum_{s'} P(s'|s,a)[R(s,a,s') + \gamma V^*(s')]$$

$$Q^*(s,a) = \sum_{s'} P(s'|s,a)[R(s,a,s') + \gamma \max_{a'} Q^*(s', a')]$$

The optimal policy is greedy with respect to $$Q^*$$: $$\pi^*(s) = \arg\max_a Q^*(s,a)$$.

### Dynamic Programming and Value Iteration

When the transition dynamics $$P(s' \mid s, a)$$ and reward function $$R(s, a)$$ of a finite MDP are known (the model-based setting), **Value Iteration** computes the optimal value function $$V^*$$ directly by repeatedly applying the Bellman optimality operator $$\mathcal{T}^*$$:

$$
V_{k+1}(s) = (\mathcal{T}^* V_k)(s) = \max_{a \in \mathcal{A}} \left[ R(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V_k(s') \right], \qquad \forall s \in \mathcal{S}.
$$

For $$\gamma \in [0, 1)$$, $$\mathcal{T}^*$$ is a $$\gamma$$-contraction in the $$\ell_\infty$$ norm: $$\Vert \mathcal{T}^* U - \mathcal{T}^* V \Vert_\infty \le \gamma \Vert U - V \Vert_\infty$$. By the Banach fixed-point theorem, $$\{V_k\}$$ converges to the unique fixed point $$V^*$$ from any initialization $$V_0$$. Once $$\Vert V_{k+1} - V_k \Vert_\infty < \varepsilon$$, the optimal policy is extracted greedily:

$$
\pi^*(s) = \arg\max_{a \in \mathcal{A}} \left[ R(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V^*(s') \right].
$$

```python
import numpy as np

def value_iteration(P: np.ndarray, R: np.ndarray, gamma: float = 0.9, tol: float = 1e-6):
    """P: (S, A, S) transition probabilities; R: (S, A) expected rewards."""
    S, A, _ = P.shape
    V = np.zeros(S)
    while True:
        Q = R + gamma * (P @ V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    policy = np.argmax(R + gamma * (P @ V), axis=1)
    return V, policy
```


### Q-Learning

Q-learning learns $$Q^*$$ without knowing transition probabilities through temporal difference learning:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha[r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)]$$

The update uses observed reward $$r_t$$ and estimated future value $$\max_{a'} Q(s_{t+1}, a')$$ to improve current estimate $$Q(s_t, a_t)$$. This bootstrapping—using one estimate to improve another—enables learning from experience without environment model.

## 3. Example / Intuition

Consider training an agent to play a simple game: navigate a 5×5 grid to reach a goal. States are positions (25 states), actions are {up, down, left, right}, reward is +10 at goal, -1 elsewhere (encouraging reaching goal quickly).

Initially, Q-values are random. The agent starts at (0,0), takes random actions. After wandering, it accidentally reaches goal at (4,4), receiving +10 reward. Q-learning updates:

$$Q((4,3), \text{right}) \leftarrow Q((4,3), \text{right}) + \alpha[10 + 0 - Q((4,3), \text{right})]$$

The Q-value for "go right from position next to goal" increases. Next time the agent reaches (4,3), it's more likely to go right (if using ε-greedy policy based on Q-values).

After more episodes, values propagate backward. Q((4,2), right) increases because it leads to (4,3) which now has high Q-value. Eventually, optimal Q-values form gradient pointing toward goal from every state, and the agent learns to navigate directly to goal from any starting position.

### Application: ε-greedy in recommendation feeds

Video/product feeds also face **exploration–exploitation**: always showing “safe” content locks users in a preference bubble (*filter bubble*); you sometimes need to **explore** new topics.

**ε-greedy** is common: with probability $$1-\varepsilon$$ pick the model’s best action/item (exploit); with probability $$\varepsilon$$ pick at random (explore). Example $$\varepsilon=0.1$$ → ~90% optimal, ~10% random.

![ε-greedy 90% / 10%]({{ site.baseurl }}/img/chapter_img/chapter20/recsys_epsilon_greedy.jpg)
*Figure: ε-greedy — mostly follow the optimal choice, occasionally try at random. (Illustration from a recommendation-system explainer video)*

![ε-greedy detail in ranking]({{ site.baseurl }}/img/chapter_img/chapter20/recsys_epsilon_greedy_detail.jpg)
*Figure: Deliberate exploration can surface new topics (e.g. “tech”) even when the model is confident in older interests. (Illustration from a recommendation-system explainer video)*

In recsys the “reward” may be watch-time, likes, or a multi-objective blend — still the familiar MDP/bandit tradeoff between exploration and exploitation.

## 4. Code Snippet

```python
import numpy as np

class GridWorld:
    """Simple grid environment for RL demonstration"""
    
    def __init__(self, size=5):
        self.size = size
        self.goal = (size-1, size-1)
        self.state = (0, 0)
    
    def reset(self):
        self.state = (0, 0)
        return self.state
    
    def step(self, action):
        """Execute action, return (next_state, reward, done)"""
        actions = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # up,down,left,right
        dx, dy = actions[action]
        
        x, y = self.state
        new_x = max(0, min(self.size-1, x + dx))
        new_y = max(0, min(self.size-1, y + dy))
        
        self.state = (new_x, new_y)
        reward = 10 if self.state == self.goal else -1
        done = self.state == self.goal
        
        return self.state, reward, done

# Q-Learning
env = GridWorld(size=5)
Q = np.zeros((5, 5, 4))  # Q(state, action)

alpha = 0.1  # Learning rate
gamma = 0.9  # Discount
epsilon = 0.1  # Exploration

print("Training Q-Learning agent...")

for episode in range(500):
    state = env.reset()
    total_reward = 0
    
    for step in range(100):
        # ε-greedy action selection
        if np.random.rand() < epsilon:
            action = np.random.randint(4)
        else:
            action = Q[state].argmax()
        
        next_state, reward, done = env.step(action)
        total_reward += reward
        
        # Q-learning update
        best_next_action = Q[next_state].max()
        Q[state + (action,)] += alpha * (reward + gamma * best_next_action - Q[state + (action,)])
        
        state = next_state
        
        if done:
            break
    
    if episode % 100 == 0:
        print(f"Episode {episode}: Reward = {total_reward}")

print("Learned optimal policy!")
```

## 5. Related Concepts

RL connects to control theory, operations research, and economics through optimal decision-making under uncertainty. Dynamic programming provides algorithms for computing optimal policies when environment dynamics are known. RL extends this to unknown dynamics, learning through interaction.

RL relates to supervised learning through imitation learning and inverse RL. Rather than learning from rewards, agents can learn from demonstrations (supervised), or infer reward functions from expert behavior (inverse RL).

## 6. Fundamental Papers

**["Reinforcement Learning: An Introduction" (2018)](http://incompleteideas.net/book/the-book-2nd.html)**  
*Authors*: Richard Sutton, Andrew Barto  
The definitive RL textbook, establishing mathematical foundations and core algorithms. Essential reading for anyone studying RL.

**["Playing Atari with Deep Reinforcement Learning" (2013)](https://arxiv.org/abs/1312.5602)**  
*Authors*: Volodymyr Mnih et al.  
DQN showed deep learning + RL could learn to play Atari games from pixels, launching deep RL revolution. Combined Q-learning with deep neural networks, experience replay, and target networks.

## Common Pitfalls and Tricks

Exploration-exploitation tradeoff is important. Pure exploitation (always best known action) never discovers better alternatives. Pure exploration (random actions) doesn't use learned knowledge. ε-greedy, softmax policies, or UCB-based methods balance both.

## Key Takeaways

Reinforcement learning trains agents through interaction with environments, learning policies that maximize cumulative rewards through trial and error. MDPs formalize sequential decision-making with states, actions, transitions, and rewards. Value functions estimate expected future returns, providing targets for learning. Q-learning learns optimal action-values through temporal difference updates, enabling learning without environment model. The exploration-exploitation tradeoff requires balancing discovering new strategies versus using known good ones. RL's delayed reward and credit assignment challenges make it harder than supervised learning but enable applications where supervision is unavailable or expensive.

<!-- video-references -->

## Video references

Some figures in this lesson are screenshots from the following videos (Machine Learning Thực Chiến). URLs kept for attribution and further viewing:

- [Recommendation algorithms (TikTok-style)](https://www.facebook.com/reel/1444915507374636)

## Video tham khảo

- **xem trước** [RL Course by David Silver - Lecture 1: Introduction to Reinforcement Learning](https://www.youtube.com/watch?v=2pWv7GOvuf0) — Google DeepMind, English. Reward, policy, and value.
- [RL Course by David Silver - Lecture 2: Markov Decision Process](https://www.youtube.com/watch?v=lfHX2hHRMVQ) — Google DeepMind, English. States, actions, and the Bellman equation are this lesson's mathematics.
- [Reinforcement Learning with Neural Networks: Essential Concepts](https://www.youtube.com/watch?v=9hbQieQh7-o) — StatQuest with Josh Starmer, English. The same objects once a neural net is allowed to represent them, which the lesson previews.
