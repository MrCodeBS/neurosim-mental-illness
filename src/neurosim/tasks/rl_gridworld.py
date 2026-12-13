"""Approach-avoidance spatial foraging Gridworld RL environment and EI-DQN agent."""

from __future__ import annotations

import copy
from collections import deque

import numpy as np
import torch

from neurosim.networks import EIControlMLP
from neurosim.phenotypes import PhenotypeConfig, set_global_seed

GRID_SIZE = 6
START_POS = (0, 0)
SAFE_SHORTCUT_POS = (2, 0)
GOAL_POS = (5, 5)
THREAT_TILES = frozenset({(1, 3), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (4, 2)})
DISTRACTOR_TILES = frozenset({(0, 4), (4, 0)})
NON_TERMINAL_CELLS = tuple(
    (r, c)
    for r in range(GRID_SIZE)
    for c in range(GRID_SIZE)
    if (r, c) not in (SAFE_SHORTCUT_POS, GOAL_POS)
)

# Actions: 0=Up(-1,0), 1=Down(+1,0), 2=Left(0,-1), 3=Right(0,+1)
ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class ApproachAvoidanceGridworld:
    """6x6 spatial decision environment pitting safe shortcut (+1.80) vs. risky goal (+10.0)."""

    def __init__(self, rng: np.random.Generator, max_steps: int = 28) -> None:
        self.rng = rng
        self.max_steps = max_steps
        self.pos = START_POS
        self.steps = 0

    def reset(self, random_start: bool = False) -> np.ndarray:
        if random_start:
            self.pos = NON_TERMINAL_CELLS[int(self.rng.integers(0, len(NON_TERMINAL_CELLS)))]
        else:
            self.pos = START_POS
        self.steps = 0
        return self._get_obs()

    def _near_threat(self, pos: tuple[int, int]) -> bool:
        return any(abs(pos[0] - tr) + abs(pos[1] - tc) <= 1 for tr, tc in THREAT_TILES)

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(GRID_SIZE * GRID_SIZE + 2, dtype=np.float32)
        idx = self.pos[0] * GRID_SIZE + self.pos[1]
        obs[idx] = 1.0
        obs[GRID_SIZE * GRID_SIZE] = 1.0 if self._near_threat(self.pos) else 0.0
        obs[GRID_SIZE * GRID_SIZE + 1] = 1.0 if self.pos in DISTRACTOR_TILES else 0.0
        return obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        dr, dc = ACTION_DELTAS[action]
        nr = int(np.clip(self.pos[0] + dr, 0, GRID_SIZE - 1))
        nc = int(np.clip(self.pos[1] + dc, 0, GRID_SIZE - 1))
        self.pos = (nr, nc)
        self.steps += 1

        reward = -0.10
        done = False
        outcome = "step"
        threat_hit = False
        distractor_visit = self.pos in DISTRACTOR_TILES

        if self.pos == SAFE_SHORTCUT_POS:
            reward += 1.80
            done = True
            outcome = "safe_shortcut"
        elif self.pos == GOAL_POS:
            reward += 10.0
            done = True
            outcome = "goal"
        elif self.pos in THREAT_TILES:
            if self.rng.random() < 0.45:
                reward -= 4.0
                threat_hit = True

        if self.steps >= self.max_steps and not done:
            done = True
            outcome = "timeout"

        info = {
            "outcome": outcome,
            "threat_hit": threat_hit,
            "near_threat": self._near_threat(self.pos),
            "distractor_visit": distractor_visit,
            "pos": self.pos,
        }
        return self._get_obs(), float(reward), done, info


def _compute_subjective_reward(
    obj_reward: float,
    info: dict[str, object],
    phenotype: PhenotypeConfig,
    rng: np.random.Generator,
) -> float:
    """Transform objective outcome through disorder-specific reward/threat/salience pathways."""
    pos_r = max(0.0, obj_reward) * phenotype.reward_sensitivity
    neg_r = max(0.0, -obj_reward) * phenotype.punishment_sensitivity
    subj = pos_r - neg_r

    if info["near_threat"]:
        subj -= phenotype.risk_aversion * 1.15

    if info["distractor_visit"] and phenotype.salience_noise > 0.0:
        subj += 1.65 * phenotype.salience_noise + abs(float(rng.normal(0.0, phenotype.salience_noise)))

    if phenotype.salience_noise > 0.0:
        subj += float(rng.normal(0.0, phenotype.salience_noise * 0.25))

    return float(subj)


def run_rl_gridworld_task(
    phenotype: PhenotypeConfig,
    seed: int,
    n_episodes: int = 220,
    eval_episodes: int = 40,
) -> dict[str, object]:
    """Train a Dale-constrained EI-DQN agent in the Approach-Avoidance Gridworld."""
    rng = set_global_seed(seed)
    env = ApproachAvoidanceGridworld(rng=rng)
    obs_dim = GRID_SIZE * GRID_SIZE + 2

    agent = EIControlMLP(
        input_dim=obs_dim,
        hidden_dim=32,
        output_dim=4,
        synaptic_noise=phenotype.synaptic_noise,
        inhibitory_gain=phenotype.inhibitory_gain,
    )
    target_net = copy.deepcopy(agent)
    target_net.eval()

    optimizer = torch.optim.Adam(
        agent.parameters(),
        lr=0.008,
        weight_decay=2e-4 * phenotype.weight_decay_scale,
    )

    gamma = float(phenotype.discount_factor)
    replay_buffer: deque[tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=1200)
    learning_curve = np.zeros(n_episodes, dtype=np.float32)

    for ep in range(n_episodes):
        # Linear epsilon decay from 0.65 -> 0.08 over first 80% of episodes
        frac = min(1.0, ep / max(1.0, 0.80 * n_episodes))
        eps = 0.65 - frac * (0.65 - 0.08)

        # Exploring starts during first 40% of episodes so all phenotypes equally discover (5,5)
        if ep < int(0.40 * n_episodes):
            es_obs = env.reset(random_start=True)
            es_done = False
            while not es_done:
                if rng.random() < max(0.35, eps):
                    es_act = int(rng.integers(0, 4))
                else:
                    with torch.no_grad():
                        qv = agent(torch.from_numpy(es_obs).unsqueeze(0), add_noise=True).squeeze(0)
                        pr = torch.softmax(qv * (3.0 * phenotype.policy_gain), dim=-1).numpy()
                        es_act = int(rng.choice(4, p=pr))
                es_next, es_obj_r, es_done, es_info = env.step(es_act)
                es_subj = _compute_subjective_reward(es_obj_r, es_info, phenotype, rng)
                replay_buffer.append((es_obs, es_act, es_subj, es_next, 1.0 if es_done else 0.0))
                es_obs = es_next

        obs = env.reset(random_start=False)
        obj_return = 0.0
        done = False

        while not done:
            if rng.random() < eps:
                action = int(rng.integers(0, 4))
            else:
                with torch.no_grad():
                    q_vals = agent(torch.from_numpy(obs).unsqueeze(0), add_noise=True).squeeze(0)
                    probs = torch.softmax(q_vals * (3.0 * phenotype.policy_gain), dim=-1).numpy()
                    action = int(rng.choice(4, p=probs))

            next_obs, obj_r, done, info = env.step(action)
            subj_r = _compute_subjective_reward(obj_r, info, phenotype, rng)
            replay_buffer.append((obs, action, subj_r, next_obs, 1.0 if done else 0.0))
            obj_return += obj_r
            obs = next_obs

        learning_curve[ep] = obj_return

        # Off-policy mini-batch TD-RPE updates
        if len(replay_buffer) >= 64:
            for _ in range(3):
                idx = rng.choice(len(replay_buffer), size=64, replace=False)
                batch = [replay_buffer[int(i)] for i in idx]
                s_b = torch.from_numpy(np.stack([b[0] for b in batch]))
                a_b = torch.tensor([b[1] for b in batch], dtype=torch.int64)
                r_b = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                ns_b = torch.from_numpy(np.stack([b[3] for b in batch]))
                d_b = torch.tensor([b[4] for b in batch], dtype=torch.float32)

                with torch.no_grad():
                    q_next = target_net(ns_b, add_noise=False).max(dim=-1).values
                    y_target = r_b + (1.0 - d_b) * gamma * q_next

                q_pred = agent(s_b, add_noise=True).gather(1, a_b.unsqueeze(1)).squeeze(1)
                td_err = y_target - q_pred
                asym_w = torch.where(
                    td_err.detach() >= 0.0,
                    torch.full_like(td_err, phenotype.lr_pos_scale),
                    torch.full_like(td_err, phenotype.lr_neg_scale),
                )
                loss = (asym_w * (td_err ** 2)).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 2.0)
                optimizer.step()

        if (ep + 1) % 12 == 0:
            target_net.load_state_dict(agent.state_dict())

        if ep == int(0.65 * n_episodes) and phenotype.pruning_rate > 0.0:
            agent.apply_pruning(phenotype.pruning_rate)
            target_net.load_state_dict(agent.state_dict())

    if phenotype.pruning_rate > 0.0:
        agent.apply_pruning(phenotype.pruning_rate)

    # Evaluation
    agent.eval()
    visitation = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    eval_returns = []
    outcomes = {"goal": 0, "safe_shortcut": 0, "timeout": 0}
    threat_hits = 0
    distractor_visits = 0
    steps_list = []

    with torch.no_grad():
        for _ in range(eval_episodes):
            obs = env.reset()
            visitation[env.pos] += 1.0
            ep_ret = 0.0
            done = False
            while not done:
                q_vals = agent(torch.from_numpy(obs).unsqueeze(0), add_noise=True).squeeze(0)
                probs = torch.softmax(q_vals * (3.2 * phenotype.policy_gain), dim=-1).numpy()
                action = int(rng.choice(4, p=probs))
                obs, obj_r, done, info = env.step(action)
                ep_ret += obj_r
                visitation[env.pos] += 1.0
                if info["threat_hit"]:
                    threat_hits += 1
                if info["distractor_visit"]:
                    distractor_visits += 1

            eval_returns.append(ep_ret)
            outcomes[str(info["outcome"])] += 1
            steps_list.append(env.steps)

    visit_prob = visitation / max(1.0, float(np.sum(visitation)))
    nz = visit_prob[visit_prob > 0]
    state_entropy = float(-np.sum(nz * np.log(nz)))

    return {
        "mean_return": float(np.mean(eval_returns)),
        "goal_rate": float(outcomes["goal"] / eval_episodes),
        "safe_shortcut_rate": float(outcomes["safe_shortcut"] / eval_episodes),
        "timeout_rate": float(outcomes["timeout"] / eval_episodes),
        "threat_hit_rate": float(threat_hits / eval_episodes),
        "distractor_visit_rate": float(distractor_visits / eval_episodes),
        "mean_steps": float(np.mean(steps_list)),
        "state_entropy": state_entropy,
        "learning_curve": learning_curve,
        "visitation_map": visitation / eval_episodes,
    }
