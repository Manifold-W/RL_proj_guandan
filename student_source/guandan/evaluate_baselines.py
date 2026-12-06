"""Evaluate the deterministic greedy baseline against random and a PPO checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import greedy_baseline, random_baseline
from .features import encode
from .gamecore.engine import GameCore
from .model import Model


def load_ppo(checkpoint):
    state = torch.load(checkpoint, map_location="cpu")
    config = state["config"]
    model = Model(config["hidden"])
    policy = state["policy"]
    if policy and all(key.startswith("module.") for key in policy):
        policy = {key.removeprefix("module."): value for key, value in policy.items()}
    model.load_state_dict(policy, strict=True)
    model.eval()
    return model, int(config["capacity"])


def evaluate_matchup(opponent, episodes, seed, model=None, capacity=128):
    wins = 0
    for episode in range(episodes):
        game_seed = seed + episode // 2
        greedy_team = episode % 2
        rng = np.random.default_rng(np.random.SeedSequence([game_seed, episode]))
        game = GameCore()
        game.reset(
            seed=game_seed,
            level="234567890JQKA"[game_seed % 13],
            tribute_count=game_seed % 3,
        )
        turns = 0
        with torch.inference_mode():
            while not game.done:
                view = game.view(game.current)
                arrays, options, _ = encode(view, capacity)
                if game.current % 2 == greedy_team:
                    action_index = greedy_baseline(view, options)
                elif opponent == "random":
                    action_index = random_baseline(arrays, rng)
                else:
                    obs = torch.from_numpy(arrays["obs"]).unsqueeze(0)
                    candidates = torch.from_numpy(arrays["candidates"]).unsqueeze(0)
                    scores, _ = model(obs, candidates)
                    action_index = scores[0, : len(options)].argmax().item()
                game.step(options[action_index])
                turns += 1
                if turns > 5000:
                    raise RuntimeError("Evaluation game did not terminate")
        if game.rewards[greedy_team] > 0:
            wins += 1
        if (episode + 1) % 100 == 0:
            print(f"{opponent}: {episode + 1}/{episodes} games", flush=True)
    return {"games": episodes, "wins": wins, "win_rate": wins / episodes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=400000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    if args.output.exists():
        parser.error("output already exists")
    torch.set_num_threads(1)
    model, capacity = load_ppo(args.checkpoint)
    results = {
        "greedy_vs_random": evaluate_matchup(
            "random", args.episodes, args.seed, capacity=capacity
        ),
        "greedy_vs_ppo": evaluate_matchup(
            "ppo", args.episodes, args.seed, model=model, capacity=capacity
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
