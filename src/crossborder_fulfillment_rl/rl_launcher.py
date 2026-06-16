def build_verl_command(model_path: str, train_file: str, val_file: str, reward_path: str) -> list[str]:
    return [
        "python",
        "-m",
        "verl.trainer.main_ppo",
        "--config-path=config",
        "--config-name=ppo_trainer.yaml",
        f"data.train_files={train_file}",
        f"data.val_files={val_file}",
        f"actor_rollout_ref.model.path={model_path}",
        "algorithm.adv_estimator=grpo",
        f"reward.custom_reward_function.path={reward_path}",
        "reward.custom_reward_function.name=compute_score",
    ]
