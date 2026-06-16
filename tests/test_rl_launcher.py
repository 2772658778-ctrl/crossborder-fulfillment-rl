from crossborder_fulfillment_rl.rl_launcher import build_verl_command


def test_build_verl_command_uses_main_ppo_with_grpo_estimator():
    command = build_verl_command(
        model_path="Qwen/Qwen3-1.7B-Instruct",
        train_file="data/processed/rl/train.parquet",
        val_file="data/processed/rl/val.parquet",
        reward_path="src/crossborder_fulfillment_rl/rl_reward.py",
    )
    command_text = " ".join(command)
    assert "verl.trainer.main_ppo" in command_text
    assert "algorithm.adv_estimator=grpo" in command_text
    assert "reward.custom_reward_function.path=src/crossborder_fulfillment_rl/rl_reward.py" in command_text
