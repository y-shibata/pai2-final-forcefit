"""ForceVLA の学習設定（src/openpi/training/config.py）に、UR3e のはめ込み用の設定を 2 つ足す。
  ur3e_snap1_forcevla : ForceVLA（力覚あり）
  ur3e_snap1_pi0      : π0（力覚なし）
どちらも LoRA、公開の π0 の重みから開始。何度実行しても同じ結果になる。
使い方: third_party/ForceVLA の中で python ../../scripts/patch_forcevla_config.py
"""
p = "src/openpi/training/config.py"
s = open(p).read()
if "ur3e_snap1_forcevla" in s:
    print("already patched")
    raise SystemExit
mark = "    #\n    # Debugging configs.\n"
assert s.count(mark) == 1
new = '''    TrainConfig(
        name="ur3e_snap1_forcevla",
        model=pi0_force.Pi0_GuidanceConfig(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotForcevlaDataConfig(
            repo_id="ur3e_snap1_fv_force",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.Pi0GuidanceWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=10_000,
        freeze_filter=pi0_force.Pi0_GuidanceConfig(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        batch_size=32,
    ),
    TrainConfig(
        name="ur3e_snap1_pi0",
        model=pi0.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotForcevlaDataConfig(
            repo_id="ur3e_snap1_fv_noforce",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=10_000,
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        batch_size=32,
    ),
'''
open(p, "w").write(s.replace(mark, new + mark))
print("patched")
