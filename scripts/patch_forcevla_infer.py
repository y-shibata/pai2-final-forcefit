"""ForceVLA の公開コード（2026-01-27 の版）の推論の不具合を直す。何度実行しても同じ結果になる。

sample_actions() の繰り返しの中で、VLM 側の出力 prefix_out は None になる（キャッシュを使うため）。
公開コードはその None を力覚のトークンと連結しようとして止まる。
繰り返しの前に計算してある prefix_out_fix（同じ VLM 側の出力）を使うように直す。
学習時の計算（compute_loss）と同じ入力になる。
使い方: third_party/ForceVLA の中で python ../../scripts/patch_forcevla_infer.py
"""
p = "src/openpi/models/pi0_force.py"
s = open(p).read()
old = "            limoe_out = self.limoe(jnp.concatenate([prefix_out, force_tokens], axis=1)) ## prefix_out is vlm\n            v_t = self.action_out_proj(limoe_out[0][:, -self.action_horizon :] + suffix_out[:, -self.action_horizon :])\n            # v_t"
new = "            limoe_out = self.limoe(jnp.concatenate([prefix_out_fix, force_tokens], axis=1)) ## prefix_out_fix is vlm\n            v_t = self.action_out_proj(limoe_out[0][:, -self.action_horizon :] + suffix_out[:, -self.action_horizon :])\n            # v_t"
if new in s:
    print("already patched")
else:
    assert s.count(old) == 1
    open(p, "w").write(s.replace(old, new))
    print("patched")
