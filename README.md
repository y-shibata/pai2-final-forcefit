# pai2-final-forcefit

Physical AI 応用編2 最終課題。UR3e ＋ Robotiq 2F-85 で爪つきコネクタをはめ込む作業を Isaac Lab 3.1.0（Isaac Sim 6.3）で再現し、
「カメラから受け側が見えなくなるとき、力覚を入力にした学習ははめ込みを仕上げられるか」を調べる。

- `scripts/` : 評価（`snap_rollout_batch.py`）・お手本役・推論サーバー（`policy_server.py`）・部品づくり・データ変換・学習と集計
- `assets/`  : 自作の爪つきコネクタのモデル。[ロボットのモデル](#使ったソフトと版)は同梱しない
- `results/` : [E2 の評価結果](#評価結果)をまとめた CSV

最初のコミットは、2026 年 11 月に作った試作をそのまま取り込んだもの。学習済みの重み・データ・第三者のコードは含めない。
結果はシミュレーターの中だけのもので、実機では確かめていない。
このリポジトリのライセンスは [MIT](LICENSE)。

学習環境にも、推論サーバーを起動する Python（`LEROBOT_PY`）の環境にも、LeRobot 0.7.1 を入れる。
0.7.0 で作った `.venv-lerobot` は削除して作り直す。`scripts/cloud_train.sh` は LeRobot の版が 0.7.1 と異なると停止する。
ACT・SmolVLA・Diffusion Policy・X-VLA・π0.5 の学習スクリプトは、`--trackio.enable=false` で Trackio による学習の記録を止める。

当初の評価（E0〜E2）は Isaac Lab 2.3.2 と LeRobot 0.7.0 で行った。E2 は Isaac Lab 3.1.0 で再評価し、[評価結果](#評価結果)にまとめた。
2.3.2 向けのコードは Git の履歴に残っている（タグ名は `isaaclab-2.3.2` を予定）。

## シミュレーターの起動

E2 の評価とお手本集め（`scripts/adm_run.sh`）では、`$ISAACLAB_DIR` を作業ディレクトリにして `$ISAAC_ENV/bin/python` を直接起動する。
どちらの起動スクリプトも、利用データの送信を止めるため、シミュレーターに `NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED=1` を渡す。親の環境に別の値があっても 1 にする。
物理エンジンは `snap_rollout_batch.py` と `snap_adm.py` の `--physics` で指定する。`ovphysx` が既定で、`isaacsim_physx` も選べる。
どちらも指定値を `meta.json` の `physics` に記録する。
四元数は引数と記録では従来どおり `wxyz` の順で扱う。Isaac Lab に渡すときに `xyzw` に変換し、受け取るときに `wxyz` に戻す。

### お手本集め

`scripts/adm_run.sh <名前>` は、このリポジトリの `scripts/` から `snap_adm.py`（`SCRIPT` で変更可）を起動する。
`$HOME/isaac_ws/ur3e_force_vla/logs/adm_<名前>.pid` には Python の PID だけを 1 列で記録する。

| `adm_run.sh` の終了値 | 意味 |
| --- | --- |
| 0 | ログに `[R] DONE` で始まる行があり、Python が正常終了した。完了行の後に 60 秒待っても終了せず、スクリプトが停止した場合や、既存の `meta.json` を確認して収集を飛ばした場合も含む |
| 1 | Python の異常終了、完了行の欠落、作業ディレクトリへの移動やログの初期化の失敗 |
| 2 | 同意の環境変数が未設定、または Isaac Lab 用の Python を実行できない |
| 3 | 制限時間（`ADM_LIMIT_S`、既定 900 秒）を超えて停止した |

## カメラの設定と受け側の見え方

- `scripts/snap_rollout_batch.py` の `--front_eye X Y Z` で固定カメラの位置を、`--front_look X Y Z` で見る点を指定する。どちらも各環境の原点を基準とした座標（m）で表す。
- `--wrist_pos X Y Z` と `--wrist_rot W X Y Z` で、取り付け先のリンクから見た手首カメラの位置（m）と向き（ROS の単位四元数）を指定する。
- `--front_focal` と `--wrist_focal` は Isaac Lab の `PinholeCameraCfg.focal_length`（cm）に渡す。既定値はそれぞれ 24 と 12。

### カメラの画像を黒くする

`--blank_cams` に `front`（固定カメラ）や `wrist`（手首カメラ）を指定すると、入力数を変えずにその画像を全画素 0 にする。指定しない場合は両方の画像をそのまま使う。
固定カメラだけで学習・評価するには、データ変換の `scripts/build_lerobot_dataset.py` と推論サーバーの `scripts/policy_server.py` の両方に `--blank_cams wrist` を付ける。変換時の指定はデータセット直下の `blank_cams.json` に残る。
学習済みモデルがどちらのカメラに頼るかを調べるときは、推論サーバーだけに `--blank_cams front` と `--blank_cams wrist` を別々に指定して評価する。

### 可視率の記録と確認

`--vis_log` を付けると、受け側の上面に置いた点をカメラごとに 20 Hz で判定する。
「見えている」「画像の外」「画像の内側で見えていない」の 3 つの割合は、どれも**上面に置いた全点の数**を分母とし、合計は 1 になる。

画像内の各点について、点までの距離とその画素の距離をカメラの光軸方向で比べる。差の絶対値が `--vis_tol_mm`（既定 3 mm）以下なら、同じ面が見えていると数える。
斜めから見ると、この許容差に相当する上面からの高さは小さくなる。その高さまでの小さな突起も同じ面と数える。
手前に物がある場合や、背景しか写っていない場合、距離が取得できない場合は「画像の内側で見えていない」に含める。

`--shot_env` で選んだ環境では、各回の最初、接触を初めて検出したとき、最後の画像を `ep_XXXX/vis_<カメラ名>_<4 桁のフレーム番号>.png` に保存する。
緑は見えている点、赤は手前に物がある点、黄は上面が写っていない点を示す。壁を非表示にする `--cutaway` とは併用できない。

`python scripts/agg_vis.py run1 run2 --out vis.csv` で、先端の高さ 1 mm ごとに各カメラの可視率の平均・中央値・最小値とフレーム数を出力する。
カメラ設定と許容差が同じ出力先を指定する。通常は各 `meta.json` の `episodes_info` にある回だけを集計する。
`--allow-partial` を付けると、`meta.json` がない出力先については残っているすべての回を読み込む。

## E2 の評価と集計

重みと学習データを用意した Linux 環境で、リポジトリの直下から実行する。

### 評価環境と重みの置き場

E2 の評価では、相対パスはリポジトリ直下を基準に絶対パスへ変換する。
評価とお手本集めの前に、利用者は Isaac Sim の配布元が定める使用許諾とプライバシーに関する条件を確認する。同意する場合に限り、表の末尾の 3 変数を自分で設定する。
スクリプトはその値を子プロセスに引き継ぐ。1 つでも未設定なら起動しない。

| 環境変数 | 用途 | 既定値 |
| --- | --- | --- |
| `PROTO` | ロボットの USD、試作時の重みと学習データを置いたディレクトリ | `$HOME/isaac_ws/ur3e_force_vla` |
| `ISAACLAB_DIR` | Isaac Lab 3.1.0 のディレクトリ | `$HOME/isaac_ws/IsaacLab3` |
| `ISAAC_ENV` | Isaac Lab 用の仮想環境 | `$ISAACLAB_DIR/.venv` |
| `LEROBOT_PY` | 推論サーバーを起動する Python | `$PROTO/.venv-lerobot/bin/python` |
| `OMNI_KIT_ACCEPT_EULA` | 利用者が同意時に `YES` を設定 | なし |
| `ACCEPT_EULA` | 利用者が同意時に `Y` を設定 | なし |
| `PRIVACY_CONSENT` | 利用者が同意時に `Y` を設定 | なし |

ロボットのモデルは `$PROTO/assets/ur3e_2f85.usda` から読む。`PROTO` を変えても、受け側と差し込み側の部品の場所は変わらない。
受け側は `$HOME/isaac_ws/ur3e_force_vla/assets/snap_socket/snap_socket.usd`、胴なしの差し込み側は `$HOME/isaac_ws/ur3e_force_vla/assets/snap_plug.usda` に置く。

固定カメラや手首カメラから受け側を隠すには、差し込み側に正方形の胴を付ける。Isaac Lab の環境でリポジトリ直下から次のように実行する。

```bash
python scripts/build_snap_parts.py --out assets/hood --hood_w 0.04 --hood_z0 0.015 --hood_t 0.006 --plug_name snap_plug_hood.usda
```

胴の一辺（`--hood_w`）、先端から胴の下面までの高さ（`--hood_z0`）、厚さ（`--hood_t`）は m で指定する。上の例では順に 40 mm、15 mm、6 mm になる。
`--plug_name` で出力ファイル名を決め、`snap_rollout_batch.py` に `--plug_usd assets/hood/snap_plug_hood.usda` を渡す。既定では胴なしの `snap_plug.usda` を作る。
胴を付けるときは、`--plug_name` で既定の `snap_plug.usda` 以外の名前を指定しないと、上書きを防ぐために処理が止まる。

`top` と `topwrist` は、このリポジトリの `train_runpod/` と `data/` を使う。
`base` と `cut` は `$PROTO/train_runpod/` にある同じ重みと、`$PROTO/data/ur3e_snap1_force` または `$PROTO/data/ur3e_snap1_noforce` の学習データを使う。
各条件の重みと学習データのパスは次の `list` で確認できる。一覧の `@PROTO@` は実行時に `PROTO` の値に置き換わる。

`hood`、`hood_more`、`hood_latch`、`hood_mix` は、差し込み側に同じ胴つきの部品（`assets/hood/snap_plug_hood.usda`）を使う。`topwrist` と同じ位置で上と手首の両方のカメラを使い、学習時も評価時も画像を黒くしない。
`hood` は ACT と SmolVLA を種 301・302 で評価する。`hood_more` は同じ配置（`hoodwrist`）・学習データ・重みで、SmolVLA に種 303・304 を追加する。

`hood_latch` と `hood_mix` は、どちらも SmolVLA を種 301・302 で評価する。
`hood_latch` は `hood` と同じく、爪のばねの強さを 4000 N/m に固定して集めたお手本で学習した重みを使う。評価時だけ爪の強さを 2000 N/m と 6000 N/m に変える。
`hood_mix` は、爪の強さが 2000・4000・6000 N/m のときに集めたお手本を混ぜて学習した重みを使う。評価時も 2000・4000・6000 N/m の 3 通りを試す。

胴つきの 4 グループの学習データと重みは、リポジトリ直下に用意する。

- `hood`、`hood_more`、`hood_latch`
  - 学習データは `data/hood_topwrist_force` と `data/hood_topwrist_noforce`
  - 重みは `train_runpod/<方策>_<force|noforce>_hood_topwrist/checkpoints/020000/pretrained_model`（方策は `act` または `smolvla`）
- `hood_mix`
  - 学習データは `data/hoodmix_topwrist_<force|noforce>`
  - 重みは `train_runpod/smolvla_<force|noforce>_hoodmix_topwrist/checkpoints/020000/pretrained_model`

キューは条件ごとに、出力先を作る前に次の照合を行う。後の条件で照合に失敗しても、それより前の条件の評価は実行され、結果は残る。

- 重みのリンクは最初に一度だけ解く。`checkpoints/last` の指す先が変わっても、設定の照合、ステップ番号の記録、推論には同じ実体のパスを使う。
- リンクを解いた後の `pretrained_model` の親ディレクトリ名は、`020000` のように半角数字だけで構成されている必要がある。先頭の 0 を含めてそのまま `ckpt_step` に記録する。`last` が実ディレクトリで学習ステップを特定できない場合は、サーバーを起動せずに終了値 5 で止まる。
- 重みの `train_config.json` にある `dataset.root` の末尾が学習データ名と一致し、`config.json` の `type` が条件の方策（`act` または `smolvla`）と一致することを確かめる。
- 学習データの `meta/stats.json` で `observation.images.front` と `observation.images.wrist` の `max` を調べる。全要素が 0 のカメラが、学習時に黒くする指定（`train_blank`）と一致することを確かめる。
- `blank_cams.json` の指定も `train_blank` と照合する。`top`、`topwrist`、`hood`、`hood_more`、`hood_latch`、`hood_mix` では必須で、`base` と `cut` ではファイルがある場合だけ照合する。

### 実行と再開

**Isaac Lab 3.1.0 で評価し直す前に、2.3.2 の結果を条件のディレクトリごと `out/e2/` の外へ移す。**
同じ出力先に有効な `done.json` と結果が残っていると、2.3.2 で完了した条件も飛ばされる。

```bash
python3 scripts/e2_conditions.py list
scripts/eval_queue_e2.sh
python3 scripts/agg_e2.py out/e2 --out out/e2/summary.csv --pair_out out/e2/pairs.csv
```

グループを省略すると、キューは `top`、`topwrist`、`base`、`cut`、`hood`、`hood_more`、`hood_latch`、`hood_mix` の順に全 64 条件を各 50 回評価する。

| 評価する条件 | 実行例 |
| --- | --- |
| 3 通りの爪の強さを混ぜて学習した SmolVLA の 12 条件（種 301・302） | `scripts/eval_queue_e2.sh hood_mix` |
| 評価時だけ爪の強さを変える 8 条件（胴つきの SmolVLA、種 301・302） | `scripts/eval_queue_e2.sh hood_latch` |
| 種を追加する 4 条件（胴つきの SmolVLA、種 303・304） | `scripts/eval_queue_e2.sh hood_more` |
| 胴つきの 8 条件（ACT と SmolVLA、種 301・302） | `scripts/eval_queue_e2.sh hood` |
| 胴なしの 32 条件 | `scripts/eval_queue_e2.sh top topwrist base cut` |
| 爪の強さを指定しない 44 条件 | `scripts/eval_queue_e2.sh top topwrist base cut hood hood_more` |

同意の 3 変数が 1 つでも未設定なら、どの評価も始まらない。キューは次の条件へ進む。
`cut` は SmolVLA の評価時だけ、固定カメラと手首カメラの画像を別々の条件で黒くする。

`out/e2/<条件名>/` の `condition.json` に、重みのステップ番号（`ckpt_step`）、学習データ名（`ckpt_dataset_name`）、方策の種類（`ckpt_policy_type`）、学習時と評価時に黒くしたカメラを記録する。環境変数から展開した絶対パスは記録しない。
胴つきの 4 グループでは差し込み側の部品の相対パスを `plug_usd` に記録する。`hood_latch` と `hood_mix` では評価時の爪の強さを `latch_k` に整数で記録する。`hood_mix` の 4000 N/m も明示する。完了時、再開時、集計時に、指定のある条件では値が条件表と一致し、指定のない条件では項目自体がないことを確認する。
`train_blank_verified` は学習時のカメラの照合に合格したことを表し、全条件で `true` になる。
`train_blank_source` は照合に使ったファイルを表し、統計だけなら `stats.json`、変換時の指定も確認した場合は `blank_cams.json+stats.json` になる。
同じ場所に `server.log`、`rollout.log` と、各回の `ep_XXXX/info.json`、`data.npz` が残る。
キューが画像を保存する種は既定で 301 のみなので、`hood_more` の画像は保存されない。追加の 4 条件でも画像を保存するには、初回の評価時に `RECORD_SEEDS="303 304" scripts/eval_queue_e2.sh hood_more` を実行する。
`RECORD_SEEDS` はキュー専用。1 条件を直接実行して画像を保存するには `RECORD=1 scripts/eval_e2.sh e2_top_act_force_s301` のように指定する。

推論サーバーのログに `[S] READY` で始まる行が出たら、ログを読み直して次の 2 点を照合する。各行が 1 行ずつあり、両方とも一致した場合だけ評価を始める。

- `[S] blank_cams=` のカメラが評価時の指定と一致する。黒くするカメラがなければ `none` と表示される。
- `[S] loaded ` で始まる行の `state_dim` が、力覚あり（`force`）では 10、力覚なし（`noforce`）では 4 である。SmolVLA の設定には追加学習前の次元が残るため、サーバーが学習データの統計から読み取った次元を使う。

評価スクリプトは全回を終えると推論サーバーに終了を要求し、その後に集計結果を書き出す。
サーバーが先に終了した場合、終了値が 0 で、`server.log` に `[S] DONE steps=` で始まり `steps` が 1 以上の整数である行があれば正常終了とみなす。
その後、評価の終了を最大 120 秒待つ。この上限は `run_condition` の引数 `finish_timeout`（秒）で変更できる。

次の条件がすべてそろうと、完了記録を一時ファイルに書き終えてから `done.json` として公開する。既存のファイルは上書きしない。

- 評価の終了値が 0。
- `rollout.log` に `[R] DONE` で始まる行がある。
- 評価終了時に推論サーバーが動いているか、すでに正常終了している。
- 評価終了後にもカメラと `state_dim` の照合に合格する。
- グループへのシグナル送信が拒否されず、子の生存確認、グループの停止確認、子の回収にすべて成功した。
- `condition.json` の条件名、回数、種が指定と一致し、`ckpt_step` が半角数字だけの文字列である。
- 条件名から条件表の行を引き、`ckpt_policy_type`、`ckpt_dataset_name`、`train_blank`、`eval_blank` がそれぞれ方策、学習データのディレクトリ名、学習時と評価時に黒くするカメラの一覧と一致する。カメラの指定がない場合も空の配列が必要で、`train_blank_verified` は真偽値の `true` である。
- `ep_XXXX/info.json` の番号が 0 から指定回数 − 1 まで過不足なくそろい、各ファイルの整数 `ep` がディレクトリの番号と一致する。`success` と `latched` はどちらも真偽値で、`success` が `true` の回は必ず `latched` も `true` である。
- 公開前に中断のシグナルを受けていない。

`done.json` には条件名、回数、完了時刻と、サーバーで確認した次元（`server_state_dim`）を記録する。
排他的な名前変更を使えない保存先では、一時ファイルに `done.json` というハードリンクを作り、一時ファイルの名前を削除する。
公開前に中断した場合は `done.json` を置かず、128 にシグナル番号を足した値を返す。公開後にシグナルを受けてもその条件は完了とし、終了値は 0 になる。

再開時と集計時には、`done.json` の `server_state_dim` が `force` では整数の 10、`noforce` では整数の 4 であることを確認する。真偽値や小数、`server_state_dim` のない旧形式の `done.json` は受け付けない。ログからの復元は行わない。
再実行時はこの確認に加え、`done.json` の `name` と `episodes` が条件名と指定回数に一致し、`condition.json` と全回の `info.json` が上記の確認に通った場合だけ、その条件を飛ばす。
**完了を確認できない出力先はそのまま残し、その条件の実行は終了値 3 で終わる。** ログを確認し、条件のディレクトリごと `out/e2/` の外へ移してから再開する。

| `eval_e2.sh` の終了値 | 意味 |
| --- | --- |
| 0 | 評価が完了した、または完了済みの条件を飛ばした |
| 2 | 引数の数や条件名が不正、起動時に SIGCHLD が無視されている、Isaac Lab 用の Python を実行できない、または同意の環境変数が未設定 |
| 3 | 未完了の出力先がある、再開時の確認に失敗した、出力先の作成や読み書きに失敗した、または完了記録を置けなかった |
| 4 | 重みのディレクトリがない、または胴つきの条件で差し込み側の部品ファイルがない |
| 5 | 重みのパスから学習ステップを特定できない、または方策、学習データ名、画像の統計やカメラの指定を照合できない |
| 6 | 推論サーバーの起動に失敗した、120 秒以内に行頭の `[S] READY` が出なかった、または評価開始前に終了した（準備完了直後を含む） |
| 7 | カメラ指定または重みの読み込みの行がない、複数ある、またはカメラや `state_dim` が条件と一致しない |
| 8 | 評価の起動失敗、終了値が 0 以外、完了行の欠落、完了記録を置く前の `condition.json`・`info.json` の不備、サーバーの正常終了後の待ち時間超過、または評価終了時にサーバーの異常終了を検出した |
| 9 | 評価が動いている間にサーバーの異常終了を検出した（終了値が 0 以外、行頭の `[S] DONE` がない、またはその行の `steps` が 1 以上の整数ではない） |
| 10 | グループへの TERM または KILL が拒否された、子の生存確認・停止・回収に失敗した、またはリーダーが回収済みでグループの停止を確認できなかった。完了記録は置かない |
| 129 / 130 / 143 | HUP / INT / TERM を受けて中断した |

終了値 3 の場合は標準エラーを確認する。「出力先を作成または読み書きできません」はディレクトリやログなどの入出力の失敗を、「完了の記録を置けませんでした」は `done.json` の作成・公開の失敗を示す。

サーバーと評価は別々のセッションで動く。停止時にリーダーが動いているグループには TERM を送り、リーダーの終了を最大 20 秒待つ。終了を確認した時点か期限に達した時点でグループに KILL を送り、リーダーを回収する。すでに終了している場合は待たずに KILL を送る。回収済みの番号やグループには送信しない。
グループへの TERM が拒否された場合は、同じグループへの KILL を 1 回試してから、リーダーの個別停止を試みる。KILL が通っても終了値は 10 になる。グループへの KILL が拒否された場合は、ほかのプロセスが残っている可能性を標準エラーに 1 行出し、リーダーの個別停止を試みる。
権限不足などで子の生存を確認できない場合は、その子の番号を標準エラーに 1 行出す。まだ回収していなければ、グループへの KILL、リーダーの個別停止、回収の順に試みる。回収済みと分かった場合も含め、生存確認に失敗したときは終了値 10 を優先する。
個別の停止に失敗した場合も、最後の回収は子ごとに最大 20 秒（`stop_timeout`）待つ。期限を過ぎたら標準エラーに通知し、ほかの子の停止を続ける。

キューと評価は、起動時に SIGCHLD が無視されていると子を回収できないため、子を起動せず終了値 2 で止まる。キューは不明なグループを指定した場合も 2 を返す。
キューは条件の間に 8 秒待つ。HUP、INT、TERM を受けると実行中の子に同じシグナルを送り、終了を待って中断する。子が完了記録を置いて 0 を返してもキューは止まる。待ち時間中ならすぐに止まる。この 3 種類のうち起動時に無視されていたものは、キューも評価も引き続き無視する。
条件の終了値が 129、130、143 ならキューも同じ値で止まる。6 または 7 が組み合わせを問わず 2 条件続いた場合や、10 が 1 回でも出た場合は、次の条件を始めずに終了値 1 で止まる。
最後まで進むと `QUEUE_DONE ok=成功数 ng=失敗数` を表示し、失敗があれば 1、全条件が成功なら 0 を返す。

### 集計と対の比較

集計では `done.json` と `condition.json` の `name` がどちらもディレクトリ名と一致し、両方の `episodes` が同じ正の整数であることを確認する。
再開時と同じ基準で、`server_state_dim`、`ckpt_step`、条件表との一致、`train_blank_verified`、各回の番号と `success`・`latched` の整合性を確認する。
これらの確認に通らない場合や、条件名の形式が不正、未完了、JSON の読み取り失敗、整数の `seed` の欠落や型違いがあった場合は、**その出力先だけを除き**、理由を標準エラーに出す。

次の場合は **集計全体を止める**。

- 終了値 2 になるのは、条件の出力先がない、2 つの CSV に同じファイルを指定した、条件名の末尾の種が記録と一致しない、または CSV の書き込みに失敗した場合。
- 終了値 3 になるのは、配置・方策・力覚・種の組み合わせが重複する場合、または個別の確認に通った結果のうち、同じ重みを使う条件で `ckpt_step`、`ckpt_dataset_name`、`ckpt_policy_type` のいずれかが異なる場合。条件表の重みのパスが同じなら、種や配置をまたいで照合する。矛盾があれば CSV を書き出す前に止まる。

次の各組では、同じ方策・力覚の結果が 2 配置分だけでも重みを照合する。組をまたいだ照合は行わない。

- `base`、`cut_front`、`cut_wrist`
- `hoodwrist`、`hoodk2000`、`hoodk6000`
- `hoodmixk2000`、`hoodmixk4000`、`hoodmixk6000`

`summary.csv` に成功率を、`pairs.csv` と標準出力に力覚の有無を比較した結果と McNemar 検定の両側の正確確率を出す。
`hood` と `hood_more` の SmolVLA は配置名 `hoodwrist` でまとめる。種 301・302 の結果がそろうと力覚あり・なし各 100 回で 100 組、種 301〜304 がそろうと各 200 回で 200 組を比較する。
両方の CSV の `group` 列で、`hood_latch` は `hoodk2000` と `hoodk6000` に、`hood_mix` は `hoodmixk2000`、`hoodmixk4000`、`hoodmixk6000` に分ける。種 301・302 がそろうと、配置ごとに力覚あり・なし各 100 回で 100 組を比較する。
対の比較は、`snap_rollout_batch.py` が同じ種・同じ回番号なら同じ初期条件を作ることを前提にしている。

## 評価結果

Isaac Lab 3.1.0 で E2 を再評価し、差し込み側の部品ごとに集計した。物理エンジンは全条件で `ovphysx`（`--physics` の既定値）を使った。
評価時の画像、学習データ、重みは容量が大きいため同梱しない。

| 差し込み側 | 成功数と成功率 | 力覚あり・なしの対の比較 |
| --- | --- | --- |
| 胴なし | [`results/e2_nohood.csv`](results/e2_nohood.csv) | [`results/e2_nohood_pairs.csv`](results/e2_nohood_pairs.csv) |
| 胴つき | [`results/e2_hood.csv`](results/e2_hood.csv) | [`results/e2_hood_pairs.csv`](results/e2_hood_pairs.csv) |

どの CSV でも `group` は配置名、`policy` は方策（`act` または `smolvla`）を表す。

- **胴なし**の `base` は既定の位置で固定カメラと手首カメラを使う。`cut_front` と `cut_wrist` は `base` と同じ重みを使い、評価時だけ前者は固定カメラ、後者は手首カメラの画像を黒くする。
  `top` と `topwrist` は固定カメラを真上に置く。`top` は学習時も評価時も手首カメラの画像を黒くし、`topwrist` は両方の画像をそのまま使う。
- **胴つき**は `topwrist` と同じく真上と手首の両方の画像を使う。`hoodwrist` は学習時も評価時も爪のばねの強さが 4000 N/m。`hoodk2000` と `hoodk6000` は評価時だけ強さを変える。
  `hoodmixk2000`、`hoodmixk4000`、`hoodmixk6000` は 2000・4000・6000 N/m のお手本を混ぜて学習する。末尾の数字は評価時の強さ（N/m）を示す。

**成功数の表**の `force` 列は、力覚を入力に使う場合は `force`、使わない場合は `noforce` になる。`seeds` には評価に使った種を `+` でつないで記す。
`episodes` は評価回数、`latched` は終了時に爪がはまっていた回数を表す。そのうち押すのをやめたと判定された回数が成功数（`success`）で、成功率（`success_rate`）は `success / episodes` で求める。

**対の比較**では、同じ配置・方策で種と回番号が一致する力覚あり・なしの結果を対にする。`pairs` は対の総数、`force_only` は力覚ありだけが成功した組数、`noforce_only` は力覚なしだけが成功した組数を表す。

`p_exact` は、力覚の有無で成否が分かれた組だけを対象とする両側の正確二項検定の p 値。`force_only` と `noforce_only` の合計を n、小さい方を k とする。
成功確率 1/2 で n 回試したときに成功が k 回以下となる確率を 2 倍し、上限を 1 とする。`pairs` が 0 なら空欄になる。

### SmolVLA の結果

この表には SmolVLA の結果だけを載せ、ACT の結果は CSV に収めた。
「力覚あり」「力覚なし」は成功数 / 評価回数、「ありのみ」「なしのみ」は片方だけが成功した組数を示す。

| `group` | 力覚あり | 力覚なし | ありのみ | なしのみ | `p_exact` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base` | 75/100 | 75/100 | 12 | 12 | 1.0 |
| `cut_front` | 73/100 | 72/100 | 20 | 19 | 1.0 |
| `cut_wrist` | 71/100 | 76/100 | 11 | 16 | 0.44206833839416504 |
| `top` | 73/100 | 45/100 | 34 | 6 | 8.364584573428147e-06 |
| `topwrist` | 81/100 | 87/100 | 8 | 14 | 0.28627872467041016 |
| `hoodwrist` | 142/200 | 113/200 | 46 | 17 | 0.0003367093494662382 |
| `hoodk2000` | 47/100 | 63/100 | 11 | 27 | 0.013852965261321515 |
| `hoodk6000` | 57/100 | 36/100 | 28 | 7 | 0.0005082604475319386 |
| `hoodmixk2000` | 43/100 | 43/100 | 17 | 17 | 1.0 |
| `hoodmixk4000` | 60/100 | 39/100 | 26 | 5 | 0.00019219517707824707 |
| `hoodmixk6000` | 58/100 | 30/100 | 33 | 5 | 4.255962267052382e-06 |

### CSV の再集計

胴なしの評価出力だけを `out/e2_nohood/` にまとめた場合は、次のコマンドで 2 つの CSV を作り直せる。

```bash
python3 scripts/agg_e2.py out/e2_nohood --out results/e2_nohood.csv --pair_out results/e2_nohood_pairs.csv
```

胴つきの 2 つの CSV を作るときは、`hood`、`hood_more`、`hood_latch`、`hood_mix` の 4 グループの評価出力を 1 か所にまとめて集計した。
`hoodwrist` の SmolVLA は種 301〜304 で、それ以外は種 301・302 で評価した。
この 4 グループの条件別ディレクトリだけを `out/e2_hood/` の直下に置くと、次のコマンドで作り直せる。

```bash
python3 scripts/agg_e2.py out/e2_hood --out results/e2_hood.csv --pair_out results/e2_hood_pairs.csv
```

## 使ったソフトと版

E2 の再評価に使った環境を示す。ソフト名とモデル名のリンクから公式の配布元を確認できる。

| 環境 | ソフト | 版 | 用途 |
| --- | --- | --- | --- |
| シミュレーター | [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html) | 6.3.0 | ロボットと部品の動作の再現、カメラ画像の生成 |
| シミュレーター | [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | 3.1.0 | お手本の収集と方策の並列評価 |
| シミュレーター | [ovphysx](https://pypi.org/project/ovphysx/) | 0.8.1 | E2 の再評価で全条件に使った物理エンジン |
| シミュレーター | [Newton](https://github.com/newton-physics/newton) | 1.9.0 | シミュレーターの環境に入っている依存ライブラリ |
| シミュレーター | [warp-lang](https://pypi.org/project/warp-lang/) | 1.20.1 | シミュレーターの環境に入っている依存ライブラリ |
| シミュレーター | [PyTorch](https://pytorch.org/get-started/locally/) | 2.11.0（CUDA 13.0 向け） | ロボットの状態や動作の計算 |
| 学習・推論 | [LeRobot](https://github.com/huggingface/lerobot) | 0.7.1 | ACT と SmolVLA の学習（`top`、`topwrist`、胴つきの全配置）と推論（全条件）。SmolVLA は [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) の重みから追加学習 |
| 学習・推論 | [PyTorch](https://pytorch.org/get-started/locally/) | 2.15.0 | 方策の学習・推論の計算 |

`base`、`cut_front`、`cut_wrist` では試作時に学習した重みを使った。その学習時の LeRobot の版はこの表の対象外とした。

このほか、スクリプトでは次の方策とロボットのモデルを扱う。

- [ForceVLA](https://github.com/ft-robotic/ForceVLA) では、手首の力とトルクを入力に加えて方策の学習・推論を行う。
- [openpi](https://github.com/Physical-Intelligence/openpi) は π0.5 の参照実装。`scripts/train_pi05.sh` では LeRobot 版の重み [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) から追加学習する。
- [Universal Robots UR3e と Robotiq 2F-85](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_robots_manipulator.html) はそれぞれ腕とグリッパーに使う。`scripts/build_ur3e_2f85.py` で Isaac Sim の公式のモデルをつなぎ、`ur3e_2f85.usda` を作る。

各ソフトとモデルの利用条件は、それぞれの配布元の定めに従う。
