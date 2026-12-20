# snap_rollout_batch.py に「制御側の押し切り」（--assist）を足す。冪等。
import shutil, sys
p = "scripts/snap_rollout_batch.py"
s = open(p).read()
if "--assist" in s:
    print("already patched"); sys.exit(0)
shutil.copy(p, p + ".bak_1123c")

def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old, s.count(old))
    s = s.replace(old, new)

rep('p.add_argument("--socket_usd"', '''p.add_argument("--assist", action="store_true", help="制御側の押し切り: 接触した後に手先が止まり、押す力も弱いままなら、制御側が決まった力で一定時間だけ押す")
p.add_argument("--assist_f", type=float, default=10.0, help="押し切りの力の目安 N（力の上限 f_limit より小さくする）")
p.add_argument("--assist_time", type=float, default=1.5, help="1 回の押し切りの長さ 秒。過ぎたら押すのをやめる")
p.add_argument("--assist_wait", type=float, default=1.0, help="止まったと見なすまでの時間 秒（押し切りの後の待ち時間も同じ）")
p.add_argument("--assist_stroke_mm", type=float, default=3.0, help="1 回の押し切りで指令を下げる量の上限 mm")
p.add_argument("--assist_speed", type=float, default=0.002, help="押し切りで指令を下げる速さ m/s")
p.add_argument("--assist_max", type=int, default=3, help="1 回の作業で押し切りを行う回数の上限")
p.add_argument("--socket_usd"''')
rep('"comp": torch.zeros(N, 3, device=dev), "ff"', '"comp": torch.zeros(N, 3, device=dev), "az": torch.zeros(N, 3, device=dev), "ff"')
rep('        step(cmd + S["comp"])\n', '        step(cmd + S["comp"] + S["az"])\n', 2)
rep('    S["comp"].zero_()\n    S["ff"].zero_()\n    tcp_start = tcp().clone()', '    S["comp"].zero_()\n    S["az"].zero_()\n    S["ff"].zero_()\n    tcp_start = tcp().clone()')
rep('"peg_z", "comp", "latch"]', '"peg_z", "comp", "latch", "az"]')
rep('''    n = 0
    while n < MAX_N and not all(fin):
        tcp_pos = tcp().clone()
''', '''    n = 0
    as_mode = [0] * N; as_seen = [False] * N; as_still = [0] * N; as_cool = [0] * N; as_t = [0] * N; as_n = [0] * N; as_az0 = [0.0] * N
    as_hist = []
    AS_WAIT = int(round(args.assist_wait / dtc)); AS_TIME = int(round(args.assist_time / dtc))
    while n < MAX_N and not all(fin):
        tcp_pos = tcp().clone()
        if args.assist and sock is not None:
            # 制御側の押し切り。使うのは手先の位置と力だけ（爪の状態や深さは見ない）
            zc = tcp_pos.cpu().numpy(); pw = -wrench[:, 2].cpu().numpy(); cz = (cmd[:, 2] + S["comp"][:, 2]).cpu().numpy()
            # 止まったかどうかは、直近 assist_wait 秒の手先の動きの幅で見る（指令の細かい揺れは 0.3 mm 未満なら止まったと見なす）
            as_hist = (as_hist + [zc])[-(AS_WAIT + 1):]
            as_rng = np.ptp(np.array(as_hist), axis=0).max(axis=1) if len(as_hist) > AS_WAIT else np.full(N, 1.0)
            for i in range(N):
                if fin[i] or outcome[i] is not None:
                    continue
                if pw[i] > F_CONTACT:
                    as_seen[i] = True
                if as_mode[i] == 0:
                    as_cool[i] -= 1
                    as_still[i] = as_still[i] + 1 if (as_seen[i] and pw[i] < 5.0) else 0
                    if as_still[i] >= AS_WAIT and as_rng[i] < 3e-4 and as_cool[i] <= 0 and as_n[i] < args.assist_max:
                        as_mode[i] = 1; as_t[i] = 0; as_n[i] += 1; as_az0[i] = float(S["az"][i, 2])
                else:
                    as_t[i] += 1
                    if pw[i] < args.assist_f:
                        S["az"][i, 2] = max(float(S["az"][i, 2]) - args.assist_speed * dtc, as_az0[i] - args.assist_stroke_mm / 1000.0)
                    if as_t[i] >= AS_TIME:
                        # 押すのをやめる: 指令を今の手先の高さに合わせる
                        S["az"][i, 2] = min(0.0, float(zc[i, 2]) - float(cz[i]))
                        as_mode[i] = 0; as_cool[i] = AS_WAIT; as_still[i] = 0
''')
rep('            r["latch"].append(latch_np[i].copy())\n', '            r["latch"].append(latch_np[i].copy())\n            r["az"].append(float(S["az"][i, 2]))\n')
rep('"max_comp_mm": float(np.abs(np.array(recs[i]["comp"])).max() * 1000) if nfr[i] else 0.0}', '"max_comp_mm": float(np.abs(np.array(recs[i]["comp"])).max() * 1000) if nfr[i] else 0.0, "assists": as_n[i]}')
rep('''              + " max_push=" + str(round(info["max_push_N"], 1)) + "N", flush=True)''', '''              + " max_push=" + str(round(info["max_push_N"], 1)) + "N" + (" assists=" + str(as_n[i]) if args.assist else ""), flush=True)''')
open(p, "w").write(s)
print("patched")
