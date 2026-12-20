#!/bin/bash
# クラウドの GPU 機に、Ubuntu 機と同じ置き方（~/isaac_ws/{env_isaaclab,IsaacLab,ur3e_force_vla}）でシミュレーターと推論の環境を作る。
# 版は Ubuntu 機に合わせる: Isaac Sim 5.1.0、Isaac Lab v2.3.2、Python 3.11、torch 2.7.0+cu128、lerobot 0.7.0。
# 注意: Isaac Sim 5.1 の描画は NVIDIA ドライバー 595 系で異常終了する（580 系以下で使う）。
set -e
export TERM=xterm DEBIAN_FRONTEND=noninteractive ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq libglu1-mesa libxt6 libxrandr2 libxi6 libxcursor1 libxinerama1 libsm6 libice6 libgl1 libegl1 libvulkan1 vulkan-tools rsync ffmpeg git cmake build-essential curl > /dev/null
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; }
export PATH=$HOME/.local/bin:$PATH
vulkaninfo --summary 2>&1 | grep -i "deviceName" | head -2
mkdir -p ~/isaac_ws && cd ~/isaac_ws
[ -d env_isaaclab ] || uv venv -q env_isaaclab --python 3.11 --seed
source env_isaaclab/bin/activate
uv pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -q "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
[ -d IsaacLab ] || git clone -q --depth 1 -b v2.3.2 https://github.com/isaac-sim/IsaacLab.git
# flatdict 4.0.1 は新しい setuptools でビルドできないので、先に入れておく
pip install -q "setuptools<81" wheel
pip install -q --no-build-isolation flatdict==4.0.1
cd IsaacLab && ./isaaclab.sh --install none > ~/isaac_ws/isaaclab_install.log 2>&1; cd ..
python -c "import isaaclab, torch; print(\"isaaclab ok\", torch.__version__, torch.cuda.is_available())"
deactivate
cd ~/isaac_ws/ur3e_force_vla
[ -d .venv-lerobot ] || uv venv -q .venv-lerobot --python 3.12
uv pip install -q --python .venv-lerobot/bin/python "lerobot[smolvla]==0.7.0"
.venv-lerobot/bin/python -c "import lerobot, torch; print(\"lerobot ok\", torch.__version__, torch.cuda.is_available())"
echo SIM_SETUP_DONE
