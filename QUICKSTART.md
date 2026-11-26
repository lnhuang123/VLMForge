# VLMForge 端侧 Quickstart

在 Apple Silicon Mac 和 Android 手机上运行同一套 **Qwen3.5-2B Q4_K_M**，验证图像问答，并各跑一次 `llama-bench`。Mac 使用 Metal，手机使用 Termux 的 CPU 后端。

从项目构建机取得以下三个文件。把同一张可读的柱状图保存为 `chart-smoke.png`，并提前记下最高柱的数值作为预期答案。

| 文件 | 构建机上的项目相对路径 |
| --- | --- |
| 主模型 | `models/gguf/qwen35-2b-Q4_K_M.gguf` |
| 视觉投影 | `models/gguf/mmproj-qwen35-2b-f16.gguf` |
| 测试图 | 将选好的 PNG 放到 Mac 的 `~/vlmforge/models/chart-smoke.png` |

两台设备使用 llama.cpp 提交 `5220a2d4040aa75f52678ebf52d77a0fba85de9f`。

## Mac · Metal

安装 Xcode Command Line Tools（`xcode-select --install`）和 Homebrew。将下面的服务器账号、地址和项目路径替换成实际值。

```bash
brew install cmake git
mkdir -p ~/vlmforge/models
cd ~/vlmforge

SERVER=user@server
PROJECT=/path/to/VLMForge
scp "$SERVER:$PROJECT/models/gguf/qwen35-2b-Q4_K_M.gguf" \
    "$SERVER:$PROJECT/models/gguf/mmproj-qwen35-2b-f16.gguf" models/

git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout --detach 5220a2d4040aa75f52678ebf52d77a0fba85de9f
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j 4 --target llama-cli llama-bench
```

先跑图像问答，再测速。检查回答是否与预期相符，以及 benchmark 表格的后端是否为 Metal。

```bash
D="$HOME/vlmforge/models"
MODEL="$D/qwen35-2b-Q4_K_M.gguf"

./build/bin/llama-cli -m "$MODEL" --mmproj "$D/mmproj-qwen35-2b-f16.gguf" \
  --image "$D/chart-smoke.png" --reasoning off -st --temp 0 -c 4096 -n 32 -ngl 99 \
  -p 'What is the value of the tallest bar? Reply with the number only.'

./build/bin/llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -r 3 \
  | tee ~/vlmforge/bench-mac-2b.txt
```

## Android · Termux CPU

从 F-Droid 或官方 GitHub Releases 安装 Termux。先在 Termux 安装依赖并启动 SSH 服务。 [Termux 安装说明](https://github.com/termux/termux-app#installation)

```bash
pkg update
pkg install -y git cmake clang make openssh libandroid-spawn
mkdir -p ~/vlmforge/models
whoami
passwd
sshd
```

让两台设备连同一个 Wi-Fi。在手机设置里查看 IP，把下面的示例值换成 Termux 的 `whoami` 输出和手机 IP，再在 Mac 上执行。

```bash
PHONE=u0_a123@192.168.1.23
D="$HOME/vlmforge/models"
scp -P 8022 "$D/qwen35-2b-Q4_K_M.gguf" "$D/mmproj-qwen35-2b-f16.gguf" \
  "$D/chart-smoke.png" "$PHONE:vlmforge/models/"
```

回到 Termux 构建。手机编译内存紧张时可把 `-j 4` 改成 `-j 2`。 [llama.cpp Android 构建说明](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md)

```bash
cd ~/vlmforge
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout --detach 5220a2d4040aa75f52678ebf52d77a0fba85de9f
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j 4 --target llama-cli llama-bench
```

传完文件并编译后，打开飞行模式，确认 Wi-Fi 已关闭，再执行以下命令。手机以 4 线程起步，已知性能核数量时可调整 `T` 并记录实际值。

```bash
D="$HOME/vlmforge/models"
MODEL="$D/qwen35-2b-Q4_K_M.gguf"
T=4

./build/bin/llama-cli -m "$MODEL" --mmproj "$D/mmproj-qwen35-2b-f16.gguf" \
  --image "$D/chart-smoke.png" --reasoning off -st --temp 0 -c 4096 -n 32 -ngl 0 -t "$T" \
  -p 'What is the value of the tallest bar? Reply with the number only.'

./build/bin/llama-bench -m "$MODEL" -ngl 0 -t "$T" -p 512 -n 128 -r 3 \
  | tee ~/vlmforge/bench-android-2b.txt
```

## 记录结果

记录设备型号、芯片、后端和线程数，保留两份 benchmark 输出。表中的 `pp512` 是 512-token 文本提示的处理吞吐，`tg128` 是 128-token 文本生成吞吐，单位均为 tok/s。每项在一次调用中重复三次。图像问答单独记录正确与否，视觉编码耗时不包含在上述文本吞吐里。 [llama-bench 说明](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
