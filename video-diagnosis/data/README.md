# data/ — 数据口径、获取命令与预处理入口

本目录的数据**已随仓库一起复制**（源目录 `final-project\data\` 原地保留作存档）。按大数据政策：原始与预处理 npz 照常入库，等后续在仓库里 `.gitignore` 排除（本单不做 git，故未写 ignore 规则）。

## 两个域（严格同构，这是迁移实验成立的前提）

|:---:|:---:|:---:|:---:|:---:|
| 域 | 内容 | 序列 | 帧 | 切分 |
|:---:|:---:|:---:|:---:|:---:|
| A | MNIST 双数字块匀速运动（`moving_proc/`） | 12 帧 | 64×64 uint8 | train 10000 / val 500 / test 500 |
| B | 程序化 sprite 短剧（`sprite/`） | 12 帧 | 64×64 uint8 | train 2000 / val 300 / test 500 |

**两条域共用同一口径**：每条 12 帧，前 4 帧为模型输入、后 8 帧为预测目标；三个切分分别用 `seed` / `seed+1e6` / `seed+2e6` 生成，切分之间不会撞出同一条序列。

## 获取与预处理命令（真实入口，均在项目根执行）

```powershell
# 域 A：首次运行会经 torchvision 自动下载 MNIST 原始图到 data/mnist_raw（约 11 MB）
python scripts/data/gen_moving_data.py --out data/moving_proc --seed 0 --n-train 10000 --n-val 500 --n-test 500

# 域 B：全自研生成器，不读任何外部素材（零版权依赖）
python scripts/gen_sprite_data.py --out data/sprite --seed 0 --n-train 2000 --n-val 300 --n-test 500
```

脚本本体：`scripts/data/gen_moving_data.py`、`scripts/gen_sprite_data.py`；两个脚本的 docstring 里写明了全部参数默认值与输出文件清单。

产出：

- `moving_proc/moving_{train,val,test}.npz`（`frames` 字段，(N,12,64,64) uint8）+ `manifest.json` + `preview_train.png`
- `sprite/sprite_{train,val,test}.npz` + `manifest.json` + `preview_train.png`
- `mnist_raw/MNIST/raw/`：torchvision 下载的 MNIST 原始 idx 文件（生成器的输入）

## 本目录里 ≥10MB 的文件（逐个记录，标记入库 / 下载说明）

|:---|:---:|:---:|:---|
| 文件 | 大小 | 处置 | 说明 |
|:---|:---:|:---:|:---|
| `movingmnist/MovingMNIST/mnist_test_seq.npy` | 781.25 MB | 已入库 | 上游 MovingMNIST 原始序列；重建用 `gen_moving_data.py` 不需要它，它是来源存档 |
| `mnist_raw/MNIST/raw/train-images-idx3-ubyte` | 44.86 MB | 已入库 | torchvision 自动下载产物；删掉后重跑 `gen_moving_data.py` 会重新下载 |
| `mnist_raw/MNIST/raw/train-images-idx3-ubyte.gz` | 9.45 MB | 已入库 | 同上（压缩包原件） |
| `moving_proc/moving_train.npz` | 11.09 MB | 已入库 | 域 A 训练集，可由 `gen_moving_data.py --seed 0` 逐位重建 |
| `mnist_raw/MNIST/raw/t10k-images-idx3-ubyte` | 7.48 MB | 已入库 | 测试集图像（<10MB，仅作记录） |

完整的 `*.pt` / `*.npz` 逐个大小与标记见仓库根 `_migration/large_assets.csv`（43 个 ≥10MB 文件全部在 `video-diagnosis\` 下）。

## 注意

- `data/` 下不存在被清洗或改写的文件；本目录内容与源目录逐字节一致（MD5 抽查见 `_migration/md5_check.csv`）。
- 若只需要复现表格而不训练，不必重新生成数据：直接用 `checkpoints/` 与 `results/` 即可（`python scripts/eval/aggregate.py --root results --out report`）。
