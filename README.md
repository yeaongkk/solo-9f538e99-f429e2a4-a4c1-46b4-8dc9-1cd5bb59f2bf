# 双进程传感器标定 · 混合精度步进演练

用 FastAPI + NumPy 实现的单步训练演练：两个独立的 OS 进程分别持有自己那一组
传感器标定样本，按 FP32 计算线性回归均方误差梯度，再乘 loss scale 转成 FP16
回报。父进程收齐两边回报后决定：正常更新、整轮丢弃并减半倍数重试、或回滚到
原始训练状态。

另外提供**整数系数下发**链路：把 `/train` 得到的十进制线性模型
`y = slope*x + intercept` 转成只做整数运算的控制板系数包（有符号 16 位 `A`、
有符号 32 位 `B`、0～15 位移位 `s`），并支持按板上规则对单个读数试算。

## 启动

```bash
docker compose up --build          # http://127.0.0.1:8000/docs
```

或本地：

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

打开 <http://127.0.0.1:8000/docs>，用 `POST /train` 的 "Try it out"，请求体已带
示例；也可以直接：

```bash
python examples/rehearsal.py --base-url http://127.0.0.1:8000
```

## 请求（`POST /train`）

```json
{
  "processes": [
    {"process_id": "sensor-a",
     "segments": [{"readings": [1.0, 2.0, 3.0], "calibrations": [2.1, 4.2, 5.9]}]},
    {"process_id": "sensor-b",
     "segments": [{"readings": [1.5, 2.5], "calibrations": [3.0, 5.1]}]}
  ],
  "parameters": {"slope": 1.0, "intercept": 0.0},
  "momentum":   {"slope": 0.0, "intercept": 0.0},
  "step": 12,
  "scale": 8.0
}
```

- `processes` 必须恰好两组，`process_id` 互不相同。
- 每段 `readings` 与 `calibrations` 等长且非空。
- `parameters` / `momentum` / `step` 是当前训练状态；`scale` 是本轮 loss scale。
- 可选：`learning_rate`（默认 0.01）、`momentum_coefficient`（默认 0.9）、
  `retry_limits`（不填则用服务端配置，见下）。

## 协议（一次请求 = 一次同步步进）

1. **首轮**：两个 worker 进程各自对本组每段做 FP32 线性回归 MSE 梯度
   `g = [2/N·Σ(resid·x), 2/N·Σresid]`，乘 `scale` 后转 FP16；父进程**收齐两边**
   回报后才判断。
2. **任一边 FP16 溢出**：两边本轮 FP16 梯度都作废（即使另一侧有限）。scale
   减半，用**原样本**重试一次。
3. **重试额度**：
   - `reuse_segment_limit`：跨轮最多留用多少个样本段的未缩放 FP32 梯度；
   - `recompute_point_limit`：重试实际**重新计算**的读数点数上限。
   在额度内按点数优先留用（节省最多重算），其余重算；只要方案在额度内，
   **必须**完成这次重试。
4. **更新**：某轮两边都有限时，本轮 FP16 梯度按**本轮** scale 还原为 FP32，按
   样本（点数加权）平均，做**一次**动量更新，`step + 1`。
5. **回滚**：重试额度不够（方案放不进额度）或重试后仍溢出，返回原参数、原动量、
   原步号、`state_restored=true`，不产生更新。

服务端默认额度可用环境变量覆盖：
`CALIBRATION_REUSE_SEGMENT_LIMIT`（默认 4）、`CALIBRATION_RECOMPUTE_POINT_LIMIT`
（默认 64）、`CALIBRATION_ROUND_TIMEOUT`（默认 30 秒）、
`CALIBRATION_MP_START`（默认 `spawn`）。

## 响应要点

| 字段 | 含义 |
| --- | --- |
| `status` | `updated` / `updated_after_retry` / `rolled_back_retry_budget` / `rolled_back_overflow` |
| `parameters` / `momentum` / `step` | 返回后的训练状态 |
| `rounds[].overflow_processes` | 该轮溢出的进程 id（首轮整轮丢弃时非空） |
| `rounds[].processes[]` | 每个进程的 PID、是否溢出、溢出分量、留用/重算的段号与点数 |
| `rounds[].planned` | 该轮的重试方案：留用与重算的样本、重算点数、是否在额度内 |
| `retention` | **实际留用**的样本清单（`reused` / `recomputed`）与重算点数；回滚时为空 |
| `state_restored` | 是否原样返回了输入状态 |

## 整数系数下发（`POST /coefficients/export`）

控制板没有浮点单元，按下面的整数规则复现线性模型：

```
n = A * x + B        # 有符号 32 位乘加，A 为有符号 16 位、B 为有符号 32 位
y = n >> s           # 算术（有符号）右移，s 取 0～15
```

导出请求把十进制模型、绝对误差上限和读数闭区间一起提交（系数与误差均为
**十进制字符串**，不接受指数/NaN/无穷大）：

```json
{
  "slope": "1.5",
  "intercept": "0.25",
  "error_limit": "0.6",
  "reading_min": 0,
  "reading_max": 4095
}
```

服务端用 `decimal` 做**精确**运算，枚举移位 `s=0..15` 与全部 int16 `A`，对区间内
**每个整数读数**同时保证：

1. 乘加 `A*x + B` 落在有符号 32 位范围内（不溢出）；
2. 板上输出 `(A*x + B) >> s` 与原十进制模型 `slope*x + intercept` 的绝对误差
   不超过 `error_limit`。

存在合规编码时返回一组系数包，并附**实际**最大绝对误差及取得该误差的某个读数：

```json
{
  "package": {"reading_min": 0, "reading_max": 4095, "a": 3, "b": 1, "shift": 1},
  "slope": "1.5",
  "intercept": "0.25",
  "error_limit": "0.6",
  "max_abs_error": "0.25",
  "max_error_reading": 0
}
```

无合规编码时返回 **422** 并在 `detail` 说明原因，**不返回任何系数包**。搜索是
完备的：报无解即表示在板上字长与移位范围内不存在满足两条硬约束的 `(A, B, s)`。

### 板上试算（`POST /coefficients/trial`）

提交一个系数包和单个整数读数，按板上规则返回移位前的乘加值与移位后输出：

```json
{
  "package": {"reading_min": 0, "reading_max": 4095, "a": 3, "b": 1, "shift": 1},
  "reading": 100
}
```

- 读数超出转换器量程 `0..4095`、或不在系数包读数区间内 -> **422**；
- `A*x + B` 超出有符号 32 位范围 -> **422**（乘加溢出）；
- 正常时返回 `accumulated`（移位前）、`shift`、`output`（算术右移结果）。
  负数右移按 floor 语义，例如 `-37 >> 1 == -19`。

命令行演练：

```bash
python examples/coefficient_drill.py --base-url http://127.0.0.1:8000
```

## 实现结构

```
app/mathcore.py   纯 NumPy 数值核：FP32 梯度、scale→FP16、还原、样本加权平均、动量
app/worker.py     两个常驻子进程（spawn）+ 父进程句柄；重试复用同一对进程
app/training.py   协议编排：收齐回报、整轮丢弃、额度规划、重试、回滚
app/quantize.py   整数定点核：十进制精确搜索 (A,B,s)、约束复核、板上 A*x+B 后算术右移
app/schemas.py    Pydantic 请求/响应模型与校验（含系数导出/试算）
app/main.py       FastAPI 路由（/train、/coefficients/export、/coefficients/trial、/health、/docs）
tests/            数值核单测 + 走真实子进程的 API 端到端测试 + 定点搜索暴力枚举对拍
examples/rehearsal.py  正常步、单边溢出重试、额度不足三种演练
examples/coefficient_drill.py  系数导出、板上试算、无解与溢出报错演练
```

## 测试

```bash
pip install -r requirements-dev.txt
pytest -q
```

定点搜索的单测包含一个独立的全量暴力枚举参考实现，在小区间上对所有
`(shift, A, B)` 组合穷举，与求解器随机对拍，验证“有解不漏、无解不假”。
