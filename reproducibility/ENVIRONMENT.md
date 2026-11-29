# Environment

## Measuring machine
- Apple MacBook Pro, M4 Pro system-on-chip: 10 performance and 4 efficiency CPU cores, 20-core GPU, 16-core Neural Engine, 24 GB unified memory
- macOS 26.7.3 (build 25G342)
- Power: 60 W or larger adapter for the main campaign; five 4-bit Qwen2.5 variants on a 30 W adapter with the battery at or above 60% (see `logs/conditions.txt`); whole-system calibration run 1 on AC power, run 2 on battery power
- Display asleep during the whole-system calibration runs

## Software
- Python 3.12.16 (uv-managed venv)
- MLX 0.32.5, mlx-lm 0.32.2, zeus-apple-silicon 1.1.0
- llama.cpp build b12801 (Metal)
- Analysis: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, pyarrow 26.0.1
- Full package list of the measurement venv: `requirements-mac.txt`

## Cloud data
- ML.ENERGY leaderboard, `public/data` at commit `7885788e837b80ad172e02e6e8c47e8d0b85520e` (2026-02-16), fetched 2026-11-27
