"""Block G5: macOS Low Power Mode as the Mac's power cap (the analogue of the GPU power caps / frequency limits in Camel and Where-Does-the-Energy-Go).
Runs the G4 points (prefill 2048 + 256 out, decode 512 tokens; 10 reps) for two 4-bit models in the current power mode.
Run once with Low Power Mode off and once on (Control Center > Battery > Low Power Mode). Resumable per mode."""
import sys, os, subprocess, re
sys.path.insert(0, os.path.dirname(__file__))
import block_g as BG
from campaign import status
out = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
m = re.search(r"(?:lowpowermode|powermode)\s+(\d)", out); mode = int(m.group(1)) if m else -1
part = f"G5_lpm{mode}"
if BG.done(part): print("already done", part); sys.exit(0)
with open(BG.OUT, "a") as f:
    BG.g4(f, reps=10, repos=["mlx-community/Qwen2.5-7B-Instruct-4bit", "mlx-community/Llama-3.2-3B-Instruct-4bit"], part=part, extra=dict(lowpowermode=mode))
    BG.mark(part)
status(f"BLOCK_{part}_DONE")
