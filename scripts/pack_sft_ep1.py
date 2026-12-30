"""Inspect Epoch 1 val_internal failures and pack outputs/sft/final to /content/sft_ep1.tar.gz."""
import json
import pathlib
import tarfile

r = pathlib.Path("/content/jqtrim/outputs/sft")
m = json.loads((r / "sft_ep1_val_metrics.json").read_text())
fails = m.get("sample_failures", [])
print(f"TOTAL_FAILURES={len(fails)}")
for f in fails[:25]:
    print(f"- T{f['tier']} {f['mode']} {f['corpus']} | {f['err']} | pred={f['pred'][:90]} | ref={str(f['ref'])[:90]}")

out = pathlib.Path("/content/sft_ep1.tar.gz")
with tarfile.open(out, "w:gz") as tf:
    tf.add(r / "final", arcname="sft_ep1")
print(f"TAR_OK MB={round(out.stat().st_size / 1048576, 1)}")
