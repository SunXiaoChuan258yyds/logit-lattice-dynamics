"""Trace one actual registered BF16 head multiplication per checkpoint on CUDA."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gemm_measure import POSITIONS, ROOT, tokens_for_panel


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    dirs = {"14m": args.small, "70m": args.large}
    toks = {k: AutoTokenizer.from_pretrained(p, local_files_only=True) for k, p in dirs.items()}
    key, ids = tokens_for_panel(toks, args.cache)[0]
    summary = dict(device=torch.cuda.get_device_name(), doc=key, models={})
    for k, p in dirs.items():
        net = AutoModelForCausalLM.from_pretrained(p, local_files_only=True, torch_dtype=torch.float32,
                                                  attn_implementation="eager").cuda().eval()
        with torch.inference_mode():
            x = torch.tensor(ids[k][:-1], device="cuda").unsqueeze(0)
            h = net.gpt_neox(x, use_cache=False).last_hidden_state[0, [i-1 for i in POSITIONS]].contiguous()
            hb, wb = h.bfloat16(), net.get_output_embeddings().weight.bfloat16()
            torch.mm(hb, wb.T)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as trace:
                y = torch.mm(hb, wb.T)
                torch.cuda.synchronize()
        events = trace.events()
        ops = {e.name for e in events if e.name.startswith("aten::")}
        kernels = {e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA}
        kernels.update(ker.name for e in events for ker in getattr(e, "kernels", ()))
        config = json.loads((p/"config.json").read_text(encoding="utf8"))
        summary["models"][k] = dict(torch_ops=sorted(ops), cuda_kernels=sorted(kernels),
                operand_shapes=[list(hb.shape),list(wb.T.shape)], operands=[str(hb.dtype),str(wb.dtype)],
                output=str(y.dtype), recorded_original_config_dtype=config.get("torch_dtype"),
                recorded_original_config_precision=config.get("precision"))
        del net
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", required=True, type=Path)
    ap.add_argument("--large", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results/gemm/kernel_trace.json")
    main(ap.parse_args())
