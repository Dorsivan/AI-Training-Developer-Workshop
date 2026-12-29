"""One torchrun worker per GPU. Compare equal global batches across world sizes."""
import os
import time
from contextlib import nullcontext
from pathlib import Path
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from examples import SYSTEM, dataset, shard

BATCH, MICRO, STEPS, WARMUP = 32, 8, 80, 10
MODEL = "/shared/qwen"


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    node = os.environ["WORKER_HOST"]
    gpu = torch.cuda.get_device_name(local)
    print(f"rank={rank} world={world} host={node} local_rank={local} gpu={gpu}", flush=True)
    check = torch.tensor([rank + 1], device=device)
    dist.all_reduce(check)
    hosts = [None] * world
    dist.all_gather_object(hosts, node)
    if world != int(os.environ["EXPECTED_WORKERS"]) or len(set(hosts)) != world:
        raise RuntimeError(f"Expected one process per separate OpenShift node, got {hosts}")
    if check.item() != world * (world + 1) // 2:
        raise RuntimeError("Unexpected all-reduce result")
    print(f"NCCL OK sum={check.item()} hosts={hosts}", flush=True)
    if os.environ["RUN_MODE"] == "probe":
        dist.destroy_process_group()
        return

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    assert BATCH % (MICRO * world) == 0
    accum = BATCH // (MICRO * world)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"]
    ))
    ddp = DDP(model, device_ids=[local], broadcast_buffers=False)
    params = [p for p in ddp.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    train, test = dataset(STEPS, BATCH)

    def prompt(text):
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True, return_dict=False
        )

    @torch.inference_mode()
    def evaluate(stage):
        model.eval()
        hits = 0
        for text, code in test:
            ids = torch.tensor([prompt(text)], device=device)
            answer = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    do_sample=False, max_new_tokens=8,
                                    pad_token_id=tokenizer.pad_token_id)
            guess = tokenizer.decode(answer[0, ids.size(1):], skip_special_tokens=True).strip()
            hits += int(guess == code)
            print(f"{stage} {text} expected={code} generated={guess!r}", flush=True)
        print(f"{stage} exact_match={hits}/{len(test)}", flush=True)

    if rank == 0:
        model.print_trainable_parameters()
        with model.disable_adapter():
            evaluate("BASE")
    dist.barrier()
    ddp.train()

    # Mask all prompt and padding positions. Each example gets equal loss weight.
    rows = []
    for text, code in train:
        prefix = prompt(text)
        target = tokenizer.encode(code, add_special_tokens=False) + [tokenizer.eos_token_id]
        rows.append((prefix + target, [-100] * len(prefix) + target))
    width = max(len(x) for x, _ in rows)
    ids = torch.tensor([x + [tokenizer.pad_token_id]*(width-len(x)) for x, _ in rows], device=device)
    labels = torch.tensor([y + [-100]*(width-len(y)) for _, y in rows], device=device)
    mask = torch.tensor([[1]*len(x) + [0]*(width-len(x)) for x, _ in rows], device=device)
    print(f"rank={rank} first_example={train[rank*MICRO][0]} accumulation={accum}", flush=True)
    elapsed = 0.0
    for step in range(STEPS):
        if step % 10 == 0:
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            losses = torch.zeros((), device=device)
        opt.zero_grad(set_to_none=True)
        for m in range(accum):
            idx = shard(step, m, rank, world, MICRO, BATCH)
            with ddp.no_sync() if m < accum-1 else nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(input_ids=ids[idx], attention_mask=mask[idx], use_cache=False).logits
                    # Only project the supervised positions into the FP32 loss calculation.
                    target = labels[idx, 1:]
                    valid = target != -100
                    ce = torch.nn.functional.cross_entropy(
                        logits[:, :-1][valid].float(), target[valid], reduction="none"
                    )
                    weights = valid.sum(1, keepdim=True).expand_as(target)[valid]
                    loss = (ce / weights).sum() / (MICRO * accum)
                loss.backward()
                losses += loss.detach()
                del logits, ce, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step+1) % 10 == 0:
            torch.cuda.synchronize()
            seconds = torch.tensor(time.perf_counter()-start, device=device)
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            dist.all_reduce(losses)
            if step+1 > WARMUP:
                elapsed += seconds.item()
            if rank == 0:
                print(f"step={step+1} loss={losses.item()/(10*world):.4f} "
                      f"global_examples_per_sec={10*BATCH/seconds.item():.1f}", flush=True)

    if rank == 0:
        print(f"RESULT world={world} measured_examples={(STEPS-WARMUP)*BATCH} "
              f"train_seconds={elapsed:.3f} examples_per_sec={(STEPS-WARMUP)*BATCH/elapsed:.2f}", flush=True)
        out = Path("/shared") / f"adapter-{world}gpu-{time.time_ns()}"
        model.save_pretrained(out)
        print(f"Adapter saved at {out}", flush=True)
        evaluate("LORA")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
