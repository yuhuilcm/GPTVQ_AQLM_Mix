# Build agent calibration corpus for GPTVQ (3bit job).
# Sources: Team-ACE/ToolACE (agent_cal/data.json)
#   - real multi-step trajectories (>=2 tool calls, real observations)
#   - synthesized multi-step chains from single-step samples sharing tools
#   - single-step trajectories for volume
# Output: agent_cal/cal_segments.pt [n_seg, 2048] token ids + meta.json
import json
import random
import re
import sys

import torch

random.seed(0)

DATA = "agent_cal/data.json"
OUT = "agent_cal/cal_segments.pt"
META = "agent_cal/meta.json"
MODEL = "models/Qwen3.8-27B"
SEQLEN = 2048
N_SEG = 300  # > 256 requested, spare for filtering

CALL_RE = re.compile(r"\[([^\[\]]+?)\((.*?)\)\]", re.S)


def parse_calls(text):
    """Extract (tool_name, args_str) pairs from an assistant message."""
    return [(m.group(1).strip(), m.group(2).strip()) for m in CALL_RE.finditer(text)]


def tool_names(sample):
    names = set()
    for m in sample["conversations"]:
        if m["from"] == "assistant":
            names.update(n for n, _ in parse_calls(m["value"]))
    return names


def split_system_tools(system):
    """ToolACE embeds the tool list as JSON in the system prompt; split it out."""
    i = system.find('[{"name"')
    if i == -1:
        return system, []
    # find matching closing bracket by brace counting
    depth = 0
    j = i
    in_str = False
    esc = False
    while j < len(system):
        ch = system[j]
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth == 0:
                    break
        j += 1
    try:
        tools = json.loads(system[i : j + 1])
    except Exception:
        return system, []
    header = system[:i].rstrip()
    return header, tools


def render(sample, chain=None, max_tools_in_system=4):
    """Render a (possibly chained) sample into plain-text trajectory."""
    system = sample.get("system", "")
    header, tools = split_system_tools(system)
    used = tool_names(sample)
    if chain:
        for s in chain:
            used |= tool_names(s)
    tools = [t for t in tools if t.get("name") in used][:max_tools_in_system]
    parts = [header]
    if tools:
        parts.append("Available tools:\n" + json.dumps(tools, ensure_ascii=False))

    conv = sample["conversations"]
    user_msg = next((m["value"] for m in conv if m["from"] == "user"), "")
    parts.append("User: " + user_msg)

    def add_rounds(s):
        msgs = s["conversations"]
        obs = {id(m): m["value"] for m in msgs if m["from"] == "tool"}
        tool_msgs = [m for m in msgs if m["from"] == "tool"]
        ti = 0
        for m in msgs:
            if m["from"] == "assistant":
                calls = parse_calls(m["value"])
                for name, args in calls:
                    parts.append(f"Thought: I will call {name} with the required parameters.")
                    parts.append(f"Action: {name}({args})")
                    if ti < len(tool_msgs):
                        parts.append("Observation: " + tool_msgs[ti]["value"])
                        ti += 1

    add_rounds(sample)
    if chain:
        for k, s in enumerate(chain, 1):
            q = next((m["value"] for m in s["conversations"] if m["from"] == "user"), "")
            parts.append(f"User: Continue with sub-task {k}: {q}")
            add_rounds(s)
        parts.append(
            "Thought: All sub-tasks are complete. Final answer: completed "
            f"{len(chain) + 1} sub-tasks successfully."
        )
    else:
        parts.append(
            "Thought: I have all the information needed. Final answer: task completed."
        )
    return "\n\n".join(parts)


def main():
    data = json.load(open(DATA))
    multi = [s for s in data if sum(1 for m in s["conversations"] if m["from"] == "assistant") >= 2]
    single = [s for s in data if s not in multi]

    # index singles by tool name for chaining
    by_tool = {}
    for s in single:
        for n in tool_names(s):
            by_tool.setdefault(n, []).append(s)

    texts = []
    stats = {"real_multi": 0, "synth_multi": 0, "single": 0}

    for s in multi:
        texts.append(render(s))
        stats["real_multi"] += 1

    synth = 0
    tries = 0
    while synth < 400 and tries < 6000:
        tries += 1
        base = random.choice(single)
        names = tool_names(base)
        chain = []
        for n in list(names)[: random.randint(1, 3)]:
            pool = [c for c in by_tool.get(n, []) if c is not base and c not in chain]
            if pool:
                chain.append(random.choice(pool))
        if chain:
            texts.append(render(base, chain=chain))
            synth += 1
    stats["synth_multi"] = synth

    for s in random.sample(single, 1200):
        texts.append(render(s))
        stats["single"] += 1

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    random.shuffle(texts)

    full = tok("\n\n".join(texts), return_tensors="pt").input_ids[0]
    print(f"total tokens: {full.numel()}, texts: {len(texts)}, stats: {stats}")

    segs = []
    for _ in range(N_SEG):
        i = random.randint(0, full.numel() - SEQLEN - 1)
        segs.append(full[i : i + SEQLEN])
    cal = torch.stack(segs)
    torch.save(cal, OUT)
    json.dump(
        {"n_segments": N_SEG, "seqlen": SEQLEN, "total_tokens": full.numel(), **stats},
        open(META, "w"),
        indent=2,
    )
    print(f"saved {cal.shape} to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
