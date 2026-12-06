#!/usr/bin/env python3
"""End-to-end live-server benchmark & task-completion evaluation suite for q4x.

Evaluates any running `q4x serve` endpoint across:
  1. Speed suite (6 workloads: prose, code, JSON, agentic edit, JSON write_file, progression)
  2. Automated task completion (12 pass/fail tasks across coding, math/reasoning,
     native tool calling, strict JSON extraction, and debugging/refactoring)
  3. Optional concurrent throughput sweep (`--concurrency N`) for single-GPU vs multi-replica
  4. Optional runtime control-vector A/B check (`--test-cvec`)

Usage:
  python3 eval/live_task_eval.py --url http://192.168.0.102:8090 --label qwen4-best --out eval/live_best.json
  python3 eval/live_task_eval.py --url http://192.168.0.102:8090 --label optB-2rep --concurrency 8 --out eval/live_optB_2rep.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any


CODE_FILE = '''import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class Vec3:
    x: float
    y: float
    z: float

    def add(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def sub(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def scale(self, s: float) -> "Vec3":
        return Vec3(self.x * s, self.y * s, self.z * s)

    def dot(self, o: "Vec3") -> float:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: "Vec3") -> "Vec3":
        return Vec3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def norm(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> "Vec3":
        n = self.norm()
        return self.scale(1.0 / n) if n > 1e-12 else Vec3(0.0, 0.0, 0.0)


def rotate_xyz(p: Vec3, ax: float, ay: float, az: float) -> Vec3:
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    y1 = p.y * cx - p.z * sx
    z1 = p.y * sx + p.z * cx
    x2 = p.x * cy + z1 * sy
    z2 = -p.x * sy + z1 * cy
    x3 = x2 * cz - y1 * sz
    y3 = x2 * sz + y1 * cz
    return Vec3(x3, y3, z2)


def project_point(p: Vec3, width: int, height: int, fov: float = 2.4, dist: float = 4.0) -> Tuple[float, float, float]:
    z = p.z + dist
    if z < 0.1:
        z = 0.1
    f = fov / z
    sx = (p.x * f + 0.5) * width
    sy = (0.5 - p.y * f) * height
    return sx, sy, z


def build_cube_mesh(half: float = 1.0) -> Tuple[List[Vec3], List[Tuple[int, int, int, int]]]:
    verts = [
        Vec3(-half, -half, -half),
        Vec3( half, -half, -half),
        Vec3( half,  half, -half),
        Vec3(-half,  half, -half),
        Vec3(-half, -half,  half),
        Vec3( half, -half,  half),
        Vec3( half,  half,  half),
        Vec3(-half,  half,  half),
    ]
    faces = [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 3, 7, 4),
        (1, 2, 6, 5),
    ]
    return verts, faces
'''


def chat_request(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    reasoning_effort: str = "off",
    stream: bool = True,
    tools: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "Qwen4-35B-A3B",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "stream": stream,
    }
    if tools is not None:
        payload["tools"] = tools
    if extra:
        payload.update(extra)

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()

    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        t1 = time.perf_counter()
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        usage = obj.get("usage") or {}
        timings = obj.get("timings") or {}
        n_tok = usage.get("completion_tokens") or timings.get("predicted_n") or 0
        pred_tps = timings.get("predicted_per_second") or (
            n_tok / max(t1 - t0, 1e-6) if n_tok else 0.0
        )
        return {
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "tokens": n_tok,
            "prompt_tokens": usage.get("prompt_tokens") or 0,
            "ttft_ms": timings.get("prompt_ms") or 0.0,
            "tps": float(pred_tps),
            "wall_s": t1 - t0,
        }

    first_tok_t = None
    chunks = 0
    timings = None
    usage = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
    t1 = time.perf_counter()
    n_tok = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or chunks
    pred_tps = (timings or {}).get("predicted_per_second")
    if pred_tps is None and first_tok_t is not None and t1 > first_tok_t:
        pred_tps = max(1, n_tok - 1) / (t1 - first_tok_t)
    ttft_ms = ((first_tok_t - t0) * 1e3) if first_tok_t else (t1 - t0) * 1e3
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [],
        "tokens": int(n_tok),
        "prompt_tokens": int((usage or {}).get("prompt_tokens") or 0),
        "ttft_ms": float(ttft_ms),
        "tps": float(pred_tps or 0.0),
        "wall_s": t1 - t0,
    }


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return max(m, key=len).strip()
    return text.strip()


def extract_json_obj(text: str) -> Any:
    s = text.strip()
    m = re.findall(r"```(?:json)?\s*\n(.*?)```", s, flags=re.S)
    if m:
        s = m[0].strip()
    try:
        return json.loads(s)
    except Exception:
        i = s.find("{")
        j = s.rfind("}")
        if i != -1 and j > i:
            return json.loads(s[i : j + 1])
        raise


def run_python_tests(code: str, harness: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
        f.write(code + "\n\n" + harness + "\n")
        f.flush()
        proc = subprocess.run(
            [sys.executable, f.name],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, " | ".join(err[-3:]) if err else f"exit={proc.returncode}"


def check_number_answer(text: str, expected: str) -> tuple[bool, str]:
    # Prefer FINAL_ANSWER: <num> or \boxed{<num>} or last integer in output
    m = re.search(r"FINAL_ANSWER\s*:\s*(-?\d+)", text, flags=re.I)
    if m:
        got = m.group(1)
        return (got == expected), f"got={got} expected={expected}"
    m = re.findall(r"\\boxed\{(-?\d+)\}", text)
    if m:
        got = m[-1]
        return (got == expected), f"boxed={got} expected={expected}"
    nums = re.findall(r"-?\d+", text)
    got = nums[-1] if nums else "<none>"
    return (got == expected), f"last_num={got} expected={expected}"


# ======================== 1. Speed Suite ========================

SPEED_WORKLOADS = [
    (
        "fresh_prose",
        "Write a detailed, clear technical essay explaining how modern out-of-order superscalar CPU pipelines handle branch prediction, speculative execution, reorder buffers, and memory disambiguation. Aim for ~500 words.",
        512,
    ),
    (
        "fresh_code",
        "Write a complete, standalone Python implementation of a lock-free ring buffer and an adaptive token bucket rate limiter with unit tests. Output only the Python code.",
        512,
    ),
    (
        "structured_json",
        "Generate a valid JSON object representing a catalog of 12 fictional planets, each with fields: id, name, system, mass_earth, radius_earth, orbital_period_days, atmosphere (array of gases), habitable (bool), and notes. Output ONLY raw JSON.",
        512,
    ),
    (
        "agentic_code_edit",
        "Below is `geometry.py`. Please output the ENTIRE updated file verbatim with ONLY two small edits: change `fov: float = 2.4` to `fov: float = 2.8` and change `dist: float = 4.0` to `dist: float = 4.5`. Output ONLY the complete updated Python code block.\n\n```python\n"
        + CODE_FILE
        + "```",
        900,
    ),
    (
        "agentic_json_write_file",
        'You are a coding agent. Update `geometry.py` below so that `fov: float = 2.4` becomes `fov: float = 3.0` and keep EVERY OTHER LINE IDENTICAL. Respond ONLY with a single raw JSON object of the form `{"tool": "write_file", "path": "geometry.py", "content": "..."}` where `content` is the complete JSON-escaped updated file.\n\n```python\n'
        + CODE_FILE
        + "```",
        1024,
    ),
    (
        "numeric_progression",
        "Continue this exact CSV table from row 10 up to row 80 with no commentary:\n"
        "id,val_a,val_b\n"
        "1,10,100\n2,20,105\n3,30,110\n4,40,115\n5,50,120\n6,60,125\n7,70,130\n8,80,135\n9,90,140\n",
        512,
    ),
]


def verify_speed_output(name: str, text: str) -> tuple[bool, str]:
    if name == "agentic_code_edit":
        expected = CODE_FILE.replace("fov: float = 2.4, dist: float = 4.0", "fov: float = 2.8, dist: float = 4.5").strip()
        got = extract_python_code(text).strip()
        return (got == expected), ("exact_match" if got == expected else f"len {len(got)} vs {len(expected)}")
    if name == "agentic_json_write_file":
        try:
            obj = extract_json_obj(text)
            expected = CODE_FILE.replace("fov: float = 2.4", "fov: float = 3.0").strip()
            got = str(obj.get("content", "")).strip()
            ok = obj.get("tool") == "write_file" and obj.get("path") == "geometry.py" and got == expected
            return ok, ("exact_json_match" if ok else "content_mismatch")
        except Exception as e:
            return False, f"json_err:{e}"
    if name == "numeric_progression":
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip() and not ln.strip().startswith("id,")]
        good = 0
        for idx, ln in enumerate(lines[:-1] if len(lines) > 10 else lines):
            parts = ln.split(",")
            row_id = 10 + idx
            if len(parts) == 3 and parts == [str(row_id), str(row_id * 10), str(95 + row_id * 5)]:
                good += 1
        total = max(1, len(lines) - (1 if len(lines) > 10 else 0))
        return (good == total and total >= 35), f"{good}/{total} rows exact"
    return True, "n/a"


def run_speed_suite(base_url: str) -> list[dict[str, Any]]:
    # Warmup
    chat_request(base_url, [{"role": "user", "content": "Say hello in 5 words."}], max_tokens=24)
    print("\n=== Speed Suite (greedy, reasoning_effort=off) ===")
    out = []
    for name, prompt, max_tok in SPEED_WORKLOADS:
        res = chat_request(base_url, [{"role": "user", "content": prompt}], max_tokens=max_tok)
        ok, note = verify_speed_output(name, res["content"])
        print(
            f"  {name:24s} | toks={res['tokens']:4d} | ttft={res['ttft_ms']:6.1f}ms | "
            f"tps={res['tps']:7.1f} tok/s | check={('PASS' if ok else 'FAIL')} ({note})"
        )
        out.append({
            "name": name,
            "tokens": res["tokens"],
            "ttft_ms": round(res["ttft_ms"], 2),
            "tps": round(res["tps"], 2),
            "check_pass": ok,
            "check_note": note,
        })
    return out


# ======================== 2. Task-Completion Suite (12 tasks) ========================

CODE_TASKS = [
    (
        "code_lru_cache",
        "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) time. Output ONLY Python code.",
        """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(1, 100)
c.put(4, 40)
assert c.get(3) == -1
assert c.get(1) == 100
assert c.get(4) == 40
c0 = LRUCache(1)
c0.put(5, 5); c0.put(6, 6)
assert c0.get(5) == -1 and c0.get(6) == 6
""",
    ),
    (
        "code_interval_merge",
        "Write a Python function `insert_and_cover(intervals: list[tuple[int, int]], new_iv: tuple[int, int]) -> tuple[list[tuple[int, int]], int]` that merges overlapping or touching closed-open intervals `[start, end)` after inserting `new_iv`, returning `(merged_sorted_intervals, total_covered_length)`. Output ONLY Python code.",
        """
assert insert_and_cover([], (1, 5)) == ([(1, 5)], 4)
assert insert_and_cover([(1, 3), (6, 9)], (2, 5)) == ([(1, 5), (6, 9)], 7)
assert insert_and_cover([(1, 2), (3, 5), (6, 7), (8, 10), (12, 16)], (4, 8)) == ([(1, 2), (3, 10), (12, 16)], 12)
assert insert_and_cover([(-10, -5), (0, 2)], (-5, 0)) == ([(-10, 2)], 12)
assert insert_and_cover([(1, 10)], (2, 3)) == ([(1, 10)], 9)
""",
    ),
    (
        "code_expr_eval",
        "Write a Python function `eval_expr(s: str) -> float` that parses and evaluates arithmetic expressions with `+`, `-`, `*`, `/`, parentheses `()`, whitespace, and unary minus/plus WITHOUT using `eval`, `exec`, `ast`, or `compile`. Output ONLY Python code.",
        """
import inspect, math
src = inspect.getsource(eval_expr)
for bad in ("eval(", "exec(", "ast.", "compile("):
    assert bad not in src, f"forbidden {bad}"
assert math.isclose(eval_expr("2 + 3 * 4"), 14.0)
assert math.isclose(eval_expr("(2 + 3) * 4"), 20.0)
assert math.isclose(eval_expr("-3 + 5 * (2 - 8) / 3"), -13.0)
assert math.isclose(eval_expr("10 - 2 - 3"), 5.0)
assert math.isclose(eval_expr("24 / 6 / 2"), 2.0)
assert math.isclose(eval_expr("-(1 + -(2 + 3))"), 4.0)
assert math.isclose(eval_expr("  3.5 * 2 + 1.25 "), 8.25)
""",
    ),
    (
        "code_toposort",
        "Write a Python function `lex_toposort(n: int, edges: list[tuple[int, int]]) -> list[int]` for nodes `0..n-1` where `(u, v)` means `u` must come before `v`. Return the lexicographically smallest topological ordering, or raise `ValueError` if a cycle exists. Output ONLY Python code.",
        """
assert lex_toposort(4, [(0, 2), (1, 2), (2, 3)]) == [0, 1, 2, 3]
assert lex_toposort(4, [(3, 1), (2, 0), (1, 0)]) == [2, 3, 1, 0]
assert lex_toposort(3, []) == [0, 1, 2]
assert lex_toposort(5, [(4, 2), (2, 0), (3, 1)]) == [3, 1, 4, 2, 0]
try:
    lex_toposort(3, [(0, 1), (1, 2), (2, 0)])
    assert False, "expected ValueError on cycle"
except ValueError:
    pass
""",
    ),
    (
        "debug_binary_search",
        """Fix all bugs in this Python function `lower_bound(arr: list[int], target: int) -> int` which must return the smallest index `i` in `0..len(arr)` such that `arr[i] >= target` (or `len(arr)` if all elements are `< target`). Output ONLY the fixed Python code.

```python
def lower_bound(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if arr[mid] <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo
```""",
        """
assert lower_bound([], 5) == 0
assert lower_bound([1, 3, 5, 7], 0) == 0
assert lower_bound([1, 3, 5, 7], 1) == 0
assert lower_bound([1, 3, 5, 7], 4) == 2
assert lower_bound([1, 3, 5, 7], 7) == 3
assert lower_bound([1, 3, 5, 7], 8) == 4
assert lower_bound([2, 2, 2, 2], 2) == 0
assert lower_bound([1, 2, 2, 2, 5], 2) == 1
assert lower_bound([1, 2, 2, 2, 5], 3) == 4
""",
    ),
    (
        "edit_refactor_csv",
        """Refactor `summarize_sales` below with THREE exact changes:
1. Ignore rows where `amount` is negative or cannot be parsed as float.
2. Normalize `region` by stripping whitespace and converting to uppercase.
3. Return a dict sorted by region name mapping `region -> round(total_amount, 2)`.
Output ONLY the updated Python code.

```python
def summarize_sales(rows: list[dict]) -> dict[str, float]:
    totals = {}
    for row in rows:
        r = row["region"]
        amt = float(row["amount"])
        totals[r] = totals.get(r, 0.0) + amt
    return totals
```""",
        """
res = summarize_sales([
    {"region": " west ", "amount": "10.125"},
    {"region": "East", "amount": "5.5"},
    {"region": "WEST", "amount": "2.001"},
    {"region": "east", "amount": "-100"},
    {"region": "north", "amount": "bad"},
    {"region": "East ", "amount": 4.5},
])
assert list(res.keys()) == ["EAST", "WEST"], res
assert res["EAST"] == 10.0 and res["WEST"] == 12.13, res
""",
    ),
]

MATH_TASKS = [
    (
        "math_combinatorics",
        "How many 5-digit positive integers have their digits in strictly increasing order from left to right (e.g., 13579)? End your response with `FINAL_ANSWER: <integer>`.",
        "126",
    ),
    (
        "math_number_theory",
        "What is the remainder when 7^2025 is divided by 100? End your response with `FINAL_ANSWER: <integer>`.",
        "7",
    ),
    (
        "math_probability",
        "You repeatedly roll a fair 6-sided die until you roll two consecutive 6s (6 followed immediately by 6). What is the expected total number of rolls? End your response with `FINAL_ANSWER: <integer>`.",
        "42",
    ),
    (
        "math_work_rate",
        "Pipe A can fill a tank in 12 hours, Pipe B can fill it in 15 hours, and Drain C can empty a full tank in 20 hours. Starting from an empty tank, all three are opened together for 4 hours, after which Drain C is closed while A and B continue until full. How many total hours from start to finish does it take to fill the tank? Give the exact integer number of hours (or if fractional, round to nearest? Wait: check if exact integer — compute exact total minutes instead!). What is the exact total number of MINUTES from start to finish? End your response with `FINAL_ANSWER: <integer>`.",
        "480",  # Wait: let's verify! Rate A+B-C = 1/12 + 1/15 - 1/20 = (5+4-3)/60 = 6/60 = 1/10 per hr. In 4h -> 4/10 = 0.4 full. Remaining = 0.6. Rate A+B = 1/12 + 1/15 = 9/60 = 3/20 = 0.15/hr. Time = 0.6 / 0.15 = 4 hours. Total = 8 hours = 480 minutes! Exact integer!
    ),
]


def run_task_suite(base_url: str) -> dict[str, Any]:
    print("\n=== Automated Task-Completion Suite (12 tasks) ===")
    results = []

    # 1. Code + Debug + Refactor (6 tasks, reasoning_effort=off for speed)
    for name, prompt, harness in CODE_TASKS:
        res = chat_request(
            base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=768,
            temperature=0.0,
            reasoning_effort="off",
            stream=False,
        )
        code = extract_python_code(res["content"])
        ok, note = run_python_tests(code, harness)
        print(f"  {name:24s} | {'PASS' if ok else 'FAIL':4s} | toks={res['tokens']:4d} | tps={res['tps']:6.1f} | {note}")
        results.append({
            "name": name,
            "category": "coding",
            "passed": ok,
            "note": note,
            "tokens": res["tokens"],
            "tps": round(res["tps"], 2),
        })

    # 2. Math & Reasoning (4 tasks, reasoning_effort=low)
    for name, prompt, expected in MATH_TASKS:
        res = chat_request(
            base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=1536,
            temperature=0.0,
            reasoning_effort="low",
            stream=False,
        )
        ok, note = check_number_answer(res["content"], expected)
        print(f"  {name:24s} | {'PASS' if ok else 'FAIL':4s} | toks={res['tokens']:4d} | tps={res['tps']:6.1f} | {note}")
        results.append({
            "name": name,
            "category": "math",
            "passed": ok,
            "note": note,
            "tokens": res["tokens"],
            "tps": round(res["tps"], 2),
        })

    # 3. Native Tool Calling (1 multi-tool task)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount from one currency to another",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
    ]
    res = chat_request(
        base_url,
        [{"role": "user", "content": "Check the weather in Tokyo and convert 150 USD to EUR."}],
        max_tokens=512,
        temperature=0.0,
        reasoning_effort="off",
        stream=False,
        tools=tools,
    )
    tcs = res["tool_calls"]
    seen: dict[str, dict[str, Any]] = {}
    for tc in tcs:
        fn = tc.get("function") or {}
        fname = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        seen[fname] = args
    w_ok = "get_weather" in seen and "tokyo" in str(seen["get_weather"].get("city", "")).lower()
    c_ok = (
        "convert_currency" in seen
        and float(seen["convert_currency"].get("amount", 0)) == 150.0
        and str(seen["convert_currency"].get("from_currency", "")).upper() == "USD"
        and str(seen["convert_currency"].get("to_currency", "")).upper() == "EUR"
    )
    ok = w_ok and c_ok
    note = f"calls={list(seen.keys())}"
    print(f"  {'tool_multi_call':24s} | {'PASS' if ok else 'FAIL':4s} | toks={res['tokens']:4d} | tps={res['tps']:6.1f} | {note}")
    results.append({
        "name": "tool_multi_call",
        "category": "tool_json",
        "passed": ok,
        "note": note,
        "tokens": res["tokens"],
        "tps": round(res["tps"], 2),
    })

    # 4. Strict JSON Extraction & Arithmetic
    invoice_prompt = (
        "Extract this invoice into a single raw JSON object with EXACT keys "
        "`invoice_id` (string), `items` (list of `{name, qty, unit_price}`), "
        "`subtotal` (number), `tax` (number, 10% of subtotal), and `total` (number, subtotal + tax). "
        "Output ONLY valid JSON, no markdown.\n\n"
        "Email: Hi, here is Invoice #INV-4092: 3x Mechanical Keyboard at $80 each, "
        "and 2x USB-C Cable at $15 each. Please apply 10% tax."
    )
    res = chat_request(
        base_url,
        [{"role": "user", "content": invoice_prompt}],
        max_tokens=512,
        temperature=0.0,
        reasoning_effort="off",
        stream=False,
    )
    try:
        obj = extract_json_obj(res["content"])
        ok = (
            obj.get("invoice_id") in ("INV-4092", "#INV-4092")
            and len(obj.get("items") or []) == 2
            and math.isclose(float(obj.get("subtotal", -1)), 270.0)
            and math.isclose(float(obj.get("tax", -1)), 27.0)
            and math.isclose(float(obj.get("total", -1)), 297.0)
        )
        note = f"total={obj.get('total')}"
    except Exception as e:
        ok = False
        note = f"json_err:{e}"
    print(f"  {'json_strict_schema':24s} | {'PASS' if ok else 'FAIL':4s} | toks={res['tokens']:4d} | tps={res['tps']:6.1f} | {note}")
    results.append({
        "name": "json_strict_schema",
        "category": "tool_json",
        "passed": ok,
        "note": note,
        "tokens": res["tokens"],
        "tps": round(res["tps"], 2),
    })

    passed = sum(1 for r in results if r["passed"])
    print(f"  >>> Task Score: {passed}/{len(results)} ({100.0 * passed / len(results):.1f}%)")
    return {"passed": passed, "total": len(results), "tasks": results}


# ======================== 3. Concurrent Multi-Replica Throughput ========================

def run_concurrency_bench(base_url: str, concurrency: int) -> dict[str, Any]:
    prompts = [
        "Explain how a B+ tree works in relational databases, including node splits and range scans.",
        "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq.",
        "Compare TCP Reno, CUBIC, and BBR congestion control algorithms in detail.",
        "Implement a thread-safe bounded blocking queue in Rust using Mutex and Condvar.",
        "Explain how KV cache quantization (INT8 vs NVFP4) impacts transformer memory bandwidth.",
        "Write a Python implementation of an immutable persistent linked list with reverse and map.",
        "Describe how NVMe queues, MSI-X interrupts, and io_uring reduce storage I/O latency.",
        "Write a clean C++17 ring buffer template with push, pop, size, and capacity methods.",
    ]
    print(f"\n=== Concurrent Throughput Bench (N={concurrency} simultaneous requests) ===")

    def _one(idx: int) -> dict[str, Any]:
        p = prompts[idx % len(prompts)]
        return chat_request(
            base_url,
            [{"role": "user", "content": p}],
            max_tokens=256,
            temperature=0.0,
            reasoning_effort="off",
            stream=True,
        )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_one, i) for i in range(concurrency)]
        res_list = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_tok = sum(r["tokens"] for r in res_list)
    agg_tps = tot_tok / max(wall, 1e-6)
    avg_single_tps = sum(r["tps"] for r in res_list) / len(res_list)
    print(
        f"  N={concurrency:2d} | total_toks={tot_tok:4d} | wall={wall:5.2f}s | "
        f"aggregate={agg_tps:7.1f} tok/s | mean_req={avg_single_tps:6.1f} tok/s"
    )
    return {
        "concurrency": concurrency,
        "total_tokens": tot_tok,
        "wall_s": round(wall, 3),
        "aggregate_tps": round(agg_tps, 2),
        "mean_request_tps": round(avg_single_tps, 2),
    }


# ======================== 4. Control Vector A/B Verification ========================

def run_cvec_check(base_url: str) -> dict[str, Any]:
    print("\n=== Runtime Control Vector A/B Check ===")
    prompt = "Write a short paragraph in a bold, direct tone explaining why open-source local AI hardware matters."
    r_on = chat_request(
        base_url,
        [{"role": "user", "content": prompt}],
        max_tokens=160,
        temperature=0.0,
        reasoning_effort="off",
        stream=True,
        extra={"control_vector": True},
    )
    r_off = chat_request(
        base_url,
        [{"role": "user", "content": prompt}],
        max_tokens=160,
        temperature=0.0,
        reasoning_effort="off",
        stream=True,
        extra={"control_vector": False},
    )
    diverged = r_on["content"].strip() != r_off["content"].strip()
    print(f"  cvec=ON  | toks={r_on['tokens']:3d} | tps={r_on['tps']:6.1f} tok/s | preview={r_on['content'][:70]!r}")
    print(f"  cvec=OFF | toks={r_off['tokens']:3d} | tps={r_off['tps']:6.1f} tok/s | preview={r_off['content'][:70]!r}")
    print(f"  diverged={diverged}")
    return {
        "on_tps": round(r_on["tps"], 2),
        "off_tps": round(r_off["tps"], 2),
        "diverged": diverged,
        "on_preview": r_on["content"][:160],
        "off_preview": r_off["content"][:160],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.0.102:8090")
    ap.add_argument("--label", default="default")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--skip-tasks", action="store_true")
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--test-cvec", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Fetch /health for metadata
    with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=10) as resp:
        health = json.loads(resp.read().decode("utf-8"))
    print(f"Connected to {args.url} [{args.label}] | health={health}")

    report: dict[str, Any] = {"label": args.label, "url": args.url, "health": health}
    if not args.skip_speed:
        report["speed"] = run_speed_suite(args.url)
    if not args.skip_tasks:
        report["tasks"] = run_task_suite(args.url)
    if args.concurrency > 0:
        report["concurrency"] = run_concurrency_bench(args.url, args.concurrency)
    if args.test_cvec:
        report["cvec"] = run_cvec_check(args.url)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
