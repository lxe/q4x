#!/usr/bin/env python3
import functools, heapq, json, random, re, sys, time, urllib.request

# ============================================================
# Self-verified ground truth & brute-force reference checkers
# ============================================================

def ref_p1_digit_dp(L: int, R: int) -> int:
    MOD = 1_000_000_007
    def solve(n: int) -> int:
        if n <= 0:
            return 0
        s = list(map(int, str(n)))
        m = len(s)
        # state: (pos, tight, started, parity_next, diff_even_minus_odd, prev_d, prev_up, has_peak)
        # prev_up: 0=none/down, 1=prev_d > prev2_d (so choosing d < prev_d creates a peak!)
        @functools.lru_cache(maxsize=None)
        def dp(pos, tight, started, parity, diff, prev_d, prev_up, has_peak):
            if pos == m:
                return 1 if (started and diff == 0 and has_peak) else 0
            lim = s[pos] if tight else 9
            ans = 0
            for d in range(0, lim + 1):
                nt = tight and (d == lim)
                if not started:
                    if d == 0:
                        ans += dp(pos + 1, nt, 0, 0, 0, 10, 0, 0)
                    else:
                        # first digit is at 0-based even pos 0 -> adds +d to diff, next parity is 1
                        ans += dp(pos + 1, nt, 1, 1, d, d, 0, 0)
                else:
                    if d == prev_d:
                        continue
                    ndiff = diff + d if parity == 0 else diff - d
                    npeak = has_peak or (1 if (prev_up == 1 and d < prev_d) else 0)
                    nup = 1 if d > prev_d else 0
                    ans += dp(pos + 1, nt, 1, parity ^ 1, ndiff, d, nup, npeak)
            return ans % MOD
        return dp(0, True, 0, 0, 0, 10, 0, 0)
    return (solve(R) - solve(L - 1)) % MOD

def brute_p1(L: int, R: int) -> int:
    cnt = 0
    for x in range(L, R + 1):
        ds = [int(c) for c in str(x)]
        if any(ds[i] == ds[i+1] for i in range(len(ds)-1)):
            continue
        if sum(ds[0::2]) != sum(ds[1::2]):
            continue
        if any(ds[i] > ds[i-1] and ds[i] > ds[i+1] for i in range(1, len(ds)-1)):
            cnt += 1
    return cnt

def ref_p2_dijkstra(n: int, edges, k: int) -> int:
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**18
    # dist[u][used_k][prev_used][parity]
    dist = {}
    st0 = (0, 0, 0, 0)
    dist[st0] = 0
    pq = [(0, 0, 0, 0, 0)]
    best = INF
    while pq:
        d, u, uk, pu, par = heapq.heappop(pq)
        if d > dist.get((u, uk, pu, par), INF):
            continue
        if u == n - 1 and par == 0:
            if d < best:
                best = d
        for v, w in adj[u]:
            npar = par ^ 1
            # Option 1: no coupon
            st1 = (v, uk, 0, npar)
            nd1 = d + w
            if nd1 < dist.get(st1, INF):
                dist[st1] = nd1
                heapq.heappush(pq, (nd1, v, uk, 0, npar))
            # Option 2: use coupon if pu == 0 and uk < k
            if pu == 0 and uk < k:
                st2 = (v, uk + 1, 1, npar)
                nd2 = d + (w // 2)
                if nd2 < dist.get(st2, INF):
                    dist[st2] = nd2
                    heapq.heappush(pq, (nd2, v, uk + 1, 1, npar))
    return -1 if best == INF else best

def ref_p3_perm_count(n: int = 10) -> int:
    # Bitmask DP: dp[mask][last_val] where pos = popcount(mask) (1-indexed next pos = pos + 1)
    # 0-indexed values 0..n-1, last_val = n means empty
    dp = { (0, n): 1 }
    for step in range(n):
        ndp = {}
        for (mask, last), cnt in dp.items():
            for v in range(n):
                if (mask >> v) & 1:
                    continue
                if v == step:  # derangement: p[step] != step
                    continue
                if last != n and v == last + 1:  # no rising adjacent consecutive pair
                    continue
                key = (mask | (1 << v), v)
                ndp[key] = ndp.get(key, 0) + cnt
        dp = ndp
    return sum(dp.values())

def ref_p4_recurrence_mod() -> int:
    MOD = 10007
    a0, a1 = 2 % MOD, 3 % MOD
    tot = (a0 * a0 + a1 * a1) % MOD
    for n in range(2, 2027):
        a2 = (5 * a1 - 6 * a0 + 4 * n + 1) % MOD
        tot = (tot + a2 * a2) % MOD
        a0, a1 = a1, a2
    return tot

def ref_p5_intervals(jobs, budget: int, cooldown: int) -> int:
    if not jobs:
        return 0
    jobs_s = sorted(jobs, key=lambda x: (x[1], x[0]))
    ends = [j[1] for j in jobs_s]
    import bisect
    n = len(jobs_s)
    # prev[i] = count of jobs with end <= start_i - cooldown
    prev = [bisect.bisect_right(ends, jobs_s[i][0] - cooldown) for i in range(n)]
    dp = [[0] * (budget + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        s, e, c, v = jobs_s[i - 1]
        p = prev[i - 1]
        dp_prev = dp[i - 1]
        dp_jump = dp[p]
        cur = dp[i]
        for b in range(budget + 1):
            best = dp_prev[b]
            if c <= b:
                cand = dp_jump[b - c] + v
                if cand > best:
                    best = cand
            cur[b] = best
    return dp[n][budget]

def brute_p5(jobs, budget: int, cooldown: int) -> int:
    jobs_s = sorted(jobs, key=lambda x: (x[0], x[1]))
    best = 0
    n = len(jobs_s)
    def dfs(i, last_end, cost, val):
        nonlocal best
        if val > best:
            best = val
        for j in range(i, n):
            s, e, c, v = jobs_s[j]
            if cost + c <= budget and (last_end is None or s >= last_end + cooldown):
                dfs(j + 1, e, cost + c, val + v)
    dfs(0, None, 0, 0)
    return best

def self_test():
    assert ref_p1_digit_dp(1, 50000) == brute_p1(1, 50000)
    assert ref_p1_digit_dp(123, 98765) == brute_p1(123, 98765)
    p3 = ref_p3_perm_count(10)
    p4 = ref_p4_recurrence_mod()
    rng = random.Random(7)
    for _ in range(20):
        jobs = [(s := rng.randint(0, 15), s + rng.randint(1, 6), rng.randint(0, 8), rng.randint(1, 20)) for _ in range(12)]
        b = rng.randint(0, 20)
        cd = rng.randint(0, 4)
        assert ref_p5_intervals(jobs, b, cd) == brute_p5(jobs, b, cd)
    print(f"SELF-TEST OK! P1(1..1e15)={ref_p1_digit_dp(1, 10**15)} | P3(10)={p3} | P4={p4}")

# ============================================================
# Build deterministic test suites & prompts
# ============================================================

def build_p1_cases():
    return [
        (1, 1000), (1, 50000), (123, 98765), (1000, 9999),
        (1, 10**6), (54321, 987654321), (1, 10**12), (10**14, 10**15),
        (101, 101), (121, 121), (1221, 1221), (132, 132),
    ]

def build_p2_cases():
    rng = random.Random(123)
    cases = [
        (2, [(0, 1, 10)], 1),  # odd length only -> -1
        (3, [(0, 1, 10), (1, 2, 10)], 2),  # cannot use coupon on both consecutive edges! -> 15
        (3, [(0, 1, 10), (1, 2, 10)], 0),  # k=0 -> 20
        (4, [(0, 1, 100), (1, 2, 100), (2, 3, 100), (0, 2, 150), (2, 1, 1), (1, 3, 150)], 2),
        (2, [(0, 1, 5), (1, 0, 5)], 1),  # odd-only -> -1
        (2, [(0, 0, 3), (0, 1, 10)], 1),  # self-loop makes even length 2! -> 3 + 5 = 8
        (4, [(0, 1, 9), (1, 2, 9), (2, 3, 9), (0, 3, 50), (3, 3, 1)], 2),  # revisit self-loop at n-1
    ]
    for sz in [10, 25, 80, 200]:
        edges = []
        for _ in range(sz * 4):
            u = rng.randrange(sz)
            v = rng.randrange(sz)
            w = rng.randint(1, 1000)
            edges.append((u, v, w))
        cases.append((sz, edges, rng.randint(0, 5)))
    return cases

def build_p5_cases():
    rng = random.Random(999)
    cases = [
        ([], 10, 1),
        ([(0, 5, 0, 10), (5, 10, 0, 20)], 0, 0),  # zero cost, zero cooldown
        ([(0, 5, 0, 10), (5, 10, 0, 20)], 0, 1),  # cooldown=1 blocks second!
        ([(0, 5, 3, 10), (6, 10, 3, 20), (0, 10, 5, 25)], 6, 1),  # exact start == end + cooldown
    ]
    for n_jobs in [15, 40, 120, 400]:
        jobs = []
        for _ in range(n_jobs):
            s = rng.randint(0, 300)
            e = s + rng.randint(1, 40)
            c = rng.randint(0, 35)
            v = rng.randint(1, 1000)
            jobs.append((s, e, c, v))
        cases.append((jobs, rng.randint(20, 180), rng.randint(0, 10)))
    return cases

P3_ANS = ref_p3_perm_count(10)
P4_ANS = ref_p4_recurrence_mod()

PROBLEMS = [
    {
        "id": "P1_digit_dp",
        "kind": "code",
        "fn": "count_balanced_peaks",
        "prompt": (
            "Write a Python function `count_balanced_peaks(L: int, R: int) -> int` that returns the number "
            "of integers `x` with `L <= x <= R` (`1 <= L <= R <= 10**15`) whose base-10 representation "
            "(no leading zeros, digits `d[0], d[1], ..., d[m-1]` from most-significant to least-significant) "
            "satisfies ALL THREE conditions:\n"
            "1. The sum of digits at even 0-based indices (`d[0] + d[2] + ...`) equals the sum of digits at odd 0-based indices (`d[1] + d[3] + ...`).\n"
            "2. There is at least one peak index `i` (`0 < i < m - 1`) such that `d[i] > d[i-1]` AND `d[i] > d[i+1]`.\n"
            "3. No two adjacent digits are equal (`d[i] != d[i+1]` for all `0 <= i < m - 1`).\n"
            "Return the count modulo `1_000_000_007`.\n"
            "Provide only clean, self-contained Python code inside a single ```python code block."
        ),
    },
    {
        "id": "P2_coupon_dijkstra",
        "kind": "code",
        "fn": "min_time",
        "prompt": (
            "Write a Python function `min_time(n: int, edges: list[tuple[int, int, int]], k: int) -> int` "
            "for a directed weighted graph with vertices `0..n-1` (`2 <= n <= 500`) and directed edges `(u, v, w)` "
            "with `w >= 1` (self-loops and parallel edges may exist). You start at vertex `0` and want to reach `n - 1`:\n"
            "1. You have at most `k` (`0 <= k <= 5`) coupons. On any traversed edge, you may spend 1 coupon to pay `w // 2` "
            "(integer floor division) instead of `w`, EXCEPT you may NOT spend coupons on two consecutive edges.\n"
            "2. The total number of traversed edges in your walk must be EVEN (`0, 2, 4, ...`). Vertices and edges may be revisited.\n"
            "Return the minimum possible total cost, or `-1` if no valid walk exists.\n"
            "Provide only clean, self-contained Python code inside a single ```python code block."
        ),
    },
    {
        "id": "P3_comb_derangement",
        "kind": "int",
        "answer": P3_ANS,
        "prompt": (
            "How many permutations `p = (p_1, p_2, ..., p_{10})` of `{1, 2, ..., 10}` satisfy BOTH:\n"
            "1. `p_i != i` for every `i in {1, ..., 10}` (a derangement), AND\n"
            "2. There is NO index `i in {1, ..., 9}` such that `p_{i+1} = p_i + 1` (no rising adjacent consecutive pair)?\n"
            "Put ONLY the final exact integer answer inside \\boxed{...}."
        ),
    },
    {
        "id": "P4_nt_recurrence",
        "kind": "int",
        "answer": P4_ANS,
        "prompt": (
            "Let `a_0 = 2`, `a_1 = 3`, and for all `n >= 2`, `a_n = 5 * a_{n-1} - 6 * a_{n-2} + 4 * n + 1`.\n"
            "Find the remainder when `sum_{k=0}^{2026} (a_k)^2` is divided by `10007` (note `10007` is prime).\n"
            "Put ONLY the final exact integer (`0..10006`) inside \\boxed{...}."
        ),
    },
    {
        "id": "P5_interval_budget",
        "kind": "code",
        "fn": "max_value",
        "prompt": (
            "Write a Python function `max_value(jobs: list[tuple[int, int, int, int]], budget: int, cooldown: int) -> int`.\n"
            "Each job is `(start, end, cost, value)` with `0 <= start < end`, `cost >= 0`, `value >= 0` (`len(jobs) <= 400`, `0 <= budget <= 200`, `cooldown >= 0`).\n"
            "Select a subset of jobs such that:\n"
            "1. When ordered chronologically, for any two consecutive selected jobs `(s1, e1, ...)` and `(s2, e2, ...)`, `s2 >= e1 + cooldown`.\n"
            "2. The sum of `cost` of selected jobs is `<= budget`.\n"
            "Return the maximum possible sum of `value`.\n"
            "Provide only clean, self-contained Python code inside a single ```python code block."
        ),
    },
]

def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S)
    return blocks[-1] if blocks else text

def extract_boxed_int(text: str):
    matches = re.findall(r"\\boxed\{([^}]*)\}", text)
    if matches:
        s = matches[-1].replace(",", "").replace(" ", "").strip()
        m = re.search(r"-?\d+", s)
        if m:
            return int(m.group(0))
    # fallback: last integer in final line
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None

def grade(prob, content: str):
    if not content:
        return False, "empty content (hit max_tokens in thinking)"
    if prob["kind"] == "int":
        got = extract_boxed_int(content)
        ok = (got == prob["answer"])
        return ok, f"got={got} want={prob['answer']}"
    code = extract_code(content)
    ns = {}
    try:
        exec(code, ns)
        fn = ns[prob["fn"]]
    except Exception as e:
        return False, f"exec/name error: {e}"
    t0 = time.perf_counter()
    try:
        if prob["id"] == "P1_digit_dp":
            cases = build_p1_cases()
            for idx, (L, R) in enumerate(cases):
                got = fn(L, R)
                want = ref_p1_digit_dp(L, R)
                if got != want:
                    return False, f"case {idx} ({L},{R}): got={got} want={want}"
            return True, f"{len(cases)}/{len(cases)} passed ({time.perf_counter()-t0:.2f}s)"
        elif prob["id"] == "P2_coupon_dijkstra":
            cases = build_p2_cases()
            for idx, (n, edges, k) in enumerate(cases):
                got = fn(n, list(edges), k)
                want = ref_p2_dijkstra(n, edges, k)
                if got != want:
                    return False, f"case {idx} (n={n},k={k}): got={got} want={want}"
            return True, f"{len(cases)}/{len(cases)} passed ({time.perf_counter()-t0:.2f}s)"
        elif prob["id"] == "P5_interval_budget":
            cases = build_p5_cases()
            for idx, (jobs, b, cd) in enumerate(cases):
                got = fn(list(jobs), b, cd)
                want = ref_p5_intervals(jobs, b, cd)
                if got != want:
                    return False, f"case {idx} (n={len(jobs)},b={b},cd={cd}): got={got} want={want}"
            return True, f"{len(cases)}/{len(cases)} passed ({time.perf_counter()-t0:.2f}s)"
    except Exception as e:
        return False, f"runtime error: {e}"
    return False, "unknown problem"

def run_eval(url: str, label: str, out_path: str, max_tokens: int = 65536, effort: str = "xhigh", only_ids=None):
    import os
    results_by_id = {}
    if os.path.exists(out_path):
        try:
            prev = json.load(open(out_path))
            for r in prev.get("results", []):
                results_by_id[r["id"]] = r
        except Exception:
            pass

    def flush_summary():
        ordered = [results_by_id[p["id"]] for p in PROBLEMS if p["id"] in results_by_id]
        passed = sum(1 for r in ordered if r["pass"])
        total_toks = sum(r["gen_tokens"] for r in ordered)
        total_wall = sum(r["wall_s"] for r in ordered)
        summary = {
            "label": label,
            "effort": effort,
            "max_tokens": max_tokens,
            "passed": passed,
            "total": len(ordered),
            "total_tokens": total_toks,
            "total_wall_s": round(total_wall, 2),
            "results": ordered,
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    print(f"=== Running {label} ({url}, effort={effort}, max_tokens={max_tokens}) ===", flush=True)
    for prob in PROBLEMS:
        if only_ids is not None and prob["id"] not in only_ids:
            continue
        if prob["id"] in results_by_id and only_ids is None:
            r = results_by_id[prob["id"]]
            mark = "PASS" if r["pass"] else "FAIL"
            print(f"  [{mark}] {r['id']:20s} | (cached) tok={r['gen_tokens']:5d} ({r['tok_per_sec']:5.1f} t/s, {r['wall_s']:5.1f}s) | {r['detail']}", flush=True)
            continue
        body = {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": prob["prompt"]}],
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "seed": 42,
            "stream": False,
        }
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            d = json.loads(resp.read().decode())
        dt = time.perf_counter() - t0
        choice = d["choices"][0]
        msg = choice["message"]
        tim = d.get("timings", {})
        content = msg.get("content") or ""
        reason = msg.get("reasoning_content") or ""
        finish = choice.get("finish_reason", "")
        gen_n = int(tim.get("predicted_n", 0) or 0)
        pps = float(tim.get("predicted_per_second", 0.0) or 0.0)
        ok, detail = grade(prob, content)
        rec = {
            "id": prob["id"],
            "pass": ok,
            "detail": detail,
            "finish_reason": finish,
            "gen_tokens": gen_n,
            "tok_per_sec": round(pps, 1),
            "wall_s": round(dt, 2),
            "reasoning_chars": len(reason),
            "content_chars": len(content),
            "content_preview": content[:800],
        }
        results_by_id[prob["id"]] = rec
        flush_summary()
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {prob['id']:20s} | tok={gen_n:5d} ({pps:5.1f} t/s, {dt:5.1f}s) | fin={finish:6s} | {detail}", flush=True)
    summary = flush_summary()
    print(f"SUMMARY {label}: {summary['passed']}/{summary['total']} passed | total_tok={summary['total_tokens']} | total_wall={summary['total_wall_s']:.1f}s", flush=True)

if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        self_test()
    else:
        only = set(sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] else None
        run_eval(
            sys.argv[1],
            sys.argv[2],
            sys.argv[3],
            int(sys.argv[4]) if len(sys.argv) > 4 else 65536,
            sys.argv[5] if len(sys.argv) > 5 else "xhigh",
            only,
        )
