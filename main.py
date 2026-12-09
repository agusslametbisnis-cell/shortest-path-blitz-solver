"""Shortest Path Blitz — single-source shortest path solver.

Reads one case from /input/<id>.in and writes the answers to
/output/<id>.out. Python 3.13, standard library only.

Input:  N M Q, then M lines "u v w" (directed edge u -> v, weight w),
then Q lines "s t" (query). Nodes are 0..N-1, weights are non-negative
integers (0 allowed, parallel edges and self-loops allowed).
Output: Q lines, one exact shortest-path distance per query in input
order, or -1 when t is unreachable from s (s == t answers 0).

Method: Dijkstra with a binary heap, once per distinct query source,
stopping as soon as that source's targets are all settled. Queries are
deduplicated by (source, target) pair, so repeated pairs cost nothing
extra. Distances stay exact Python integers (paths can exceed 2**53).

Speed notes: one O(N) pair of scratch arrays is allocated once and
reused for every source via generation stamps, so a test with hundreds
of sources pays no per-source O(N) reset; the heap loop keeps all hot
names local; input is parsed in one pass with map(int, ...).
"""

import os
import sys
from heapq import heappush, heappop


def solve(in_path, out_path):
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    ans = [-1] * q
    if q == 0:
        _write(out_path, ans)
        return

    # Group queries by source, then by target: {src: {tgt: [positions]}}.
    by_src = {}
    idx = 3 + 3 * m
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        d = by_src.get(s)
        if d is None:
            by_src[s] = {t: [qi]}
        else:
            lst = d.get(t)
            if lst is None:
                d[t] = [qi]
            else:
                lst.append(qi)

    # No edges at all: only s == t is reachable (distance 0).
    if m == 0:
        for s, tgts in by_src.items():
            lst = tgts.get(s)
            if lst is not None:
                for qi in lst:
                    ans[qi] = 0
        _write(out_path, ans)
        return

    # Adjacency: list per node of (neighbour, weight). Parallel edges are
    # all kept; Dijkstra picks the lightest use of each.
    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        adj[nums[idx]].append((nums[idx + 1], nums[idx + 2]))
        idx += 3

    # Scratch arrays, reused across sources via generation stamps.
    dist = [0] * n
    seen = [0] * n
    done = [0] * n
    gen = 0
    push = heappush
    pop = heappop

    for src, tgts in by_src.items():
        gen += 1
        remaining = set(tgts)
        # s == t answers 0 without any search.
        if src in remaining:
            for qi in tgts[src]:
                ans[qi] = 0
            remaining.discard(src)
            if not remaining:
                continue
        # A source with no outgoing edge reaches nothing else.
        if not adj[src]:
            continue
        dist[src] = 0
        seen[src] = gen
        heap = [(0, src)]
        while heap:
            d, u = pop(heap)
            if seen[u] != gen or d != dist[u] or done[u] == gen:
                continue
            done[u] = gen
            if u in remaining:
                for qi in tgts[u]:
                    ans[qi] = d
                remaining.discard(u)
                if not remaining:
                    break
            du = d
            for v, w in adj[u]:
                nd = du + w
                if seen[v] != gen or nd < dist[v]:
                    dist[v] = nd
                    seen[v] = gen
                    push(heap, (nd, v))

    _write(out_path, ans)


def _write(out_path, ans):
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


def main(argv):
    if len(argv) == 3:
        # Local use: main.py <input.in> <output.out>
        solve(argv[1], argv[2])
        return
    # In the grading sandbox /input and /output are mounts; under the
    # process driver they are handed over as MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR instead (same names the house scorer uses).
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(os.listdir(in_dir))
    in_name = names[0]
    in_path = os.path.join(in_dir, in_name)
    stem = in_name[:-3] if in_name.endswith(".in") else in_name
    solve(in_path, os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main(sys.argv)
