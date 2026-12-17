"""Entry for make.fun's "Minimum Vertex Cover: Fast Exact Graph Kernel".

Reads a batch of undirected graphs from /input/<id>.in and writes the exact
minimum vertex cover size of each to /output/<id>.out, one integer per line.

A vertex cover's complement is an independent set, so the minimum cover is
n minus the maximum independent set. The search below finds a maximum
independent set by branch and reduce over a bitmask of the live vertices:

- a vertex of degree 0 is always in some maximum independent set: take it;
- a vertex of degree 1 is too (swap it for its only neighbour): take it and
  drop its neighbour;
- a vertex of degree 2 whose two neighbours touch sits in a triangle, and
  some maximum independent set holds it: take the triangle's best vertex.

Otherwise it branches on a vertex of most neighbours, either taking it
(dropping it and its neighbours) or leaving it out, and memoises every
reduced subproblem it meets, keyed by its bitmask.
"""

import os


def solve_graph(n, edges):
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    memo = {}

    def mis(P):
        # maximum independent set of the subgraph induced by the mask P
        extra = 0
        while P:
            reduced = False
            Q = P
            while Q:
                b = Q & -Q
                Q ^= b
                v = b.bit_length() - 1
                nb = adj[v] & P
                if nb == 0:
                    P ^= b
                    extra += 1
                    reduced = True
                    break
                if nb & (nb - 1) == 0:
                    P &= ~(b | nb)
                    extra += 1
                    reduced = True
                    break
                if nb.bit_count() == 2:
                    u = nb & -nb
                    w = nb ^ u
                    if adj[u.bit_length() - 1] & w:
                        P &= ~(b | nb)
                        extra += 1
                        reduced = True
                        break
            if not reduced:
                break
        if P == 0:
            return extra
        known = memo.get(P)
        if known is not None:
            return extra + known
        best_v = -1
        best_d = -1
        Q = P
        while Q:
            b = Q & -Q
            Q ^= b
            v = b.bit_length() - 1
            d = (adj[v] & P).bit_count()
            if d > best_d:
                best_d = d
                best_v = v
        b = 1 << best_v
        take = 1 + mis(P & ~(adj[best_v] | b))
        skip = mis(P ^ b)
        best = take if take > skip else skip
        memo[P] = best
        return extra + best

    return n - mis((1 << n) - 1)


def main():
    name = os.listdir("/input")[0]
    tokens = open(os.path.join("/input", name), "rb").read().split()
    pos = 0
    graphs = int(tokens[pos])
    pos += 1
    answers = []
    for _ in range(graphs):
        n = int(tokens[pos])
        m = int(tokens[pos + 1])
        pos += 2
        edges = []
        for _ in range(m):
            edges.append((int(tokens[pos]), int(tokens[pos + 1])))
            pos += 2
        answers.append(solve_graph(n, edges))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as f:
        f.write("\n".join(map(str, answers)) + "\n")


if __name__ == "__main__":
    main()
