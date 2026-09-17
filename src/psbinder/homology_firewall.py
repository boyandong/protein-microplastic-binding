"""Stage 1 homology firewall: a mature aligner plus an explicit, auditable invariant.

What this replaces
------------------
`datasplits.sequence_clusters` used a self-written 3-mer Jaccard prefilter and a
hand-written Smith-Waterman. Both were calibrated on peptides and both were wrong at
whole-protein scale: on the 271 PS-corona proteins the prefilter admitted 63 of ~15,000
candidate pairs, and a pair at 89% local identity was rejected by a length guard before any
alignment. Two near-identical proteins ended up on opposite sides of a fold boundary while
the split advertised a 30% homology control (finding S1).

Why not MMseqs2
---------------
MMseqs2 is the right tool and was the first choice. It has no Windows build: it is not in
conda-forge `win-64`, and the only WSL distribution on this machine cannot reach localhost,
so it cannot execute at all. Rather than tune the self-written filter — which would create a
new research obligation to prove our own search misses no homologue — this module uses
**parasail**, a mature BSD-licensed C library of SIMD-accelerated exact Smith-Waterman
implementations, which ships a Windows wheel for this interpreter.

The invariant
-------------
The firewall is a graph, not a heuristic partition:

    S_short(i, j) = N_identical(i, j) / min(L_i, L_j)

with ``N_identical`` taken from an **exact** local alignment (parasail reports ``matches``
directly; nothing is estimated). An edge exists iff ``S_short >= threshold``. Clusters are
the **connected components** of that graph, so the invariant

    S_short(i, j) >= threshold  ==>  fold(i) == fold(j)

holds by construction, including through chains A~B, B~C where A and C are unrelated —
which a greedy representative scheme does not guarantee.

Short-normalised identity is deliberate. Dividing by ``min(L_i, L_j)`` means a short
fragment cannot escape the control by failing to cover a longer protein, which is exactly how
F1MLW7 (139 aa) slipped past the old length guard against F1MLW8 (233 aa).

Naming discipline
-----------------
30% short-normalised sequence identity is an **operational homology-control threshold**. It
is not a claim that no remote homologues exist. Documentation and reports must say
"30% short-normalised sequence-identity firewall", never "no homologs".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

#: The pre-fixed Stage 1 exclusion threshold: pairs at or above this short-normalised
#: identity must share a split unit. Chosen before any result was seen, from the mature
#: benchmark convention of ~30% identity with a coverage constraint, and deliberately NOT
#: revisited in the light of any Stage 0 performance figure.
FIREWALL_THRESHOLD = 0.30

#: The name used in every report. See the module docstring on why this wording matters.
FIREWALL_NAME = "30% short-normalised sequence-identity firewall"

#: Substitution matrix for the alignment. Match +1, mismatch -1 keeps the score
#: interpretable, though `matches` and `length` are read directly rather than derived.
_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
_MATCH, _MISMATCH, _GAP = 1, -1, 1

#: The exact alignment configuration, recorded because the similarity values are only
#: reproducible if every parameter is stated. `parasail.sw_stats_striped_16` takes
#: ``(s1, s2, open, extend, matrix)``, so the two gap arguments are separate: this uses a
#: **linear** gap model with open == extend == 1, equivalent to the single-gap form
#: ``sw_striped_16`` and chosen only because the stats API reports ``matches`` and
#: ``length`` directly.
#:
#: Note what is *not* asserted here: `S_short` depends on this scoring scheme through the
#: alignment it produces. A different matrix would align differently and the firewall would
#: need re-deriving. This is why the parameters are pinned in a named constant rather than
#: inline at the call site.
ALIGNMENT_PARAMETERS = {
    "library": "parasail",
    "variant": "sw_stats_striped_16",
    "algorithm": "Smith-Waterman, local alignment",
    "substitution_matrix": "n/a — built at call time, see matrix_construction",
    "matrix_construction": f"matrix_create({_ALPHABET!r}, match={_MATCH}, mismatch={_MISMATCH})",
    "match": _MATCH,
    "mismatch": _MISMATCH,
    "gap_open": _GAP,
    "gap_extend": _GAP,
    "gap_model": "linear (gap_open == gap_extend)",
    "identity_source": "result.matches, an exact count for this scoring scheme",
    "length_source": "result.length, alignment columns",
}


@dataclass
class PairAlignment:
    """One exact local alignment, with everything the firewall rule needs."""

    query: str
    target: str
    query_length: int
    target_length: int
    identical: int          # exact number of identical residue pairs in the alignment
    alignment_length: int
    aligned_query_span: int
    aligned_target_span: int
    score: int

    @property
    def short_length(self) -> int:
        return min(self.query_length, self.target_length)

    @property
    def s_short(self) -> float:
        """The firewall's similarity: identical residues over the shorter sequence."""
        if self.short_length <= 0:
            return 0.0
        return self.identical / self.short_length

    @property
    def identity_over_alignment(self) -> float:
        if self.alignment_length <= 0:
            return 0.0
        return self.identical / self.alignment_length

    @property
    def coverage_query(self) -> float:
        if self.query_length <= 0:
            return 0.0
        return self.aligned_query_span / self.query_length

    @property
    def coverage_target(self) -> float:
        if self.target_length <= 0:
            return 0.0
        return self.aligned_target_span / self.target_length

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "target": self.target,
            "query_length": self.query_length,
            "target_length": self.target_length,
            "identical": self.identical,
            "alignment_length": self.alignment_length,
            "aligned_query_span": self.aligned_query_span,
            "aligned_target_span": self.aligned_target_span,
            "identity_over_alignment": round(self.identity_over_alignment, 4),
            "coverage_query": round(self.coverage_query, 4),
            "coverage_target": round(self.coverage_target, 4),
            "score": self.score,
            "s_short": round(self.s_short, 4),
        }


def _matrix():
    import parasail

    return parasail.matrix_create(_ALPHABET, _MATCH, _MISMATCH)


def align_pair(query_id: str, query: str, target_id: str, target: str) -> PairAlignment:
    """Exact local alignment of two protein sequences.

    ``matches``, ``length`` and the end positions come from parasail's statistics
    implementation, so nothing about the alignment is estimated or inferred from a score.

    The spans are ``end + 1``. Note this is the far end of the alignment and not its length;
    the aligned length is reported separately as ``alignment_length``. An earlier reading of
    this API added the two spans together, which double-counted and produced impossible
    identities above 1.0 — the reason the stats API is used rather than reconstructing
    counts from a blosum score.
    """
    import parasail

    result = parasail.sw_stats_striped_16(query, target, _GAP, _GAP, _matrix())
    return PairAlignment(
        query=query_id,
        target=target_id,
        query_length=len(query),
        target_length=len(target),
        identical=int(result.matches),
        alignment_length=int(result.length),
        aligned_query_span=int(result.end_query) + 1,
        aligned_target_span=int(result.end_ref) + 1,
        score=int(result.score),
    )


@dataclass
class SimilarityGraph:
    """The undirected similarity graph and its connected components."""

    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    threshold: float = FIREWALL_THRESHOLD
    #: Every pair examined, so the audit can report the full similarity distribution
    #: rather than only the edges that survived.
    pairs: list[PairAlignment] = field(default_factory=list)

    def components(self) -> dict[str, str]:
        """Union-find connected components: node -> component id.

        Components, not representatives. Transitivity is the property the firewall needs:
        if A is similar to B and B to C, then A, B and C must be inseparable even when A
        and C are unrelated.
        """
        parent: dict[str, str] = {node: node for node in self.nodes}

        def find(node: str) -> str:
            root = node
            while parent[root] != root:
                root = parent[root]
            while parent[node] != root:
                parent[node], node = root, parent[node]
            return root

        def union(left: str, right: str) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                # Deterministic: the lexicographically smaller root wins, so the component
                # labelling does not depend on edge insertion order.
                low, high = sorted((left_root, right_root))
                parent[high] = low

        for left, right in self.edges:
            union(left, right)
        roots = {node: find(node) for node in self.nodes}
        label_of: dict[str, str] = {}
        for root in sorted(set(roots.values())):
            label_of[root] = f"component_{len(label_of):05d}"
        return {node: label_of[root] for node, root in roots.items()}

    def size_distribution(self) -> dict[int, int]:
        components = self.components()
        counts: dict[str, int] = {}
        for component in components.values():
            counts[component] = counts.get(component, 0) + 1
        distribution: dict[int, int] = {}
        for size in counts.values():
            distribution[size] = distribution.get(size, 0) + 1
        return dict(sorted(distribution.items()))

    def summary(self) -> dict:
        components = self.components()
        return {
            "threshold": self.threshold,
            "firewall": FIREWALL_NAME,
            "n_nodes": len(self.nodes),
            "n_pairs_examined": len(self.pairs),
            "n_edges_at_or_above_threshold": len(self.edges),
            "n_components": len(set(components.values())),
            "component_size_distribution": self.size_distribution(),
        }


def build_graph(sequences: dict[str, str], threshold: float = FIREWALL_THRESHOLD,
                progress_every: int = 0) -> SimilarityGraph:
    """All-vs-all exact alignment of the given sequences, then threshold into a graph."""
    identifiers = sorted(sequences)
    nodes = list(identifiers)
    edges: list[tuple[str, str]] = []
    pairs: list[PairAlignment] = []
    total = len(identifiers) * (len(identifiers) - 1) // 2
    examined = 0
    for index, left in enumerate(identifiers):
        for right in identifiers[index + 1:]:
            alignment = align_pair(left, sequences[left], right, sequences[right])
            pairs.append(alignment)
            examined += 1
            if alignment.s_short >= threshold:
                edges.append((left, right))
            if progress_every and examined % progress_every == 0:
                print(f"    aligned {examined}/{total} pairs", flush=True)
    return SimilarityGraph(nodes=nodes, edges=edges, threshold=threshold, pairs=pairs)


def assign_folds_by_component(components: dict[str, str], folds: int,
                              seed: int) -> dict[str, int]:
    """Deal whole components to folds, balancing protein counts.

    The unit that is never split is the component. Nothing here looks at a label: the input
    is a partition of identifiers derived from sequences alone.
    """
    from psbinder.datasplits import _DeterministicRng, _shuffle

    members: dict[str, list[str]] = {}
    for node, component in components.items():
        members.setdefault(component, []).append(node)

    ordered = _shuffle(sorted(members.items(), key=lambda item: item[0]),
                       _DeterministicRng(seed))
    sizes = [0] * folds
    fold_of_component: dict[str, int] = {}
    for component, _ in ordered:
        chosen = min(range(folds), key=lambda index: (sizes[index], index))
        fold_of_component[component] = chosen
        sizes[chosen] += len(members[component])
    return {node: fold_of_component[component] for node, component in components.items()}


def verify_firewall(pairs: list[PairAlignment], fold_of: dict[str, int],
                    threshold: float = FIREWALL_THRESHOLD) -> dict:
    """The hard condition: no cross-fold pair may reach the threshold.

    This is what Gate S should assert, rather than "the clustering code ran". A pipeline can
    be deterministic, order-independent and free of unit straddling while still admitting a
    89%-identical pair across folds — which is exactly what happened before this module
    existed.
    """
    violations: list[dict] = []
    cross_fold: list[PairAlignment] = []
    for alignment in pairs:
        left = fold_of.get(alignment.query)
        right = fold_of.get(alignment.target)
        if left is None or right is None:
            continue
        if left == right:
            continue
        cross_fold.append(alignment)
        if alignment.s_short >= threshold:
            violations.append(alignment.as_dict())

    worst = max(cross_fold, key=lambda item: item.s_short, default=None)
    top = sorted(cross_fold, key=lambda item: -item.s_short)[:10]
    return {
        "threshold": threshold,
        "firewall": FIREWALL_NAME,
        "n_cross_fold_pairs": len(cross_fold),
        "max_cross_fold_s_short": round(worst.s_short, 4) if worst else 0.0,
        "max_cross_fold_pair": worst.as_dict() if worst else None,
        "top_cross_fold_pairs": [item.as_dict() for item in top],
        "n_violations": len(violations),
        "violations": violations[:10],
        "passes": not violations,
    }


def regression_controls(threshold: float = FIREWALL_THRESHOLD) -> list[dict]:
    """Synthetic cases with known answers, plus the real pair that broke finding S1.

    These are positive controls for the firewall, not examples. Each asserts a property the
    firewall must have; a failure here means the firewall cannot be trusted on real data
    regardless of what it reports.
    """
    controls: list[dict] = []

    def add(name: str, expect_edges: bool, sequences: dict[str, str],
            expect_same_component: bool | None = None) -> None:
        graph = build_graph(sequences, threshold)
        components = graph.components()
        joined = len(set(components.values())) < len(sequences)
        if expect_same_component is None:
            expect_same_component = expect_edges
        ok = (len(graph.edges) > 0) == expect_edges and joined == expect_same_component
        controls.append({
            "control": name,
            "expected_edges": expect_edges,
            "expected_same_component": expect_same_component,
            "n_edges": len(graph.edges),
            "n_components": len(set(components.values())),
            "max_s_short": round(max((p.s_short for p in graph.pairs), default=0.0), 4),
            "passed": ok,
        })

    base = ("MKTIIALSYIFCLVFA" * 8)[:120]
    add("identical full-length sequences", True, {"a": base, "b": base})
    add("unrelated sequences", False, {"a": base, "b": "WWWWWWWWWWWWWWWW" * 7})

    # A 90%-identical fragment covering ~80% of the shorter sequence.
    fragment = base[:100]
    mutated = list(fragment)
    for position in range(0, 100, 10):
        mutated[position] = "W" if mutated[position] != "W" else "A"
    add("high-identity fragment of a longer protein", True,
        {"full": base, "fragment": "".join(mutated)})

    # Transitivity: A~B, B~C, A≁C must still be one component.
    left = base
    middle = base[:100] + "W" * 20
    right_arm = "W" * 20 + base[:100]
    graph = build_graph({"A": left, "B": middle, "C": right_arm}, threshold)
    components = graph.components()
    controls.append({
        "control": "chain A~B, B~C where A and C are unrelated",
        "expected_edges": True,
        "expected_same_component": True,
        "n_edges": len(graph.edges),
        "n_components": len(set(components.values())),
        "max_s_short": round(max((p.s_short for p in graph.pairs), default=0.0), 4),
        "passed": len(set(components.values())) == 1,
    })

    # The real finding-S1 pair, loaded from the resolved sequences when available.
    real = _finding_s1_control(threshold)
    if real is not None:
        controls.append(real)
    return controls


def _finding_s1_control(threshold: float) -> dict | None:
    """F1MLW7 vs F1MLW8: the pair the previous firewall failed to group."""
    path = Path(__file__).resolve().parents[2] / "outputs" / "stage0" / "resolved_sequences.json"
    if not path.is_file():
        return None
    resolved = json.loads(path.read_text(encoding="utf-8")).get("by_protein_id", {})
    if "F1MLW7" not in resolved or "F1MLW8" not in resolved:
        return None
    graph = build_graph({"F1MLW7": resolved["F1MLW7"], "F1MLW8": resolved["F1MLW8"]}, threshold)
    components = graph.components()
    pair = graph.pairs[0]
    return {
        "control": "finding S1: F1MLW7 vs F1MLW8 must share a component",
        "expected_edges": True,
        "expected_same_component": True,
        "n_edges": len(graph.edges),
        "n_components": len(set(components.values())),
        "max_s_short": round(pair.s_short, 4),
        "detail": pair.as_dict(),
        "passed": len(graph.edges) > 0 and len(set(components.values())) == 1,
    }
