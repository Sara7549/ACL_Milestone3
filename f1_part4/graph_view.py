"""Retrieval-trace rendering for graphical results: drawing, node table, edge table, relationship statements."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from contracts import GraphPayload

LABEL_COLORS = {"Driver": "#4c78a8", "Constructor": "#f58518", "Circuit": "#54a24b", "Race": "#e45756", "Season": "#b279a2",
                "Result": "#9d9d9d", "Qualifying": "#72b7b2", "PitStop": "#eeca3b", "Status": "#ff9da6"}


def node_table(g: GraphPayload) -> pd.DataFrame:
    rows = [{"id": n["id"], "label": n.get("label", ""), "caption": n.get("caption", ""),
             "properties": ", ".join(f"{k}={v}" for k, v in (n.get("props") or {}).items())} for n in g.nodes]
    return pd.DataFrame(rows, columns=["id", "label", "caption", "properties"])


def edge_table(g: GraphPayload) -> pd.DataFrame:
    cap = {n["id"]: n.get("caption") or n["id"] for n in g.nodes}
    rows = [{"source": e["source"], "relationship": e["type"], "target": e["target"],
             "reads as": f"{cap.get(e['source'], e['source'])} -[{e['type']}]-> {cap.get(e['target'], e['target'])}"} for e in g.edges]
    return pd.DataFrame(rows, columns=["source", "relationship", "target", "reads as"])


def relationship_statements(g: GraphPayload) -> List[str]:
    """Schema-level statements with how many times each occurs, e.g. (Result)-[:BY_DRIVER]->(Driver)  x3."""
    lab = {n["id"]: n.get("label", "?") for n in g.nodes}
    c = Counter((lab.get(e["source"], "?"), e["type"], lab.get(e["target"], "?")) for e in g.edges)
    return [f"(:{a})-[:{r}]->(:{b})  × {n}" for (a, r, b), n in sorted(c.items())]


def draw_subgraph(g: GraphPayload, height: float = 4.2):
    G = nx.DiGraph()
    for n in g.nodes:
        G.add_node(n["id"], **n)
    for e in g.edges:
        G.add_edge(e["source"], e["target"], type=e["type"])
    fig, ax = plt.subplots(figsize=(7.5, height))
    if len(G) == 0:
        ax.axis("off")
        return fig
    pos = nx.spring_layout(G, seed=7, k=1.2 / max(1, len(G)) ** 0.5)
    colors = [LABEL_COLORS.get(G.nodes[n].get("label"), "#bbbbbb") for n in G]
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowsize=14, edge_color="#888", node_size=1400, width=1.2)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=1400, edgecolors="white")
    nx.draw_networkx_labels(G, pos, {n: G.nodes[n].get("caption", n) for n in G}, ax=ax, font_size=6.5, font_color="black")
    nx.draw_networkx_edge_labels(G, pos, {(u, v): d["type"] for u, v, d in G.edges(data=True)}, ax=ax, font_size=6, font_color="#555")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in LABEL_COLORS.items()
               if any(G.nodes[n].get("label") == l for n in G)]
    ax.legend(handles=handles, loc="lower left", fontsize=7, frameon=False)
    ax.axis("off")
    fig.tight_layout()
    return fig
