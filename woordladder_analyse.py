#!/usr/bin/env python3
"""
Woordladder-analyse: grafentheoretische analyse van Nederlandse woordladders.
Hamming-afstand 1 (substitutie op één positie, zelfde woordlengte).

Analyseert:
- Samenhangende componenten (connected components)
- Diameter en langste kortste paden (met daadwerkelijke woordreeks)
- Graadverdeling (degree distribution)
- Clustering coëfficiënt
- Hub-woorden (woorden met de meeste buren)
"""

import re
import json
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from time import time


def load_and_filter_words(filepath):
    """Laad woordenlijst, filter op alleen-letters, lowercase, dedup."""
    words_by_length = defaultdict(set)
    letter_pattern = re.compile(r'^[a-zA-ZÀ-ÿ]+$')

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if not word:
                continue
            if letter_pattern.match(word):
                lower = word.lower()
                words_by_length[len(lower)].add(lower)

    return words_by_length


def build_graph(words):
    """
    Bouw een graaf waar knopen woorden zijn en kanten Hamming-afstand 1.
    Gebruikt een 'wildcard bucket' strategie voor efficiëntie:
    voor elk woord, maak patronen door 1 letter te vervangen door '_'.
    Woorden in dezelfde bucket zijn buren.
    """
    G = nx.Graph()
    G.add_nodes_from(words)

    # Wildcard bucket approach
    buckets = defaultdict(list)
    for word in words:
        for i in range(len(word)):
            pattern = word[:i] + '_' + word[i+1:]
            buckets[pattern].append(word)

    # Voeg kanten toe voor woorden in dezelfde bucket
    for pattern, bucket_words in buckets.items():
        for i in range(len(bucket_words)):
            for j in range(i + 1, len(bucket_words)):
                G.add_edge(bucket_words[i], bucket_words[j])

    return G


def find_diameter_path(G, component_nodes):
    """
    Vind de diameter van een component en een pad dat die diameter realiseert.
    Gebruikt dubbele BFS: start bij een willekeurig punt, vind het verste punt,
    doe BFS opnieuw vanaf dat punt.
    """
    if len(component_nodes) <= 1:
        return 0, list(component_nodes)

    # Subgraaf voor deze component
    subG = G.subgraph(component_nodes)

    # Dubbele BFS voor goede benadering, dan exacte diameter
    start = next(iter(component_nodes))

    # Eerste BFS
    paths = nx.single_source_shortest_path_length(subG, start)
    farthest = max(paths, key=paths.get)

    # Tweede BFS vanuit het verste punt
    paths2 = nx.single_source_shortest_path_length(subG, farthest)
    other_end = max(paths2, key=paths2.get)
    diameter_approx = paths2[other_end]

    # Haal het daadwerkelijke pad op
    path = nx.shortest_path(subG, farthest, other_end)

    return diameter_approx, path


def find_exact_diameter_path(G, component_nodes, max_nodes=500):
    """
    Exacte diameter voor kleine componenten, benadering voor grote.
    """
    if len(component_nodes) <= max_nodes:
        subG = G.subgraph(component_nodes)
        # Exacte diameter via eccentriciteit
        try:
            eccentricities = nx.eccentricity(subG)
            diameter = max(eccentricities.values())
            # Vind een knoop met maximale eccentriciteit
            periph_node = max(eccentricities, key=eccentricities.get)
            # Vind het verste punt vanaf die knoop
            lengths = nx.single_source_shortest_path_length(subG, periph_node)
            other_end = max(lengths, key=lengths.get)
            path = nx.shortest_path(subG, periph_node, other_end)
            return diameter, path
        except:
            return find_diameter_path(G, component_nodes)
    else:
        return find_diameter_path(G, component_nodes)


def analyze_length(words, word_length, output_dir):
    """Voer volledige analyse uit voor woorden van een bepaalde lengte."""
    print(f"\n{'='*60}")
    print(f"  ANALYSE WOORDLENGTE {word_length} ({len(words)} woorden)")
    print(f"{'='*60}")

    results = {
        'length': word_length,
        'num_words': len(words),
    }

    if len(words) < 2:
        print("  Te weinig woorden voor analyse.")
        return results

    # Bouw graaf
    t0 = time()
    G = build_graph(words)
    build_time = time() - t0
    print(f"\n  Graaf gebouwd in {build_time:.2f}s")
    print(f"  Knopen: {G.number_of_nodes()}, Kanten: {G.number_of_edges()}")
    results['num_edges'] = G.number_of_edges()

    # Graad-statistieken
    degrees = dict(G.degree())
    degree_values = list(degrees.values())
    avg_degree = np.mean(degree_values)
    max_degree = max(degree_values)
    isolated = sum(1 for d in degree_values if d == 0)

    print(f"\n  Gemiddelde graad: {avg_degree:.2f}")
    print(f"  Maximale graad: {max_degree}")
    print(f"  Geïsoleerde woorden (graad 0): {isolated}")

    results['avg_degree'] = round(avg_degree, 2)
    results['max_degree'] = max_degree
    results['isolated'] = isolated

    # Top-10 hubs
    top_hubs = sorted(degrees.items(), key=lambda x: -x[1])[:10]
    print(f"\n  Top-10 hubs (meeste buren):")
    for word, deg in top_hubs:
        neighbors = sorted(G.neighbors(word))
        print(f"    {word}: {deg} buren → {', '.join(neighbors[:8])}{'...' if deg > 8 else ''}")
    results['top_hubs'] = [(w, d) for w, d in top_hubs]

    # Samenhangende componenten
    components = list(nx.connected_components(G))
    component_sizes = sorted([len(c) for c in components], reverse=True)
    num_components = len(components)

    print(f"\n  Samenhangende componenten: {num_components}")
    print(f"  Grootte grootste component: {component_sizes[0]} ({100*component_sizes[0]/len(words):.1f}%)")
    if len(component_sizes) > 1:
        print(f"  Grootte 2e component: {component_sizes[1]}")
    print(f"  Componentgrootte-verdeling (top 10): {component_sizes[:10]}")

    results['num_components'] = num_components
    results['component_sizes'] = component_sizes
    results['largest_component_pct'] = round(100 * component_sizes[0] / len(words), 1)

    # Clustering coëfficiënt (alleen voor niet-geïsoleerde knopen)
    t0 = time()
    avg_clustering = nx.average_clustering(G)
    clust_time = time() - t0
    print(f"\n  Gemiddelde clustering coëfficiënt: {avg_clustering:.4f} (berekend in {clust_time:.2f}s)")
    results['avg_clustering'] = round(avg_clustering, 4)

    # Diameter en langste kortste paden
    print(f"\n  Diameters berekenen...")
    diameter_results = []

    # Sorteer componenten op grootte (groot naar klein)
    sorted_components = sorted(components, key=len, reverse=True)

    for i, comp in enumerate(sorted_components):
        if len(comp) < 2:
            continue

        t0 = time()
        # Gebruik exacte methode voor componenten tot 2000 knopen
        if len(comp) <= 2000:
            diameter, path = find_exact_diameter_path(G, comp)
        else:
            diameter, path = find_diameter_path(G, comp)

        dt = time() - t0

        diameter_results.append({
            'component_size': len(comp),
            'diameter': diameter,
            'path': path,
            'path_str': ' → '.join(path),
        })

        if i < 5 or diameter > 5:  # Toon top 5 en opvallende
            print(f"    Component {i+1} ({len(comp)} woorden): diameter = {diameter}")
            print(f"      Pad: {' → '.join(path)}")
            if dt > 1:
                print(f"      (berekend in {dt:.1f}s)")

    results['diameters'] = diameter_results

    # Graadverdeling voor visualisatie
    degree_count = Counter(degree_values)
    results['degree_distribution'] = dict(degree_count)

    # --- Visualisaties ---

    # 1. Graadverdeling
    fig, ax = plt.subplots(figsize=(10, 6))
    degs = sorted(degree_count.keys())
    counts = [degree_count[d] for d in degs]
    ax.bar(degs, counts, color='steelblue', edgecolor='white')
    ax.set_xlabel('Graad (aantal buren)', fontsize=12)
    ax.set_ylabel('Aantal woorden', fontsize=12)
    ax.set_title(f'Graadverdeling – {word_length}-letterwoorden ({len(words)} woorden)', fontsize=14)
    ax.set_yscale('log')
    plt.tight_layout()
    fig.savefig(f'{output_dir}/graadverdeling_{word_length}.png', dpi=150)
    plt.close(fig)

    # 2. Componentgrootte-verdeling
    if num_components > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        size_count = Counter(component_sizes)
        sizes = sorted(size_count.keys(), reverse=True)
        counts = [size_count[s] for s in sizes]
        ax.bar(range(len(sizes)), counts, color='coral', edgecolor='white')
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([str(s) for s in sizes], rotation=45, ha='right', fontsize=8)
        ax.set_xlabel('Componentgrootte', fontsize=12)
        ax.set_ylabel('Aantal componenten', fontsize=12)
        ax.set_title(f'Componentgrootte-verdeling – {word_length}-letterwoorden', fontsize=14)
        ax.set_yscale('log')
        plt.tight_layout()
        fig.savefig(f'{output_dir}/componentgrootte_{word_length}.png', dpi=150)
        plt.close(fig)

    # 3. Visualisatie van de grootste component (als die niet te groot is)
    largest_comp = max(components, key=len)
    if len(largest_comp) <= 300:
        fig, ax = plt.subplots(figsize=(14, 14))
        subG = G.subgraph(largest_comp)

        # Kleur op basis van graad
        node_degrees = dict(subG.degree())
        node_colors = [node_degrees[n] for n in subG.nodes()]

        pos = nx.spring_layout(subG, k=2/np.sqrt(len(largest_comp)), iterations=50, seed=42)

        nodes = nx.draw_networkx_nodes(subG, pos, node_size=80,
                                        node_color=node_colors, cmap=plt.cm.YlOrRd,
                                        edgecolors='gray', linewidths=0.5, ax=ax)
        nx.draw_networkx_edges(subG, pos, alpha=0.2, width=0.5, ax=ax)

        # Labels alleen voor hubs (graad > gemiddeld + 2*std)
        threshold = np.mean(list(node_degrees.values())) + 1.5 * np.std(list(node_degrees.values()))
        labels = {n: n for n in subG.nodes() if node_degrees[n] >= max(threshold, 3)}
        nx.draw_networkx_labels(subG, pos, labels, font_size=7, ax=ax)

        plt.colorbar(nodes, label='Graad', ax=ax)
        ax.set_title(f'Grootste component – {word_length}-letterwoorden ({len(largest_comp)} woorden)', fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        fig.savefig(f'{output_dir}/netwerk_{word_length}.png', dpi=150)
        plt.close(fig)

    return results


def main():
    filepath = '/sessions/ecstatic-amazing-babbage/mnt/woordenlijst/wordlist.txt'
    output_dir = '/sessions/ecstatic-amazing-babbage/mnt/woordenlijst'

    print("Woordenlijst laden en filteren...")
    words_by_length = load_and_filter_words(filepath)

    print(f"\nAantal woorden per lengte (na filtering):")
    for length in sorted(words_by_length.keys()):
        if 1 <= length <= 15:
            print(f"  {length} letters: {len(words_by_length[length])} woorden")

    all_results = {}

    # Analyseer woordlengtes 2 t/m 5
    for wl in range(2, 6):
        words = words_by_length.get(wl, set())
        if words:
            results = analyze_length(words, wl, output_dir)
            all_results[wl] = results

    # Sla resultaten op als JSON voor verdere verwerking
    with open(f'{output_dir}/woordladder_resultaten.json', 'w', encoding='utf-8') as f:
        # Converteer sets etc. voor JSON
        json_results = {}
        for wl, res in all_results.items():
            jr = dict(res)
            if 'diameters' in jr:
                for d in jr['diameters']:
                    if 'path' in d:
                        d['path'] = list(d['path'])
            json_results[str(wl)] = jr
        json.dump(json_results, f, ensure_ascii=False, indent=2)

    print(f"\n\nResultaten opgeslagen in {output_dir}/")
    print("Klaar!")

    return all_results


if __name__ == '__main__':
    results = main()
