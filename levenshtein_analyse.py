#!/usr/bin/env python3
"""
Woordladder-analyse met Levenshtein-afstand 1.
Buren: substitutie (zelfde lengte), insertie (+1 letter), deletie (-1 letter).
Woorden van verschillende lengtes kunnen nu buren zijn.

Efficiënte constructie:
- Substitutie: wildcard bucket approach per lengte
- Deletie/insertie: voor elk woord, genereer alle deletie-varianten en check
"""

import re
import json
from collections import defaultdict, Counter
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from time import time
import random

random.seed(42)

OUTPUT_DIR = '/sessions/ecstatic-amazing-babbage/mnt/woordenlijst'
WORDLIST = '/sessions/ecstatic-amazing-babbage/mnt/woordenlijst/wordlist.txt'


def load_and_filter_words(filepath):
    """Laad woordenlijst, filter op alleen-letters, lowercase, dedup."""
    all_words = set()
    words_by_length = defaultdict(set)
    letter_pattern = re.compile(r'^[a-zA-ZÀ-ÿ]+$')

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if word and letter_pattern.match(word):
                lower = word.lower()
                all_words.add(lower)
                words_by_length[len(lower)].add(lower)

    return all_words, words_by_length


def build_levenshtein_graph(all_words, words_by_length, max_length=15):
    """
    Bouw een graaf waar kanten Levenshtein-afstand 1 hebben.
    Drie soorten kanten:
    1. Substitutie (zelfde lengte): wildcard buckets
    2. Deletie/insertie (lengte n ↔ n-1): genereer deletie-varianten
    """
    # Filter op max_length
    filtered = {w for w in all_words if len(w) <= max_length}

    G = nx.Graph()
    G.add_nodes_from(filtered)

    sub_edges = 0
    del_edges = 0

    # --- 1. Substitutie-kanten (per lengte) ---
    print("  Substitutie-kanten bouwen...")
    for length in sorted(words_by_length.keys()):
        if length > max_length:
            continue
        words = words_by_length[length]
        buckets = defaultdict(list)
        for word in words:
            for i in range(length):
                pattern = word[:i] + '_' + word[i+1:]
                buckets[pattern].append(word)
        for bucket_words in buckets.values():
            for i in range(len(bucket_words)):
                for j in range(i + 1, len(bucket_words)):
                    if not G.has_edge(bucket_words[i], bucket_words[j]):
                        G.add_edge(bucket_words[i], bucket_words[j], type='sub')
                        sub_edges += 1

    # --- 2. Deletie/insertie-kanten (lengte n ↔ n-1) ---
    print("  Deletie/insertie-kanten bouwen...")
    for length in sorted(words_by_length.keys()):
        if length > max_length or length < 2:
            continue
        shorter_words = words_by_length.get(length - 1, set())
        if not shorter_words:
            continue

        for word in words_by_length[length]:
            # Genereer alle mogelijke deleties
            for i in range(length):
                deleted = word[:i] + word[i+1:]
                if deleted in shorter_words:
                    if not G.has_edge(word, deleted):
                        G.add_edge(word, deleted, type='del')
                        del_edges += 1

    print(f"  Substitutie-kanten: {sub_edges}")
    print(f"  Deletie/insertie-kanten: {del_edges}")
    print(f"  Totaal kanten: {G.number_of_edges()}")

    return G


def estimate_diameter(G, component_nodes, num_samples=15):
    """Schat diameter via multi-source dubbele BFS."""
    if len(component_nodes) <= 1:
        return 0, list(component_nodes)

    subG = G.subgraph(component_nodes)
    best_diameter = 0
    best_path = []
    nodes_list = list(component_nodes)

    starts = random.sample(nodes_list, min(num_samples, len(nodes_list)))
    for start in starts:
        lengths = nx.single_source_shortest_path_length(subG, start)
        farthest = max(lengths, key=lengths.get)
        lengths2 = nx.single_source_shortest_path_length(subG, farthest)
        other_end = max(lengths2, key=lengths2.get)
        d = lengths2[other_end]
        if d > best_diameter:
            best_diameter = d
            best_path = nx.shortest_path(subG, farthest, other_end)

    return best_diameter, best_path


def analyze_graph(G, words_by_length, max_length):
    """Voer volledige analyse uit op de Levenshtein-graaf."""
    results = {}

    print(f"\n{'='*60}")
    print(f"  LEVENSHTEIN-ANALYSE (woorden t/m {max_length} letters)")
    print(f"  Knopen: {G.number_of_nodes()}, Kanten: {G.number_of_edges()}")
    print(f"{'='*60}")

    results['num_nodes'] = G.number_of_nodes()
    results['num_edges'] = G.number_of_edges()

    # --- Graad-statistieken ---
    degrees = dict(G.degree())
    degree_values = list(degrees.values())
    avg_degree = np.mean(degree_values)
    max_degree = max(degree_values)
    isolated = sum(1 for d in degree_values if d == 0)

    print(f"\n  Gemiddelde graad: {avg_degree:.2f}")
    print(f"  Maximale graad: {max_degree}")
    print(f"  Geïsoleerde woorden: {isolated} ({100*isolated/G.number_of_nodes():.1f}%)")

    results['avg_degree'] = round(avg_degree, 2)
    results['max_degree'] = max_degree
    results['isolated'] = isolated

    # Top-20 hubs
    top_hubs = sorted(degrees.items(), key=lambda x: -x[1])[:20]
    print(f"\n  Top-20 hubs:")
    for word, deg in top_hubs:
        print(f"    {word} ({len(word)} letters): {deg} buren")
    results['top_hubs'] = [(w, d, len(w)) for w, d in top_hubs]

    # --- Graad per woordlengte ---
    print(f"\n  Gemiddelde graad per woordlengte:")
    degree_by_length = defaultdict(list)
    for word, deg in degrees.items():
        degree_by_length[len(word)].append(deg)

    length_stats = {}
    for length in sorted(degree_by_length.keys()):
        degs = degree_by_length[length]
        avg = np.mean(degs)
        mx = max(degs)
        iso = sum(1 for d in degs if d == 0)
        n = len(degs)
        print(f"    {length:2d} letters: gem={avg:.2f}, max={mx}, geïsoleerd={iso}/{n} ({100*iso/n:.1f}%)")
        length_stats[str(length)] = {
            'num_words': n, 'avg_degree': round(avg, 2), 'max_degree': mx,
            'isolated': iso, 'isolated_pct': round(100*iso/n, 1)
        }
    results['length_stats'] = length_stats

    # --- Componenten ---
    print(f"\n  Componenten berekenen...")
    t0 = time()
    components = list(nx.connected_components(G))
    print(f"  ({time()-t0:.1f}s)")
    component_sizes = sorted([len(c) for c in components], reverse=True)
    num_components = len(components)

    print(f"  Samenhangende componenten: {num_components}")
    print(f"  Grootste component: {component_sizes[0]} ({100*component_sizes[0]/G.number_of_nodes():.1f}%)")
    if len(component_sizes) > 1:
        print(f"  2e component: {component_sizes[1]}")
    print(f"  Top-10 componentgroottes: {component_sizes[:10]}")

    results['num_components'] = num_components
    results['component_sizes_top50'] = component_sizes[:50]
    results['largest_component_pct'] = round(100 * component_sizes[0] / G.number_of_nodes(), 1)

    # Lengte-distributie in de grootste component
    largest_comp = max(components, key=len)
    comp_length_dist = Counter(len(w) for w in largest_comp)
    print(f"\n  Woordlengte-distributie in de grootste component:")
    for length in sorted(comp_length_dist.keys()):
        total = len(words_by_length.get(length, set()))
        if total > 0 and length <= max_length:
            count = comp_length_dist[length]
            print(f"    {length:2d} letters: {count}/{total} ({100*count/total:.1f}%)")
    results['largest_comp_by_length'] = {str(k): v for k, v in comp_length_dist.items()}

    # --- Clustering (sample) ---
    print(f"\n  Clustering berekenen (sample)...")
    t0 = time()
    sample = random.sample(list(G.nodes()), min(5000, G.number_of_nodes()))
    avg_clustering = nx.average_clustering(G, nodes=sample)
    print(f"  Gemiddelde clustering: {avg_clustering:.4f} ({time()-t0:.1f}s)")
    results['avg_clustering'] = round(avg_clustering, 4)

    # --- Diameter (top componenten) ---
    print(f"\n  Diameters schatten...")
    sorted_components = sorted(components, key=len, reverse=True)
    diameter_results = []

    for i, comp in enumerate(sorted_components[:5]):
        if len(comp) < 2:
            continue

        t0 = time()
        if len(comp) <= 500:
            subG = G.subgraph(comp)
            try:
                ecc = nx.eccentricity(subG)
                diameter = max(ecc.values())
                pnode = max(ecc, key=ecc.get)
                lens = nx.single_source_shortest_path_length(subG, pnode)
                oend = max(lens, key=lens.get)
                path = nx.shortest_path(subG, pnode, oend)
                exact = True
            except:
                diameter, path = estimate_diameter(G, comp)
                exact = False
        else:
            n_samples = min(30, max(15, len(comp) // 500))
            diameter, path = estimate_diameter(G, comp, num_samples=n_samples)
            exact = False

        dt = time() - t0
        label = "exact" if exact else "≈"

        # Toon woordlengtes in het pad
        path_with_len = [f"{w}({len(w)})" for w in path]

        diameter_results.append({
            'component_size': len(comp),
            'diameter': diameter,
            'path': list(path),
            'path_str': ' → '.join(path),
            'exact': exact,
        })

        print(f"    Component {i+1} ({len(comp)} woorden): diameter {label}{diameter} [{dt:.1f}s]")
        # Print pad in chunks
        if len(path) <= 30:
            print(f"      {' → '.join(path)}")
        else:
            for chunk_start in range(0, len(path), 15):
                chunk = path[chunk_start:chunk_start+15]
                prefix = "      " if chunk_start == 0 else "        → "
                print(f"{prefix}{' → '.join(chunk)}")

    results['diameters'] = diameter_results
    results['degree_distribution'] = {str(k): v for k, v in Counter(degree_values).items()}

    return results, components


def make_visualizations(G, results, components, words_by_length, max_length):
    """Maak alle visualisaties."""
    od = OUTPUT_DIR

    # --- 1. Graad per woordlengte: Hamming vs Levenshtein ---
    # Laad Hamming resultaten voor vergelijking
    try:
        with open(f'{od}/woordladder_resultaten.json', 'r') as f:
            hamming_data = json.load(f)
    except:
        hamming_data = {}

    lengths = list(range(2, max_length + 1))
    lev_avg = []
    ham_avg = []
    lev_iso_pct = []
    ham_iso_pct = []

    for l in lengths:
        ls = results['length_stats'].get(str(l), {})
        lev_avg.append(ls.get('avg_degree', 0))
        lev_iso_pct.append(ls.get('isolated_pct', 100))

        hd = hamming_data.get(str(l), {})
        ham_avg.append(hd.get('avg_degree', 0))
        n = hd.get('num_words', 1)
        iso = hd.get('isolated', n)
        ham_iso_pct.append(100 * iso / max(n, 1))

    # Plot: gemiddelde graad vergelijking
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(lengths))
    w = 0.35
    ax.bar(x - w/2, ham_avg, w, label='Hamming', color='steelblue', alpha=0.8)
    ax.bar(x + w/2, lev_avg, w, label='Levenshtein', color='coral', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in lengths])
    ax.set_xlabel('Woordlengte', fontsize=12)
    ax.set_ylabel('Gemiddelde graad', fontsize=12)
    ax.set_title('Gemiddelde graad: Hamming vs Levenshtein', fontsize=14)
    ax.legend(fontsize=12)
    plt.tight_layout()
    fig.savefig(f'{od}/lev_vergelijking_graad.png', dpi=150)
    plt.close(fig)

    # Plot: isolatie vergelijking
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(lengths, ham_iso_pct, 'o-', color='steelblue', linewidth=2.5, markersize=8, label='Hamming: geïsoleerd (%)')
    ax.plot(lengths, lev_iso_pct, 's-', color='coral', linewidth=2.5, markersize=8, label='Levenshtein: geïsoleerd (%)')
    ax.set_xlabel('Woordlengte', fontsize=12)
    ax.set_ylabel('% geïsoleerde woorden', fontsize=12)
    ax.set_title('Isolatie per woordlengte: Hamming vs Levenshtein', fontsize=14)
    ax.legend(fontsize=12)
    ax.set_xticks(lengths)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{od}/lev_vergelijking_isolatie.png', dpi=150)
    plt.close(fig)

    # --- 2. Component-dekkingspercentage per woordlengte ---
    largest_comp = max(components, key=len)
    comp_by_len = Counter(len(w) for w in largest_comp)

    fig, ax = plt.subplots(figsize=(14, 8))
    ham_pcts = []
    lev_pcts = []
    for l in lengths:
        total = len(words_by_length.get(l, set()))
        in_comp = comp_by_len.get(l, 0)
        lev_pcts.append(100 * in_comp / max(total, 1))

        hd = hamming_data.get(str(l), {})
        ham_pcts.append(hd.get('largest_component_pct', 0))

    ax.plot(lengths, ham_pcts, 'o-', color='steelblue', linewidth=2.5, markersize=8, label='Hamming: grootste comp. (%)')
    ax.plot(lengths, lev_pcts, 's-', color='coral', linewidth=2.5, markersize=8, label='Levenshtein: in reuzencomp. (%)')
    ax.set_xlabel('Woordlengte', fontsize=12)
    ax.set_ylabel('% van woorden in grootste component', fontsize=12)
    ax.set_title('Grootste component per woordlengte: Hamming vs Levenshtein', fontsize=14)
    ax.legend(fontsize=12)
    ax.set_xticks(lengths)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{od}/lev_vergelijking_component.png', dpi=150)
    plt.close(fig)

    # --- 3. Graadverdeling (log-log) ---
    degree_dist = results['degree_distribution']
    degs = sorted(int(k) for k in degree_dist.keys())
    counts = [degree_dist[str(d)] for d in degs]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(degs, counts, s=15, alpha=0.6, color='coral')
    ax.set_xlabel('Graad (aantal buren)', fontsize=12)
    ax.set_ylabel('Aantal woorden', fontsize=12)
    ax.set_title('Graadverdeling – Levenshtein-graaf (alle woorden t/m 15 letters)', fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{od}/lev_graadverdeling.png', dpi=150)
    plt.close(fig)

    # --- 4. Componentgrootte-verdeling ---
    comp_sizes = sorted([len(c) for c in components], reverse=True)
    size_count = Counter(comp_sizes)

    fig, ax = plt.subplots(figsize=(12, 7))
    sizes = sorted(size_count.keys())
    counts = [size_count[s] for s in sizes]
    ax.scatter(sizes, counts, s=15, alpha=0.6, color='seagreen')
    ax.set_xlabel('Componentgrootte', fontsize=12)
    ax.set_ylabel('Aantal componenten', fontsize=12)
    ax.set_title('Componentgrootte-verdeling – Levenshtein-graaf', fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f'{od}/lev_componentgrootte.png', dpi=150)
    plt.close(fig)

    print("  Visualisaties opgeslagen.")


def main():
    print("Woordenlijst laden en filteren...")
    all_words, words_by_length = load_and_filter_words(WORDLIST)

    max_length = 15

    # Filter
    filtered = {w for w in all_words if len(w) <= max_length}
    print(f"Totaal woorden (≤{max_length} letters): {len(filtered)}")
    for l in sorted(words_by_length.keys()):
        if l <= max_length:
            print(f"  {l:2d} letters: {len(words_by_length[l])}")

    # Bouw graaf
    print(f"\nLevenshtein-graaf bouwen...")
    t0 = time()
    G = build_levenshtein_graph(all_words, words_by_length, max_length=max_length)
    print(f"Graaf gebouwd in {time()-t0:.1f}s")

    # Analyse
    results, components = analyze_graph(G, words_by_length, max_length)

    # Visualisaties
    print("\nVisualisaties genereren...")
    make_visualizations(G, results, components, words_by_length, max_length)

    # Opslaan
    json_results = dict(results)
    # Clean up non-serializable items
    if 'diameters' in json_results:
        for d in json_results['diameters']:
            d['path'] = list(d.get('path', []))

    with open(f'{OUTPUT_DIR}/levenshtein_resultaten.json', 'w', encoding='utf-8') as f:
        json.dump(json_results, f, ensure_ascii=False, indent=2)

    print(f"\nResultaten opgeslagen.")
    print("Klaar!")


if __name__ == '__main__':
    main()
