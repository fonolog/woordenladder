#!/usr/bin/env python3
"""Generate word ladder puzzle data from Dutch word list."""

import json
import random
from collections import defaultdict, deque

# Read 4-letter lowercase words
with open("wordlist.txt") as f:
    words = sorted(set(
        line.strip().lower() for line in f
        if len(line.strip()) == 4 and line.strip().isalpha() and line.strip().islower()
    ))

print(f"Total 4-letter words: {len(words)}")

# Build adjacency graph: words connected by exactly 1 letter change
word_set = set(words)

def neighbors(word):
    result = []
    for i in range(4):
        for c in 'abcdefghijklmnopqrstuvwxyz':
            if c != word[i]:
                candidate = word[:i] + c + word[i+1:]
                if candidate in word_set:
                    result.append(candidate)
    return result

# Build graph
graph = {}
for w in words:
    nbrs = neighbors(w)
    if nbrs:
        graph[w] = nbrs

print(f"Words with at least one neighbor: {len(graph)}")

# BFS shortest path
def bfs_path(start, end):
    if start == end:
        return [start]
    visited = {start}
    queue = deque([(start, [start])])
    while queue:
        node, path = queue.popleft()
        for nbr in graph.get(node, []):
            if nbr == end:
                return path + [nbr]
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, path + [nbr]))
    return None

# Find connected components using BFS
def find_components():
    visited = set()
    components = []
    for w in graph:
        if w not in visited:
            comp = set()
            queue = deque([w])
            while queue:
                node = queue.popleft()
                if node in comp:
                    continue
                comp.add(node)
                for nbr in graph.get(node, []):
                    if nbr not in visited and nbr not in comp:
                        queue.append(nbr)
            visited |= comp
            components.append(comp)
    components.sort(key=len, reverse=True)
    return components

components = find_components()
print(f"Largest component: {len(components[0])} words")
print(f"Components: {[len(c) for c in components[:10]]}")

# Work with the largest component only (ensures paths exist)
main_component = sorted(components[0])
print(f"Using {len(main_component)} words from main component")

# Find puzzle pairs: no shared letters, path exists
def shares_no_letters(w1, w2):
    return len(set(w1) & set(w2)) == 0

random.seed(42)

puzzles = []
tried = set()
used_starts = defaultdict(int)
target = 600
max_per_start = 5  # limit puzzles per start word for variety

# Random sampling of pairs
attempts = 0
while len(puzzles) < target and attempts < 50000:
    attempts += 1
    w1, w2 = random.sample(main_component, 2)
    if not shares_no_letters(w1, w2):
        continue
    if used_starts[w1] >= max_per_start:
        continue
    pair = tuple(sorted([w1, w2]))
    if pair in tried:
        continue
    tried.add(pair)
    path = bfs_path(w1, w2)
    if path and 4 <= len(path) <= 10:
        used_starts[w1] += 1
        puzzles.append({
            "start": w1,
            "end": w2,
            "optimal": len(path) - 1
        })

print(f"Found {len(puzzles)} puzzles")

# Show some examples
for p in puzzles[:5]:
    path = bfs_path(p["start"], p["end"])
    print(f"  {p['start']} -> {p['end']}: {' -> '.join(path)} ({p['optimal']} steps)")

# Output data
data = {
    "words": sorted(graph.keys()),
    "puzzles": puzzles
}

with open("puzzle_data.json", "w") as f:
    json.dump(data, f)

print(f"\nOutput: {len(data['words'])} words, {len(data['puzzles'])} puzzles")
