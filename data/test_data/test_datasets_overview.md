# Test Datasets — PDF Retrieval with Vision-Language Models

## Project Context

This project evaluates embedding-based PDF retrieval systems across two model families:
- **Text models** (sentence-transformers): embed extracted text and retrieve by cosine similarity
- **Multimodal models** (ColPali): embed page images and retrieve via late interaction scoring

All models are tested on the same queries. Given a query, the system returns a ranked list of PDF pages. Evaluation uses **Recall@5** (are all relevant pages in the top 5 results?) and **MRR@5** (mean reciprocal rank of the first hit).

The source documents are 8 university exercise sheets and a mock exam from the course *Algorithmen, KI & Data Science 1* (WS 2025/26) at Universität Würzburg, covering: heaps & hashing, graph algorithms (BFS, DFS, topological sort, SCC, Bellman-Ford), dynamic programming (edit distance, game problems), state space search (A*, heuristics), metaheuristics & CSP, expert systems & numerical optimization, and machine learning (Naive Bayes, logistic regression, decision trees).

### Source PDFs

| File | Content |
|---|---|
| `AKIDS1_Exercises_WueNLP.pdf` | Exercise 3: Heap & Hashing |
| `AKIDS1_Exercises_WueNLP-1.pdf` | Exercise 5: Graph Algorithms (BFS, DFS, Topological Sort, SCC, Bellman-Ford) |
| `AKIDS1_Exercises_WueNLP-2.pdf` | Exercise 6: Dynamic Programming (Levenshtein, two-player game) |
| `AKIDS1_Exercises_WueNLP-3.pdf` | Exercise 7: State Space Search (A*, heuristics, decantation problem) |
| `AKIDS1_Exercises_WueNLP-4.pdf` | Exercise 9: Metaheuristics & Constraint Satisfaction Problems |
| `AKIDS1_Exercises_WueNLP-5.pdf` | Exercise 10: Expert Systems & Numerical Optimization |
| `AKIDS1_Exercises_WueNLP-6.pdf` | Exercise 11: Machine Learning (Naive Bayes, logistic regression, decision trees) |
| `AKIDS1_Probeklausur.pdf` | Mock Exam (multiple-choice + open problems covering all topics) |

---

## Dataset Format

All three datasets share the same JSON structure:

```json
[
  {
    "query": "...",
    "relevant_pages": [
      { "pdf_name": "...", "page_num": 1 },
      { "pdf_name": "...", "page_num": 2 }
    ]
  }
]
```

Each entry contains a natural language query and one or more ground-truth pages. Some queries have multiple relevant pages when the answer spans pages or the same topic appears in more than one document.

---

## Dataset Descriptions

### Easy Dataset (`test_easy.json`) — 40 queries

**Purpose:** Baseline. Every model that handles multilingual input correctly should pass this dataset with high scores.

**Design principles:**
- Queries use the **exact or near-exact wording** from the PDF text (e.g., task headings, problem statements).
- **Multilingual:** approximately 50% English and 50% German. The PDFs are written in English, so German queries test whether models can match a German question to English page content — directly assessing multilingual retrieval capacity.
- **Text-only:** no visual interpretation required; answers are fully present in the extracted text.
- **Broad coverage:** queries are distributed across all 8 source documents and all major topics.

**Summary of queries:**
- 4 queries on Heap & Hashing (min/max heap size, max-heap validity, hash table insertion, problematic hash functions)
- 7 queries on Graph Algorithms (BFS runtime, BFS tree ordering, DFS counterexample, SCC changes, topological sort, Bellman-Ford)
- 4 queries on Dynamic Programming (memoization in merge sort, Levenshtein distance, two-player game DP)
- 5 queries on State Space Search (two-friends problem formulation, A* execution, heuristic admissibility, decantation problem)
- 5 queries on Metaheuristics & CSP (knapsack definition, simulated annealing, genetic algorithms, map coloring, CSP heuristic)
- 4 queries on Expert Systems & Optimization (symbolism vs. connectionism, Newton's method, gradient descent)
- 6 queries on Machine Learning (ML paradigms, underfitting/overfitting, Naive Bayes, logistic regression, cross-entropy loss, decision trees)
- 5 queries on the Mock Exam (merge sort pseudocode, hash collisions, binary tree heap property, A* map search, consistent heuristic)

---

### Medium Dataset (`test_medium.json`) — 28 queries

**Purpose:** Tests **semantic retrieval ability**. Queries are rewritten — they describe the same exercises but use different vocabulary, focus on specific sub-questions, or ask from a conceptual angle not present verbatim in the text. Models must understand meaning, not just match surface tokens.

**Design principles:**
- No query is a verbatim copy of the PDF text.
- Several queries describe a concept without naming it explicitly (e.g., "temperature-schedule-based and population-based metaheuristics" instead of "simulated annealing and genetic algorithms").
- Some queries target topics where the answer is **not explicitly stated** in the PDFs but the relevant page still contains the closest matching content — testing generalization.
- Multi-page answers are included where a problem spans two pages.
- All queries are in English.

**Summary of queries:**
- 4 queries on Graph Algorithms (SCC changes, DFS descendant counterexample, simple-path counting algorithm, Bellman-Ford trace)
- 3 queries on Dynamic Programming (Levenshtein implementation, sub-problem costs, two-player game recurrence)
- 2 queries on State Space Search (A* step-by-step trace, heuristic admissibility proofs)
- 4 queries on Metaheuristics & CSP (escaping local optima, knight placement CSP, state-space vs. optimization, state-space vs. CSP)
- 2 queries on Expert Systems & Optimization (symbolism/connectionism without naming them, Newton's method)
- 2 queries on Heap & Hashing (runtime analysis of frequency-finding functions, problematic hash function analysis)
- 3 queries on Machine Learning (supervised/unsupervised/RL, cross-entropy loss, ID3 decision tree construction)
- 8 queries on the Mock Exam (8-puzzle heuristic dominance, information gain for credit approval, genetic algorithm crossover, gradient descent step, Dijkstra trace, consistent heuristic definition, hash collision maximum, binary tree heap property)

---

### Hard Dataset (`test_hard.json`) — 12 queries

**Purpose:** Tests **visual retrieval ability**. These queries target pages where the key content is a diagram, graph, or figure that is not fully recoverable from extracted text alone. Text-only models are expected to struggle here, while multimodal models (ColPali) should excel.

**Design principles:**
- Every query requires reading a **visual element** (a drawn graph, a plotted function, a game tree, a map, a binary tree) that is not fully recoverable from extracted text alone.
- Queries are phrased as natural descriptions of what is being searched for — not as questions to answer about the visual.
- Several queries are deliberately designed to **disambiguate visually similar content** across documents:
  - The small A* graph (WueNLP-3 p.3) vs. the larger Dijkstra graph (Probeklausur p.6)
  - The valid max-heap tree (WueNLP p.1) vs. the binary tree that is neither min- nor max-heap (Probeklausur p.3)
  - The page containing the "Topological Sort" section header (WueNLP-1 p.2) vs. the page with the actual drawn graph (WueNLP-1 p.3)
  - The gradient descent exercise with a function plot (WueNLP-5 p.2) vs. the one without a plot (Probeklausur p.5)
- The game tree query (Probeklausur p.4) references leaf node colors — a purely visual attribute absent from extracted text.

**Summary of queries:**
- Decision tree diagram for PlayTennis classification (WueNLP-6 p.6)
- Undirected constraint graph for graph coloring CSP (WueNLP-4 p.3)
- Binary tree figure to assess heap/BST properties — exam (Probeklausur p.3)
- State space search map with goal city Z (Probeklausur p.6)
- Game tree with dual-color leaf heuristics (Probeklausur p.4)
- Directed graph for topological sort with per-vertex timestamps (WueNLP-1 p.3)
- Directed weighted graph with negative edge weights — Bellman-Ford (WueNLP-1 p.5)
- Small undirected weighted graph for A* / greedy best-first search (WueNLP-3 p.3)
- Mathematical function plotted as curve — gradient descent minimization (WueNLP-5 p.2)
- Binary tree with parent ≥ children property — array representation and root deletion (WueNLP p.1)
- Binary tree satisfying neither max-heap nor min-heap property (Probeklausur p.3)
- Directed weighted graph with source node S — Dijkstra (Probeklausur p.6)

---

## Dataset Statistics

| Dataset | Queries | Languages | Relevant pages (avg) | Primary challenge |
|---|---|---|---|---|
| Easy | 40 | EN + DE (~50/50) | 1.1 | Multilingual surface matching |
| Medium | 28 | EN | 1.4 | Semantic understanding, paraphrase matching |
| Hard | 12 | EN | 1.0 | Visual interpretation, content disambiguation |
| **Total** | **80** | | | |

---

---

## Full Dataset Contents

---

### `test_easy.json`

```json
[
  {
    "query": "What are the minimum and maximum numbers of elements in a heap of height h?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Explain briefly why the array with values [23; 17; 14; 6; 13; 10; 1; 5; 7; 12] is (is not) a max-heap.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Insert integer keys A = [67, 13, 49, 24, 40, 33, 58] in order into a hash table of size 9 using the hash function h(k) = (11k + 4) mod 9. Collisions should be resolved via chaining.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Explain why the use of the functions f1(x) = digit sum of x and f2(x) = floor(x/m) mod m as hashing functions for a hash table of size m (where m is prime) is problematic.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "What is the running time of BFS if we represent its input graph by an adjacency matrix and modify the algorithm to handle this form of input?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Does the BFS tree depend on the ordering of the adjacency lists? Explain by giving an example.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Give a counterexample to the conjecture that if a directed graph G contains a path from u to v, and if u.vt < v.vt in a depth-first search, then v is a descendant of u in the depth-first tree.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "How can the number of strongly connected components of a graph change (increase, decrease or stay the same) if a new edge is added?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Would it be beneficial if we use top-down dynamic programming with memoization in merge-sort? Explain briefly why or why not.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "We want to compute the Levenshtein edit distance between Frodo and Gondor. What is the minimum edit distance between Frodo and Gondor?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Suppose two friends live in different cities on a map. Formulate this problem by giving (a) initial state, (b) goal test, (c) successor function, and (d) cost function.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Apply the A* algorithm to the graph with nodes s, t, y, z, x and heuristics h(s) = 9, h(t) = 1, h(y) = 4, h(z) = 13, h(x) = 0 to find the shortest path and total cost from s to x.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 3 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Define the 0-1 knapsack problem as a discrete constrained optimization problem.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "How does simulated annealing escape local optima?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "How many solutions does the map coloring problem from lecture 18 have? How many if only two colors are allowed?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Explain the terms symbolism and connectionism. What are the differences?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Minimize the function f(x) = 3x³ + 6x² + x − 3 using Newton's method. Your initial parameter value is set to x(0) = 1. Computing the first four iterations is sufficient.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Describe the three machine learning paradigms and explain their differences.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 1 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Given the training examples, compute the following probabilities without and with Laplace smoothing for Naive Bayes: P(Yes), P(No), P(Macao|Yes), P(Tokyo|Yes), P(Shanghai|Yes).",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "P2: Sorting — Write the pseudocode of merge sort.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "Was sind die minimale und maximale Anzahl von Elementen in einem Heap der Höhe h?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Fügen Sie die ganzzahligen Schlüssel A = [67, 13, 49, 24, 40, 33, 58] der Reihe nach in eine Hashtabelle der Größe 9 ein, mithilfe der Hashfunktion h(k) = (11k + 4) mod 9. Kollisionen sollen durch Verkettung gelöst werden.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Wie lautet die Laufzeit von BFS, wenn der Eingabegraph durch eine Adjazenzmatrix dargestellt wird und der Algorithmus entsprechend angepasst wird?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Hängt der BFS-Baum von der Reihenfolge der Adjazenzlisten ab? Erläutern Sie dies anhand eines Beispiels.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Geben Sie ein Gegenbeispiel für die Vermutung, dass v ein Nachkomme von u im Tiefensuchbaum ist, wenn u.vt < v.vt gilt und ein gerichteter Pfad von u nach v existiert.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Zeigen Sie die Reihenfolge der Knoten, die durch die topologische Sortierung erzeugt wird, wenn sie auf dem gegebenen Graphen ausgeführt wird. Geben Sie Start- und Endzeiten für jeden Knoten an.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 2 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Finden Sie den kürzesten Pfad von Knoten e nach Knoten h mithilfe des Bellman-Ford-Algorithmus auf dem gegebenen Graphen.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "Wir möchten die Levenshtein-Editierdistanz zwischen Frodo und Gondor berechnen. Was sind die Kosten für Einfügung, Löschung und Ersetzung beim Teilproblem G und Frod?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Entwerfen Sie einen dynamischen Programmieralgorithmus für das Zwei-Spieler-Spiel, bei dem Spieler abwechselnd Objekte vom Anfang oder Ende einer Reihe nehmen, um den maximalen Wert für den ersten Spieler zu bestimmen.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 2 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Angenommen, zwei Freunde leben in verschiedenen Städten auf einer Karte. Formulieren Sie das Problem mit (a) Anfangszustand, (b) Zieltest, (c) Nachfolgerfunktion und (d) Kostenfunktion.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Welche der Heuristikfunktionen D(i,j), 2×D(i,j) und D(i,j)/2 sind für das Zwei-Freunde-Problem zulässig (optimistisch)? Beweisen Sie dies oder geben Sie ein Gegenbeispiel.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 1 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Sie haben ein 8-Liter-Glas voll Wasser und zwei leere Gläser mit 5- und 3-Liter-Fassungsvermögen. Formulieren Sie das Umfüllproblem mit Anfangszustand, Zieltest und Nachfolgerfunktion.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Wie unterscheidet sich die Zustandsraumsuche von diskreten Optimierungsproblemen mit Einschränkungen hinsichtlich Ausgangspunkt, Übergängen und Zielsetzung?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Wie entkommt der genetische Algorithmus lokalen Optima?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Erklären Sie, warum die Wahl der am stärksten eingeschränkten Variable, aber des am wenigsten einschränkenden Wertes als gute Heuristik für Constraint-Satisfaction-Probleme gilt.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Erklären Sie die Begriffe Symbolismus und Konnektionismus. Was sind die Unterschiede?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Minimieren Sie die Funktion f(x) = 3x³ + 6x² + x − 3 mit dem Gradientenabstiegsverfahren mit Lernrate η = 0,1, ausgehend von x(0) = 1. Die ersten vier Iterationen sind ausreichend.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Beschreiben Sie die drei Paradigmen des maschinellen Lernens (überwachtes, unüberwachtes und bestärkendes Lernen) und erklären Sie deren Unterschiede.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 1 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Was sind Unteranpassung (Underfitting) und Überanpassung (Overfitting) und wie kann man sie mithilfe von Lernkurven erkennen?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Berechnen Sie die binäre Kreuzentropie-Verlustfunktion für die zwei Sätze mit dem gegebenen Parametervektor w und den wahren Labels y1 = 0 und y2 = 1.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 4 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "Schreiben Sie den Pseudocode von Merge Sort.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 5 }
    ]
  }
]
```

---

### `test_medium.json`

```json
[
  {
    "query": "If a new directed edge is introduced between two existing vertices in a graph, explain how the number of strongly connected components could increase, decrease, or remain unchanged. Provide an example for each possible outcome.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Construct a directed graph to refute the claim that in a DFS, if there is a path from u to v and u is discovered before v, then v must appear as a descendant of u in the DFS forest.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Design an efficient algorithm that counts all simple paths between two given vertices in a directed acyclic graph. Describe the key idea and state the time complexity of your approach.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 3 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Trace the execution of the Bellman-Ford algorithm on the weighted directed graph with vertices a–h. Fill in the distance table for each relaxation round and report the shortest path from e to h.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 5 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 6 }
    ]
  },
  {
    "query": "Write an implementation of the Levenshtein edit distance algorithm using dynamic programming with memoization.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "In computing the edit distance between 'Frodo' and 'Gondor', what are the individual costs of insertion, deletion, and substitution at the sub-problem comparing the prefix 'G' to the prefix 'Frod'?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "For a two-player sequential game where players take turns removing an item from either end of a sequence of n objects, formulate a dynamic programming recurrence relation for the maximum value the first player can collect, and specify the base cases.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 2 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-2.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Trace the A* search algorithm step by step on the graph with nodes s, y, t, z, x. Show how the open list and visited set evolve in each iteration until the goal state x is reached.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 3 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "For the two-friends map problem, which of the straight-line distance heuristics h(i,j) = D(i,j), h(i,j) = 2·D(i,j), or h(i,j) = D(i,j)/2 are admissible? Either prove admissibility or provide a counterexample.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 1 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "What internal mechanisms do temperature-schedule-based and population-based metaheuristic algorithms use to avoid getting trapped in locally optimal solutions?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Formulate the problem of placing k knights on an n×n chessboard such that no two knights attack each other as a constraint satisfaction problem. Define the variables, domains, and all relevant constraints.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "In what ways does goal-directed search for an optimal path differ from finding any feasible assignment in a problem where all valid solutions are considered equally good?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Compare state space search problems and constraint satisfaction problems in terms of the type of problem being solved, how states are represented, and how transitions between states are defined.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "What is the fundamental difference between AI approaches that encode expert knowledge in explicit logical rules versus those that adjust numerical parameters by learning from labeled training examples?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "Apply Newton's method to find a local minimum of a cubic polynomial, computing the first four iteration steps from the given initial value x(0) = 1. What happens if you start from x(0) = −2 instead?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "For both Python implementations that find the most frequently occurring integer in an array of n positive integers with maximum value k, analyze the worst-case and expected running times in Landau notation.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 3 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Analyze the two hash function proposals for integer keys in a prime-size table: the digit-sum function and the floor-based modular function. Why does each lead to poor key distribution or excessive collisions?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Explain the differences between supervised learning, unsupervised learning, and reinforcement learning with respect to the type of data used, what is learned, and where the supervision signal comes from.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 1 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "Calculate the binary cross-entropy loss for the sentences 'Daenerys's dragon spit fire' and 'Frodo carried the ring forged in fire', given the weight vector w and true labels y1 = 0 and y2 = 1.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 4 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "Use the ID3 algorithm to construct a decision tree for predicting PlayTennis from the Outlook, Temperature, Humidity, and Wind features. Show the information gain calculations to justify each split.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 5 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 6 }
    ]
  },
  {
    "query": "In the 8-puzzle problem solved with A*, which of the three heuristics — counting misplaced tiles, summing Manhattan distances, or always predicting 3 remaining moves — are admissible, and which dominates the others?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Calculate the entropy of the credit approval label and determine which feature (Gender, Age, or Income) yields the highest information gain for use as the root node of a decision tree.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 7 }
    ]
  },
  {
    "query": "Apply the partially mapped crossover operator to the chromosomes [1 2 | 3 4 | 5 6] and [3 5 | 4 6 | 2 1] in a genetic algorithm solving a 6-city traveling salesman problem.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Starting from x(0) = (0, 1) with step size η = 1/6, perform one iteration of gradient descent to minimize f(x1, x2) = 3x1² − 2x2³ + x1·x2 and determine the resulting point x(1).",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "Trace Dijkstra's shortest path algorithm on the given graph starting from node s. In each iteration, indicate which nodes have their final shortest distance determined.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 6 }
    ]
  },
  {
    "query": "Define a consistent heuristic. Is the heuristic used in the A* map problem (finding the path from M to Z) consistent? Justify your answer.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 7 }
    ]
  },
  {
    "query": "Using a hash table with m buckets and hash function h(key) = key % m, what is the maximum number of distinct keys that can be stored without any collision occurring?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 2 },
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Examine the binary tree given in the exam and determine whether it satisfies the max-heap property, the min-heap property, or the binary search tree property. Explain your reasoning.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 3 }
    ]
  }
]
```

---

### `test_hard.json`

```json
[
  {
    "query": "What is the structure of the fully developed decision tree for predicting PlayTennis? Which attribute is at the root, and what are the predictions at each leaf?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 6 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-6.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "In the CSP graph coloring exercise with vertices T, U, V, W, X, Y, Z, what edges does the constraint graph contain? Which vertices are adjacent to each other?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-4.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "The exam contains a binary tree with 7 nodes. Does this tree satisfy the max-heap property? What is the array representation of this tree?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Find the map used for the A* state space search in the exam. Which nodes and road connections does it contain, given that the goal is to travel from M to Z?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 6 }
    ]
  },
  {
    "query": "In the game tree shown in the exam, MAX uses blue heuristic scores and MIN uses red heuristic scores at the leaf nodes. Starting from the root with MAX to move and each player searching two moves ahead, what is the final utility for MAX?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 4 }
    ]
  },
  {
    "query": "Show the directed graph used for topological sorting with vertices m, n, o, p, q, r, s, t, u, v, w, x, y, z, and list the vertices in descending order of finish time.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Find the directed weighted graph used in the Bellman-Ford shortest path exercise. What are the edge weights, and which edges have negative weights?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-1.pdf", "page_num": 5 }
    ]
  },
  {
    "query": "What is the structure of the small undirected weighted graph with exactly five nodes used for the A* and Greedy Best-First Search exercises? List all edges and their weights.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-3.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "A function is plotted as a graph in the exercise sheet. Using gradient descent with learning rate η = 0.1 and initial value x(0) = 1, minimize this function and trace the first four steps along the curve.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 2 }
    ]
  },
  {
    "query": "The exercise sheet shows a binary tree where every node's stored key is greater than or equal to the keys of its children. State the array representation of this tree before and after deleting the root.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP.pdf", "page_num": 1 }
    ]
  },
  {
    "query": "A binary tree with 7 nodes is shown in the exam. Identify a specific node whose key violates both the max-heap and min-heap property relative to its parent or children.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 3 }
    ]
  },
  {
    "query": "Find the directed weighted graph shown in the exam for the Dijkstra algorithm exercise. What are the nodes and edge weights, with the source node being S?",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Probeklausur.pdf", "page_num": 6 }
    ]
  },
  {
    "query": "Fill out the backward chaining conflict-resolution table for the fruit expert system with the following observations: fruit type is tree, shape is circular, diameter less than 10cm, color is green, number of seeds greater than 1. Conflict resolution is done by taking the rule with the larger number.",
    "relevant_pages": [
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 1 },
      { "pdf_name": "AKIDS1_Exercises_WueNLP-5.pdf", "page_num": 2 }
    ]
  }
]
```
