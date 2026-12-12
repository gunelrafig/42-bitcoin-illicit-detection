# Method paragraphs (3-5 sentences each; fill real numbers from runs/)

**GAT.** We use a two-layer Graph Attention Network [Velickovic et al. 2018]. Layer 1 has 4 attention heads (16 channels each, concatenated to the common 64-dimensional hidden size, ReLU); layer 2 has one head and outputs two logits. Each node weights its neighbours with learned coefficients alpha_vu = softmax(LeakyReLU(a^T [W h_v || W h_u])). Edges are made undirected (prepare_edges), so a transaction attends to both the payments it spends and those spending it. Training is full-batch with class-weighted cross-entropy on labelled nodes only (unknown nodes stay in the graph but add no loss), early stopping on validation illicit-F1, seeds 42-44. The F1 threshold is selected on validation and reused unchanged on test; test is scored once, with --final-test.

**Feature ablation.** Each model is trained on the 93 local features and on all 165 (93 local + 72 neighbour aggregates). The time step is never a feature. The all-minus-local gap measures what the precomputed one-hop summaries add; comparing GAT with --edges none (no neighbours) separates real message passing from that precomputed neighbourhood information.

**Calibration.** Besides F1, PR-AUC and Precision@k we report Brier score and ECE (equal-width bins, Guo et al. 2017) and reliability diagrams from the final test run. Class-weighted training shifts scores upward, so probabilities are expected to be over-confident for the minority class; we report this as measured, and (optionally) fit a temperature on validation only, which changes calibration but not ranking.

# Defence cheat-sheet
- **Why are the 72 aggregates a "hidden GNN"?** Each summarises a node's one-hop neighbours, i.e. one fixed message-passing step done offline; RF on all features already sees neighbourhood information. So the real question is whether a GNN adds anything beyond them: compare local vs all, and real vs shuffled vs none edges.
- **Why 93 local, not 94?** Weber et al. count the time step as a local feature; we exclude it because test steps never appear in training.
- **Why undirected?** Directed message passing would let a transaction hear only from its spenders (or only its payers); undirected lets it hear from both. All models use the same prepared edges, so the comparison is fair.
- **GCN vs GraphSAGE vs GAT:** GCN averages neighbours with degree normalisation (equal weights); SAGE keeps self and neighbour parts separate (inductive); GAT learns a weight per neighbour, multi-head for stability.
- **What is calibration?** Among nodes scored 0.8, about 80% should be illicit. **ECE** = weighted mean over bins of |observed rate - mean score|. **Brier** = mean squared error of the probability.
- **Why does it matter to an analyst?** With a limited review budget (P@100) they need scores that mean what they say, e.g. to decide how deep to investigate and to compare risk across time steps.
- **Does temperature scaling change P@100?** No: it is monotone, so ranking is unchanged; only the probabilities (and the F1 threshold) change.
- **Why accuracy is useless:** ~90% of labelled nodes are licit.
- **Why test once, threshold from validation:** otherwise numbers are optimistic. A negative result ("graph does not help") is a valid result.
- **Open claim to read before defence:** the DFRWS 2026 paper's argument about aggregate-feature leakage; state it and our mitigation (temporal split, no edges across time steps).
