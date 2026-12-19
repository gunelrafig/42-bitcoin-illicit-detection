# Defence script (English): "Does the Network Matter?"

Team 42: Afandiyeva, Zhala · Burziyeva, Nazrin · Garayzada, Gunel · Gorchuyeva, Kheyransa
Talk: 15 minutes, 4 speakers. Then 10 minutes of individual questions.
Slides: `presentation/presentation.pdf` (17 slides plus 2 backup slides).

| Speaker | Slides | Topic | Time |
|---|---|---|---|
| Gunel | 1–4 | Motivation, data, imbalance, protocol | 3:30 |
| Kheyransa | 5–8 | Features, models, main result, edge study | 3:45 |
| Zhala | 9–12 | Graph columns in RF, train/val/test, overfitting, calibration | 3:45 |
| Nazrin | 13–17 | Step 43, drift, retraining, discussion, where it can be used, conclusion | 3:50 |

Rule for every speaker: when you say a number, also say **which model, which features, which edges and which
split** it belongs to. Every number in this script is in the slides, the report or `study/tables/`.

---

## Gunel (slides 1–4, 3:30)

**Slide 1: Title (0:20)**
Good morning. We are Team 42. Our question is in the title: does the transaction network really help
to detect illicit Bitcoin transactions, once we test the way a bank would use the model, on the future?

**Slide 2: Motivation (0:50)**
Anti-money-laundering analysts cannot check every transaction, so a model must put the right cases at the top of
their list. The picture shows why people expect the graph to help. Training step 29 has 4,275 transactions, 329
of them illicit. 224 payments go from one illicit transaction to another, and following them, 183 illicit
transactions form one chain: each pays the next. That chain is on the left. On the right are the same 183 after
we shuffle the edges: each keeps its number of edges, but the partners are random. Only 16 illicit-to-illicit
payments are left, and the longest piece is 3 transactions. Over all training steps it is 634 such payments
against 102. So illicit money travels together, and a graph neural network should win. Our question is whether
it does on later weeks. The answer matters for bank and crypto-exchange compliance teams, the central bank and
supervisors, and financial intelligence analysts.

**Slide 3: Data (1:00)**
We use the Elliptic data set from Weber and colleagues, 2019. It has 203,769 transactions and 234,355 money-flow
edges in 49 time steps of about two weeks each. No edge crosses a time step, and edges carry no features.
Only 23 % of transactions are labelled: 4,545 illicit and 42,019 licit. The other 157,205 are unknown. We keep
unknown nodes in the graph because they pass messages, but they add nothing to the loss.
The imbalance is strong: illicit is 9.8 % of labelled transactions and 2.2 % of all. It also moves a lot over
time: from 0.3 % of labelled in step 46 to 36 % in step 13. The dotted line is step 43, the dark-market shutdown.
The data licence is CC BY-NC-ND, so the data is not in our repository.

**Slide 4: Protocol (1:05)**
We split by time: train on steps 1 to 29, validate on 30 to 34, test on 35 to 49. The table shows the counts.
Look at the last row: after the shutdown there are only 169 illicit test cases, 2.5 % of the labelled ones.
The models are inductive: they train on the training subgraph only. Because illicit is rare, the loss counts one
illicit case 8.2 times a licit one. The decision threshold is chosen once, on validation, to maximise illicit F1,
and then used unchanged on test. Every number is the mean of three seeds: 42, 43 and 44. Every choice
(training recipe, edge view, feature set) was made on validation. Test was scored once, at the end.
We report illicit precision, recall and F1, PR-AUC, precision in the top 100, where random ranking gives 0.065,
and the Brier score and calibration error. Kheyransa will now explain the features and models.

---

## Kheyransa (slides 5–8, 3:45)

**Slide 5: Features (1:10)**
Each transaction has 93 local features: its own amounts, fees, input and output counts, anonymised. The raw file
has 94; we removed the time step, because test steps are never seen in training, so the time step would only
act as an ID. The data set also gives 72 aggregate features: the maximum, minimum, mean and standard deviation of
the one-hop neighbours. Local plus aggregates is what we call "all", 165 columns.
We did not delete the aggregates. We ran every model with and without them. The reason: the aggregates are
already a hand-made one-hop graph summary. If a GNN only helps when they are missing, it is just re-learning them.
We also built three kinds of graph columns: 5 structure columns such as degree and PageRank; 372 "chain"
columns, the mean local features of payers, payees, payers' payers and payees' payees, so two hops; and a
64-number GNN embedding.

**Slide 6: Models and edge views (1:00)**
Logistic regression is the linear floor. Random forest is the strongest published baseline on this data.
The MLP is exactly a GNN without edges, so it is our fair no-graph control. GCN, GraphSAGE and GAT are three
standard ways to mix neighbour information. All neural models have two layers, so they see two hops, with
64 hidden units. The hybrid is a random forest on the features plus the GNN embedding, as in Weber's paper.
On the right are six edge views. Two are controls: no edges, and shuffled edges, where we keep every node's
degree but connect it to random partners in the same time step. The other four use the real graph, undirected
or with a direction. Recipe and edge view were chosen on validation PR-AUC. In total we ran 885 runs.

**Slide 7: Main result (1:00)**
This is the test result, steps 35 to 49, with 1,083 illicit cases. The answer to the first question is clear:
no GNN beats the random forest. The best GNN, GAT with local features and reversed edges, reaches illicit F1
0.610, with a large spread between seeds. The random forest on local features reaches 0.762, and its top 100 are
all illicit. The reason is in the precision column: GNNs catch a similar share of illicit cases, recall 0.54 to
0.73, but their precision is only 0.39 to 0.56. They raise far more false alarms. The best rows are the random
forest with graph columns, about 0.79. Zhala will look at whether that gain is real.

**Slide 8: Edge study (0:50)**
Inside the GNNs, does the graph help? Each bar is the mean of six model-feature pairs. Shuffled edges score
below real edges and below no edges in all six pairs. So the models do use the edges, and wrong edges hurt.
But real undirected edges, 0.509, are below no edges, 0.544. The best real view per pair beats no edges in five
of six, but the view we chose on validation beats no edges on test in only two of six. Our reading: the
structure carries a signal, but a GNN on top of these features does not beat the same network without edges.

---

## Zhala (slides 9–12, 3:45)

**Slide 9: Graph information in a random forest (1:10)**
Here every row is the same random forest, same settings, seeds and threshold rule. Only the columns change.
First, local against all: 0.762 against 0.759. The 72 aggregates add nothing for the forest.
Chain columns raise local-feature F1 from 0.762 to 0.789, and all three seeds gain. With a shuffled graph the
same columns give 0.758, so the gain needs the real graph. The GNN embedding raises all-feature F1 from 0.759 to
0.787, but an embedding from a network trained without edges already gives 0.771, so about half of that gain is
not from edges. And when we re-ran the same configuration with the same seeds, the GPU produced slightly different
embeddings and the forest scored only 0.764. So we do not trust the embedding gain. The chain gain is exact: the
forest and the chain columns are deterministic. The chain gain is precision: false alarms fall from 170 to 105 on average, while the caught
illicit cases stay at 772 of 1,083. Two warnings, in red: each gain appears in one feature set only, and on
validation both gains are about zero. So we could not have picked these variants in advance.

**Slide 10: Train, validation, test (0:50)**
For each model, blue is train, orange validation, grey test, all illicit F1. From train to validation most models
lose a little: the forest goes from 1.00 to 0.96, GraphSAGE from 0.996 to 0.894. Logistic regression underfits:
it is better on validation than on train. From validation to test every model loses a lot: the forest goes from
0.96 to 0.76, the GNNs to 0.49 to 0.61. So there are two problems: models overfit the training steps, and the
test steps are different data.

**Slide 11: Why overfitting (1:10)**
We see five reasons. One: many features and few positives, 165 columns and up to 606 with graph columns, but only
2,871 illicit training cases, and many columns are redundant. Two: high capacity. The forest has unlimited depth
and reaches training F1 1.000; GNNs push training loss close to zero. Three: the positives are concentrated:
half of the illicit training cases come from 6 of the 29 steps. Four: we choose recipes, views and variants on
591 illicit validation cases, so validation is optimistic. Five: validation steps are close in time to the
training steps, so they hide the shift. The curves show it: validation loss stays 3 to 42 times higher than
train loss. A depth-limited forest shrinks the gap but does not improve validation F1.

**Slide 12: Calibration (0:50)**
Can an analyst read the score as a probability? Not directly. On the diagonal a model would be perfect. Logistic
regression, the MLP and GraphSAGE give illicit scores that are much too high; part of this comes from the class
weights, by design. The forest has the best Brier score, 0.034, and ranks well, but its middle scores, around 0.4
to 0.6, are not real probabilities. So in practice an analyst should use the ranking, or the scores should be
recalibrated on recent labelled data. Nazrin will now show what happens over time.

---

## Nazrin (slides 13–17, 3:50)

**Slide 13: Two test periods (0:55)**
The test set has two different periods. Here we split the same predictions at step 43, with the same validation
threshold. Before the shutdown the random forest is strong. After it, every model fails. Recall falls for every
model; the patterns the models learned no longer appear. These numbers come from a re-run of the frozen models; GPU
graph models differ slightly, so those rows are marked.
Look at the random forest on local features: before the shutdown precision 0.89, recall 0.84, F1 0.87. After it,
precision 0.03, recall 0.02, F1 0.02: it finds about 3 of the 169 illicit cases. GCN finds none.

**Slide 14: Why after step 43, and retraining (1:00)**
We find three kinds of shift. Feature drift: a simple classifier can tell training transactions from steps 43 to
49 with ROC-AUC 0.990, and this holds inside each class. Label shift: the illicit share drops from 9.2 % to 2.5 %,
and there are only 169 illicit cases. And the ranking itself stops working: the forest's top 20 per step are all
illicit before step 43, and 2.6 % after, which is the random level.
Rolling retraining helps but does not solve it. To score step t we train on steps up to t minus 6, and choose
the threshold on the five steps before t. For the forest on all features, F1 after the shutdown goes from 0.029 to
0.186.

**Slide 15: Discussion (0:55)**
So, does the network matter? Evidence that it does: shuffled edges hurt every GNN setting; two-hop chain columns
help the forest in all three seeds, and the shuffled control does not; and the gain removes over a third of false
alarms. Evidence that it matters little: no GNN beats the forest; a GNN with its chosen edges beats the no-edge
version in only two of six settings; the forest gains are invisible on validation and appear in one feature set
only; and after step 43 everything fails. Our answer: the graph carries real information, but most of it is
already in the transaction features. Its added value is small, about 0.03 F1 from the chain columns, and much
smaller than the effect of time. How often the model is retrained matters more than whether it is a GNN.

**Slide 16: Where it can be used, and limits (0:40)**
What can institutions take from this? Bank and crypto-exchange compliance teams can use such a model to rank
alerts for analysts, not to block payments automatically: the forest's 100 highest-scored test transactions were
all illicit. Cheap neighbour columns cut false alarms by 38 %. For the central bank and supervisors the lesson is
drift: a model validated once failed after one market change, so they should require monitoring and regular
retraining. The limits: one Bitcoin data set with anonymised features, only 169 illicit cases after the shutdown,
three seeds, and one early test scoring that we disclose. Bank data would need its own test.

**Slide 17: Conclusion (0:20)**
To conclude: the random forest beats every GNN; the graph carries a small signal that helps mainly by cutting false
alarms; and temporal shift dominates everything. All results come from 885 tracked runs, with every choice made
on validation. Thank you, we are happy to take questions.

---

## Questions and answers

Every member must be able to answer any question. Suggested first answerer in brackets.
Answer short: the fact first, then the reason, then the limit.

### Data and protocol

**Q1. Why a temporal split and not a random split? [Gunel]**
A bank trains on the past and scores the future. A random split would put transactions from the same two-week
step in both train and test, and neighbours share patterns, so scores would be too high. Weber et al. also use
a temporal split (train 1–34, test 35–49).

**Q2. Why train 1–29, validation 30–34, test 35–49? [Gunel]**
Test 35–49 is the standard Elliptic test range, so results are comparable with the literature. We needed a
validation block for early stopping and thresholds that is later than training and earlier than test, so we
took the last 5 training steps.

**Q3. You have 77 % unknown labels. What did you do with them? [Gunel]**
They stay in the graph as nodes and edges, so GNNs can pass messages through them, but they have no loss and are
never scored. Precision@k ranks labelled test nodes only, because unknown ones have no ground truth.

**Q4. How did you handle class imbalance? Did you try oversampling or SMOTE? [Gunel]**
Class-weighted loss for neural models (illicit weight 4.594, licit 0.561) and `class_weight="balanced"` for LR and
RF. We did not try SMOTE: synthetic nodes have no edges, so it does not fit a graph model, and weighting has the
same effect on the loss. We also choose the threshold on validation instead of using 0.5.

**Q5. Why is the threshold chosen on validation? Is that not tuning? [Gunel]**
It is tuning, and it must be done somewhere. We do it on validation and apply the same rule to every model, then
use the value unchanged on test. Choosing it on test would be leakage.

**Q6. Did you ever look at the test set before choosing your models? [Nazrin]**
Yes, once, and we disclose it. On 13 December, job 135 on the server scored test with fixed default settings,
before this study was designed. The study then chose every recipe, edge view and feature variant on validation,
and froze those choices in a Git commit (29f92ad) before the final test phase (dab6080). We cannot prove the early
look influenced nothing, so we state it in the report.

**Q7. How many runs, and on what hardware? [Gunel]**
885 runs: recipe 120, edge views 114, feature variants 144, final 282, rolling 225. 3.34 GPU-hours on one RTX 4060
laptop GPU. Every run folder has config.json, metrics.json and per_timestep.csv.

### Features

**Q8. Why 93 local features and not 94? [Kheyransa]**
The 94th column is the time step. Test steps (35–49) never appear in training, so the time step cannot generalise;
it would only let a model memorise steps.

**Q9. Why did you drop the aggregate features? [Kheyransa]**
We did not drop them. Every model runs twice: local (93) and all (165). The point is to test whether a GNN only
helps because it re-learns what the 72 aggregates already give. For the forest, local and all score the same
(0.762 vs 0.759).

**Q10. What does "chain" mean, and how many hops? [Kheyransa]**
For each transaction we average the 93 local features of its payers, of its payees, of the payers' payers and of
the payees' payees. That gives 4 × 93 = 372 columns, covering two hops in each direction.

**Q11. How do you avoid leakage in the GNN embedding for the hybrid? [Kheyransa]**
Training nodes get out-of-fold embeddings: the training steps are split into 5 contiguous blocks, and each block
is embedded by a GNN trained on the other four. Validation and test nodes are embedded by a GNN trained on all
training steps. The forest is then trained on [features ; embedding].

**Q12. Can that many features cause problems? [Zhala]**
Yes. With 606 columns and 2,871 illicit training cases, models can fit noise. Many columns are redundant: the
aggregates summarise local features, and chain columns summarise neighbours. For logistic regression it shows
directly: chain columns raise logistic regression's validation F1 from 0.701 to 0.811 but lower its test F1 from
0.387 to 0.292. The forest is more robust because each tree samples features.

### Models

**Q13. Why these models? Why not a temporal GNN like EvolveGCN? [Kheyransa]**
LR is the floor, RF the strongest known baseline, the MLP is the exact no-graph control for the GNNs, and GCN,
GraphSAGE and GAT are three standard ways to aggregate neighbours. Temporal GNNs are future work. Note also that
no edges cross time steps in Elliptic, so a temporal GNN cannot use edges over time here; it can only evolve its
weights.

**Q14. Why do static models make sense for data that changes over time? [Nazrin]**
Within one step the graph is static, and a model is retrained from time to time in practice. We use the static
models as the base and then test the time effect directly: the step-43 analysis and rolling retraining.

**Q15. Why only two GNN layers? [Kheyransa]**
Two layers means two hops, which matches the chain columns and is the usual depth for these models. Deeper GNNs
tend to over-smooth. We did not test more layers; that is a limitation.

**Q16. Why is the random forest not depth-limited? Is it not overfitting? [Zhala]**
It does fit training perfectly (F1 1.000). We checked depth limits on validation: depth 12 and leaf size 5 shrinks
the train–validation gap from 0.028 to 0.016, but validation F1 stays the same (0.970–0.973 vs 0.971). So depth
limits did not improve the score we select on, and we kept the standard setting used by Weber et al.

**Q17. Did you tune hyperparameters fairly for all models? [Kheyransa]**
Neural models: 5 recipes each (learning rate, weight decay, longer training) chosen on validation PR-AUC. RF and
LR: standard settings, plus the regularisation check. GNNs got more tuning than RF, and they still lose, so the
conclusion is not caused by under-tuning the GNNs.

### Results

**Q18. Are the differences statistically significant? [Zhala]**
With three seeds we do not claim significance tests. We report mean, standard deviation and every seed. The RF
versus GNN gap (0.762 vs 0.610) is many times the seed spread. The +0.03 RF gains are about two standard
deviations and appear in one feature set only, so we call them small and uncertain. The embedding gain also
did not survive a same-seed re-run.

**Q19. Is comparing "RF" with "RF + GNN embedding" fair? [Zhala]**
Yes in setup: same forest, settings, seeds and threshold rule; only the columns differ. We also add controls with
the same number of columns: embedding from a network without edges (0.771) and chain columns from a shuffled
graph (0.758). The limits: the gain is invisible on validation, appears in one feature set only, and half of the
embedding gain needs no edges. Also, a re-run of RF + embedding with the same seeds gave 0.764 instead of 0.787,
because the embedding GNN is not bit-reproducible on GPU. So we only stand behind the chain gain, which is exact.

**Q20. GraphSAGE reaches 0.996 on train and 0.894 on validation. Is that overfitting? [Zhala]**
Yes, partly. Training loss goes near zero while validation loss stays 3 to 42 times higher. But validation F1 stays
high, and the larger drop is from validation to test (to 0.568), which is shift, not only memorising.

**Q21. Why is MLP local P@100 = 0? [Zhala]**
In all three seeds the 100 highest MLP scores (local features) are licit. The model ranks some licit transactions
above every illicit one. Its F1 (0.540) is computed at the validation threshold, which looks at a much larger set
of predictions, so F1 and P@100 can disagree.

**Q22. Why does GCN do badly with real undirected edges on local features (0.359)? [Kheyransa]**
GCN averages neighbours with fixed normalised weights, so a node's own features are diluted by its neighbours.
GraphSAGE keeps the node's own features separate, and GAT learns the weights. GCN was also the least stable model
across training curves.

**Q23. Your results are lower than the 0.796 in Weber et al. Why? [Nazrin]**
Weber et al. train on steps 1–34; we train on 1–29 and keep 30–34 for validation and thresholds. Their random
forest uses all features; we also use the validation-chosen threshold instead of 0.5, and report means over three
seeds. Our RF numbers (0.76–0.79) are in the same range.

### Shift

**Q24. What happened at step 43? [Nazrin]**
A large dark market was shut down, as noted by Weber et al. After it, illicit transactions look different. Every
model fails after step 43, also in Weber et al.

**Q25. How do you know it is drift and not just few cases? [Nazrin]**
Both. Few cases: only 169 illicit in steps 43–49. Drift: a classifier tells training transactions from those
steps with ROC-AUC 0.990, and illicit vs illicit gives 0.996, so illicit cases themselves changed. And the RF
ranking drops to random (P@20 0.026 vs a random 0.025).

**Q26. Does rolling retraining leak future labels? [Nazrin]**
No. To score step t we train on steps 1 to t−6, choose the threshold on t−5 to t−1, and score t once. A step is
never trained, early-stopped or thresholded on its own labels. It assumes labels arrive five steps late; we state
that as a limitation.

**Q27. Why are rolling results in a separate table? [Nazrin]**
Rolling uses a different protocol (more training data for later steps), so mixing it with the static result would
be an unfair comparison.

### Practice

**Q28. Would you deploy this? [Nazrin]**
Not as automatic blocking. As triage it can help: the forest's 100 highest-scored test transactions were all
illicit. But it needs drift monitoring and regular retraining; after step 43 the same model was useless.

**Q29. Why not use accuracy? [Gunel]**
About 93 % of labelled test transactions are licit, so a model that says "licit" for everything gets 93 % accuracy
and catches nothing. Illicit F1, precision, recall, PR-AUC and P@k focus on the rare class.

**Q36. Could a bank or the central bank use this tomorrow? [Nazrin]**
Not directly. We tested on Bitcoin data with anonymised features. What transfers is the method and the lessons:
rank alerts for analysts instead of blocking, add simple neighbour features, test on later time periods, and
monitor drift and retrain. A bank would have to repeat the test on its own transaction data.

**Q37. What does "largest group 183" mean? [Gunel]**
Step 29 has 4,275 transactions: 329 illicit, 845 licit, 3,101 unknown, and 4,541 payments between them. 224 of
those payments go from one illicit transaction to another. If you follow only those payments, the illicit
transactions you can reach from each other form a group. There are 24 groups; the largest has 183 members, and 81
illicit transactions have no illicit partner at all. After shuffling (same transactions, same number of payments
each, random partners) only 18 such payments remain, the largest group has 3 members, and 294 illicit
transactions have no illicit partner. Computed from the raw edge list by `scripts/slide_figures.py`; the same
picture is in `notebooks/01_eda.ipynb`.

**Q38. Are licit or unknown transactions inside the 183-chain? What are the 16 and the 3? [Gunel]**
No. The chain is built only from payments where both sides are illicit: each of the 183 receives from exactly one
earlier member and pays exactly one later member (182 payments, no branches). The blue and grey dots are licit or
unknown transactions the chain also pays; they hang off the side. After shuffling, the right picture has 16
illicit-to-illicit payments: 8 between two of the 183, and 8 from one of the 183 to another illicit transaction
of the step. The whole step has 18: the other 2 join two illicit transactions outside the chain, so they are not drawn. The longest piece is 3 transactions, the same as for the whole step.

**Q39. Why step 29? Is it a sum of steps 1-29? [Gunel]**
No, it is one time step. We chose it because it is the last training step (no validation or test data) and has
the most illicit transactions of any training step (329; next is step 13 with 291). It is the strongest example,
not a typical one: the next-largest groups are 51 (step 24) and 23 (step 20). That is why the slide also gives the
sum over all training steps, 634 illicit-to-illicit payments real against 102 shuffled. Real is higher in 21 of
29 steps; 7 steps have no such payments at all, and in one step (25) shuffled has one more (13 vs 12).

**Q40. A transaction in step 28 can pay one in step 29. Do you drop that edge? [Kheyransa]**
No, it is not in the data. Elliptic has no edge between two time steps: we checked, 0 of 234,355. Each time step
is a separate snapshot of transactions that appeared within a few hours, taken about every two weeks. This keeps
the temporal split clean (no information flows from test steps into training through the graph), but it also
means the graph only shows short-range money flows. A full blockchain graph with long-range links could give the
graph more value than we found; we list this as a limitation.

**Q30. What is the one thing you would do next? [Nazrin]**
A drift monitor that triggers retraining, with recalibration on recent labelled data, because time shift cost far
more than any model choice gained.

**Q35. Why did a re-run with the same seed give a different result? [Kheyransa]**
On a GPU, graph layers add many numbers in parallel, and the order of addition changes from run to run. Floating
point addition is not exactly associative, so tiny differences appear and grow during training. Seeds control
the randomness we choose (initial weights, dropout, sampling), not this. The forest, LR and MLP were exact.

### Trick questions

**Q31. "So GNNs are useless?"**
No. On this data set, with these features, they do not beat a random forest. The shuffled-edge result shows the
graph has signal. On data without rich hand-made features, or with label-aware features, it could be different.

**Q32. "You chose the variant that worked best on test."**
No. All variants are reported, including those that did worse (chain on all features: 0.749). The validation
selection happened before test scoring and is in commit 29f92ad. We say clearly that the RF gains were not
visible on validation.

**Q33. "Your threshold is wrong after step 43, so F1 is unfair."**
That is why we also report PR-AUC and P@k, which need no threshold. They collapse too (RF P@20 per step from 1.000
to 0.026).

**Q34. "Why should we trust numbers re-run for the period table?"**
The forest (with or without chain columns), logistic regression and the MLP reproduce the stored test F1 exactly.
GPU graph models differ because their sums are not bit-reproducible: up to 0.065 F1 for one GAT seed, and the
RF + embedding mean moved from 0.787 to 0.764. The slide says this. The script is `scripts/period_breakdown.py`
and nothing was selected with these numbers.
