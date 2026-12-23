# Data card — SciFact (via BEIR / ir_datasets)

- **Source:** `beir/scifact` through `ir_datasets` 0.6.3, downloaded from the BEIR distribution
  (`public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`).
- **Content:** 5,183 scientific abstracts (id, title, abstract); 809 train claims and 300 test
  claims written against them, with relevance judgments (binary 1) linking claims to abstracts.
  Verified counts: 5,183 / 809 / 300 (see `artifacts/data/scifact/manifest.json`).
- **Citations:** Wadden et al., "Fact or Fiction: Verifying Scientific Claims" (EMNLP 2020);
  Thakur et al., "BEIR" (NeurIPS Datasets & Benchmarks 2021).
- **Terms:** use per the SciFact / BEIR terms (research use; check upstream licence before any
  redistribution). This repository does not redistribute the data or any model weights; `artifacts/`
  is git-ignored.
- **What is exported locally:** corpus, train queries, train qrels, test query *text*. Official test
  qrels are not exported by the data build; they are read only by the final evaluator.
- **Coverage limits:** biomedical claims only; abstracts, not full text; judgments are sparse (few
  positives per claim), so unjudged results may well be relevant. Scores are therefore lower bounds.
  Related claims can cite the same paper, so queries are not fully independent.
- **Split:** 688 train / 121 validation queries (seed 42, grouped; audit in `split_audit.json`).
