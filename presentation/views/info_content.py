from dataclasses import dataclass


@dataclass(frozen=True)
class PaperReference:
    citation: str
    url: str
    coverage: str


@dataclass(frozen=True)
class MetricInfo:
    identifier: str
    name: str
    formula: str
    explanation: str
    papers: tuple[PaperReference, ...]


PROJECT_TITLE = "About Project Harbor Benchmark"
PROJECT_DESCRIPTION = (
    "Project Harbor Benchmark lets a team evaluate different LLM approaches on the same dataset, "
    "in the same way. You load a JSON list of questions with their expected answers, point the "
    "app at a model endpoint (OpenAI-compatible, Anthropic or Gemini), and it asks every question, "
    "compares each answer with the expected one and gives it a score from 0 to 1. For RAG systems, the "
    "answers can also come from a RAG endpoint or an imported run file together with the retrieved "
    "contexts, which unlocks retrieval and grounding metrics."
)
PROJECT_NOTES = (
    "Scoring runs locally (the embedding model is bundled with the app) for every metric except "
    "the ones that use a judge model (LLM judge, Answer relevancy, Context relevance, Faithfulness "
    "and Instruction following), which call your model endpoint. Judge metrics leave custom temperature "
    "off by default so reasoning models do not fail; for local models (such as Ollama), turning "
    "Set temperature on with 0.0 in metric Parameters improves rating consistency. Automatic prompt "
    "optimization uses GEPA (Genetic-Pareto Reflective Prompt Evolution; Agrawal et al., ICLR 2026, "
    "arXiv:2507.19457) over a train/validation split of your dataset. Retrieval metrics need "
    "relevant_context_ids or relevant_passages on every question of the dataset. Cloud providers need "
    "a connection. Changing the metric after a run re-scores the stored answers without calling the "
    "model again."
)
METRICS_TITLE = "Metrics and reference works"
METRICS_INTRO = (
    "The works cited under each metric define or study that metric itself; papers that merely "
    "use it are left out. Every metric is configurable: the defaults reproduce the classic "
    "definition, and the parameters listed in each card can be changed from the main window."
)
PARAMETERS_CAPTION = "Parameters"
PAPERS_CAPTION = "Reference works"

METRIC_INFOS = (
    MetricInfo(
        identifier='embedding',
        name='Embedding similarity',
        formula='score = clip(sim(E(expected), E(answer)))  or  (sim + 1) / 2',
        explanation=(
            'Both texts are encoded by a multilingual sentence encoder and compared with the chosen similarity: cosine, dot product, angular, Euclidean or Manhattan (the last two as 1 / (1 + distance)). Cosine and dot product can be negative, so they are clipped to 0 or rescaled to 0-1. Defaults (cosine, clip) give the classic clipped cosine similarity. An empty answer scores 0.'
        ),
        papers=(
            PaperReference(
                'Reimers & Gurevych (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP.',
                'https://aclanthology.org/D19-1410/',
                'Defines the sentence embeddings compared with cosine similarity.',
            ),
            PaperReference(
                "Steck, Ekanadham & Kallus (2024). Is Cosine-Similarity of Embeddings Really About Similarity? WWW '24 Companion.",
                'https://arxiv.org/abs/2403.05440',
                'Analyzes when cosine similarity of embeddings is and is not a sound similarity.',
            ),
        ),
    ),
    MetricInfo(
        identifier='exact_match',
        name='Exact match',
        formula='score = 1 if normalize(answer) == normalize(expected) else 0',
        explanation=(
            'Binary: the answer must equal the expected one after the selected normalization (lowercase, strip accents, remove punctuation, drop English and/or Portuguese articles). Each step can be turned off; the defaults reproduce the classic SQuAD-style normalization.'
        ),
        papers=(
            PaperReference(
                'Chen, Stanovsky, Singh & Gardner (2019). Evaluating Question Answering Evaluation. MRQA@EMNLP.',
                'https://aclanthology.org/D19-5817/',
                'Examines exact match as an answer-equivalence measure.',
            ),
            PaperReference(
                'Bulian et al. (2022). Tomayto, Tomahto. Beyond Token-level Answer Equivalence for Question Answering Evaluation. EMNLP.',
                'https://aclanthology.org/2022.emnlp-main.20/',
                'Shows where token-level matching disagrees with answer equivalence.',
            ),
        ),
    ),
    MetricInfo(
        identifier='token_f1',
        name='Token F1',
        formula='F-beta = (1 + β²) · P · R / (β² · P + R),  P = shared / |answer|,  R = shared / |expected|',
        explanation=(
            'Bags of normalized tokens are compared; the F-beta score combines precision and recall of the shared tokens and rewards partial overlap. Normalization steps are options. β = 1 (default) is the classic balanced F1; higher β favors recall.'
        ),
        papers=(
            PaperReference(
                'Christen, Hand & Kirielle (2024). A Review of the F-Measure: Its History, Properties, Criticism, and Alternatives. ACM Computing Surveys 56(3).',
                'https://doi.org/10.1145/3606367',
                'Reviews the F-measure, including its beta weighting.',
            ),
            PaperReference(
                'Chen, Stanovsky, Singh & Gardner (2019). Evaluating Question Answering Evaluation. MRQA@EMNLP.',
                'https://aclanthology.org/D19-5817/',
                'Studies token-level F1 for evaluating question answering.',
            ),
        ),
    ),
    MetricInfo(
        identifier='token_recall',
        name='Token recall',
        formula='R = shared / |expected|',
        explanation=(
            "The share of the expected answer's normalized tokens that also appear in the answer. It does not penalize extra words, so verbose correct answers score high, but very long answers can game it. Normalization steps are options; the defaults match the classic setup."
        ),
        papers=(
            PaperReference(
                'Adlakha et al. (2024). Evaluating Correctness and Faithfulness of Instruction-Following Models for Question Answering. TACL 12.',
                'https://aclanthology.org/2024.tacl-1.38/',
                'Uses token recall to judge correctness of instruction-following models.',
            ),
        ),
    ),
    MetricInfo(
        identifier='contains_answer',
        name='Contains answer',
        formula='score = 1 if normalize(expected) appears in normalize(answer) else 0',
        explanation=(
            'Binary check that the expected answer appears in the answer, either as whole words (default) or as a plain substring. It forgives verbosity but fails when the model answers correctly in other words. Normalization steps are options.'
        ),
        papers=(
            PaperReference(
                'Adlakha et al. (2024). Evaluating Correctness and Faithfulness of Instruction-Following Models for Question Answering. TACL 12.',
                'https://aclanthology.org/2024.tacl-1.38/',
                'Defines the strict recall variant where the answer contains the reference.',
            ),
            PaperReference(
                'Kamalloo, Dziri, Clarke & Rafiei (2023). Evaluating Open-Domain Question Answering in the Era of Large Language Models. ACL.',
                'https://aclanthology.org/2023.acl-long.307/',
                'Studies match-based evaluation of open-domain answers against human judgment.',
            ),
        ),
    ),
    MetricInfo(
        identifier='rouge_1',
        name='ROUGE-1',
        formula='ROUGE-1 = F-beta over overlapping unigrams',
        explanation=(
            'Counts overlapping unigrams between answer and reference and reports precision, recall or the F-measure (F-beta). ROUGE-1 looks at single words. Defaults (F-measure, β = 1, lowercase) give the classic ROUGE F1.'
        ),
        papers=(
            PaperReference(
                'Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out.',
                'https://aclanthology.org/W04-1013/',
                'Defines the ROUGE family.',
            ),
            PaperReference(
                'Grusky (2023). Rogue Scores. ACL.',
                'https://aclanthology.org/2023.acl-long.107/',
                'Critically examines how ROUGE is implemented and reported.',
            ),
        ),
    ),
    MetricInfo(
        identifier='rouge_2',
        name='ROUGE-2',
        formula='ROUGE-2 = F-beta over overlapping bigrams',
        explanation=(
            'Counts overlapping bigrams between answer and reference and reports precision, recall or the F-measure (F-beta). ROUGE-2 looks at pairs of consecutive words, so it is sensitive to word order. Defaults (F-measure, β = 1, lowercase) give the classic ROUGE F1.'
        ),
        papers=(
            PaperReference(
                'Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out.',
                'https://aclanthology.org/W04-1013/',
                'Defines the ROUGE family.',
            ),
            PaperReference(
                'Grusky (2023). Rogue Scores. ACL.',
                'https://aclanthology.org/2023.acl-long.107/',
                'Critically examines how ROUGE is implemented and reported.',
            ),
        ),
    ),
    MetricInfo(
        identifier='rouge_l',
        name='ROUGE-L',
        formula='ROUGE-L = F-beta with LCS: P = LCS / |answer|,  R = LCS / |expected|',
        explanation=(
            'Uses the longest common subsequence: words must appear in the same order but need not be adjacent. Reports precision, recall or the F-measure (F-beta). Defaults (F-measure, β = 1, lowercase) give the classic ROUGE-L.'
        ),
        papers=(
            PaperReference(
                'Lin & Och (2004). Automatic Evaluation of Machine Translation Quality Using Longest Common Subsequence and Skip-Bigram Statistics. ACL.',
                'https://aclanthology.org/P04-1077/',
                'Introduces the longest-common-subsequence statistic behind ROUGE-L.',
            ),
            PaperReference(
                'Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out.',
                'https://aclanthology.org/W04-1013/',
                'Defines the ROUGE family.',
            ),
        ),
    ),
    MetricInfo(
        identifier='bleu',
        name='BLEU',
        formula='BLEU = BP · exp( Σ wₙ · log pₙ ),  n = 1..N,  BP = min(1, e^(1 − r/c))',
        explanation=(
            'Combines modified n-gram precisions up to a maximum order N with a brevity penalty for answers shorter than the reference. Options cover the smoothing method, tokenizer, case and effective order. Defaults (N = 4, exponential smoothing, 13a tokenizer) follow SacreBLEU; a corpus-level BLEU is also shown for the run.'
        ),
        papers=(
            PaperReference(
                'Papineni et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL.',
                'https://aclanthology.org/P02-1040/',
                'Defines BLEU, its n-gram precisions and brevity penalty.',
            ),
            PaperReference(
                'Chen & Cherry (2014). A Systematic Comparison of Smoothing Techniques for Sentence-Level BLEU. WMT.',
                'https://aclanthology.org/W14-3346/',
                'Compares the smoothing methods offered for sentence-level BLEU.',
            ),
            PaperReference(
                'Post (2018). A Call for Clarity in Reporting BLEU Scores. WMT.',
                'https://aclanthology.org/W18-6319/',
                'Explains why tokenization must be fixed, motivating SacreBLEU.',
            ),
            PaperReference(
                'Callison-Burch, Osborne & Koehn (2006). Re-evaluating the Role of Bleu in Machine Translation Research. EACL.',
                'https://aclanthology.org/E06-1032/',
                'Discusses the limits of BLEU as a quality measure.',
            ),
        ),
    ),
    MetricInfo(
        identifier='chrf',
        name='chrF++',
        formula='chrF = (1 + β²) · P · R / (β² · P + R),  over character n-grams up to N and word n-grams up to M',
        explanation=(
            'An F-score over character n-grams (plus word n-grams) that weights recall β times more than precision. It tolerates plural, conjugation and accent differences, which helps with Portuguese. Defaults (character order 6, word order 2, β = 2) give chrF++; word order 0 gives plain chrF.'
        ),
        papers=(
            PaperReference(
                'Popović (2015). chrF: character n-gram F-score for automatic MT evaluation. WMT.',
                'https://aclanthology.org/W15-3049/',
                'Defines the character n-gram F-score.',
            ),
            PaperReference(
                'Popović (2016). chrF deconstructed: beta parameters and n-gram weights. WMT.',
                'https://aclanthology.org/W16-2341/',
                'Studies the beta parameter and n-gram weights.',
            ),
            PaperReference(
                'Popović (2017). chrF++: words helping character n-grams. WMT.',
                'https://aclanthology.org/W17-4770/',
                'Adds word n-grams to chrF, giving chrF++.',
            ),
        ),
    ),
    MetricInfo(
        identifier='llm_judge',
        name='LLM judge',
        formula='score = mean(rating_i) / N,  rating in 0..N,  i = 1..samples',
        explanation=(
            'A language model grades how correct the answer is against the expected one. The rating scale N, the prompt, the number of samples (ratings are averaged) and the temperature are configurable. It costs extra model calls, uses the configured endpoint as judge and inherits its biases. Defaults: N = 10, one sample, custom temperature off (turn Set temperature on with 0.0 for more consistent ratings on local models like Ollama).'
        ),
        papers=(
            PaperReference(
                'Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks.',
                'https://arxiv.org/abs/2306.05685',
                'Studies LLM judges and their agreement with humans, including biases.',
            ),
            PaperReference(
                'Gu et al. (2024). A Survey on LLM-as-a-Judge.',
                'https://arxiv.org/abs/2411.15594',
                'Surveys how LLM judges are built and assessed.',
            ),
        ),
    ),
    MetricInfo(
        identifier='answer_relevancy',
        name='Answer relevancy',
        formula='score = mean_i sim(E(question), E(q_i)),  q_1..q_n written by the judge from the answer',
        explanation=(
            'The judge model writes n questions that the answer would answer; each is embedded and compared with the original question, and the similarities are averaged. An answer that drifts off topic produces different questions and a lower score. It does not check correctness, needs no contexts and costs one judge call per question. Unlike RAGAs, it does not test for evasive answers. An empty answer scores 0.'
        ),
        papers=(
            PaperReference(
                'Es, James, Espinosa Anke & Schockaert (2024). RAGAs: Automated Evaluation of Retrieval Augmented Generation. EACL System Demonstrations.',
                'https://aclanthology.org/2024.eacl-demo.16/',
                'Defines LLM-based faithfulness, answer relevance and context relevance without reference answers.',
            ),
            PaperReference(
                'Saad-Falcon, Khattab, Potts & Zaharia (2024). ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems. NAACL.',
                'https://aclanthology.org/2024.naacl-long.20/',
                'Scores context relevance, answer faithfulness and answer relevance with trained LLM judges.',
            ),
        ),
    ),
    MetricInfo(
        identifier='hit_rate',
        name='Hit rate@k',
        formula='score = 1 if any of the first k contexts is relevant, else 0',
        explanation=(
            "Retrieval metric. Each retrieved context is checked against the dataset labels: by id against relevant_context_ids, or by text against relevant_passages (relevant when it contains at least the threshold share of a passage's words). The run average is the fraction of questions where retrieval found something useful in the top k."
        ),
        papers=(
            PaperReference(
                'Manning, Raghavan & Schütze (2008). Introduction to Information Retrieval, ch. 8: Evaluation in information retrieval. Cambridge University Press.',
                'https://nlp.stanford.edu/IR-book/',
                'Textbook definitions of precision and recall at a cutoff k for ranked results.',
            ),
            PaperReference(
                'Yu et al. (2024). Evaluation of Retrieval-Augmented Generation: A Survey.',
                'https://arxiv.org/abs/2405.07437',
                'Surveys how the retrieval and generation parts of RAG systems are evaluated.',
            ),
        ),
    ),
    MetricInfo(
        identifier='context_precision',
        name='Context precision@k',
        formula='P@k = |relevant contexts among the first k| / k',
        explanation=(
            'Retrieval metric: how much of what the system put in the prompt was relevant. It always divides by k, so returning fewer than k contexts lowers the score, and repeated relevant chunks all count. Matching works as in Hit rate.'
        ),
        papers=(
            PaperReference(
                'Manning, Raghavan & Schütze (2008). Introduction to Information Retrieval, ch. 8: Evaluation in information retrieval. Cambridge University Press.',
                'https://nlp.stanford.edu/IR-book/',
                'Textbook definitions of precision and recall at a cutoff k for ranked results.',
            ),
            PaperReference(
                'Yu et al. (2024). Evaluation of Retrieval-Augmented Generation: A Survey.',
                'https://arxiv.org/abs/2405.07437',
                'Surveys how the retrieval and generation parts of RAG systems are evaluated.',
            ),
        ),
    ),
    MetricInfo(
        identifier='context_recall',
        name='Context recall@k',
        formula='R@k = |relevant items found in the first k| / |relevant items|',
        explanation=(
            'Retrieval metric: how much of what should have been retrieved was retrieved. Each labelled id or passage counts once, however many chunks match it. Matching works as in Hit rate.'
        ),
        papers=(
            PaperReference(
                'Manning, Raghavan & Schütze (2008). Introduction to Information Retrieval, ch. 8: Evaluation in information retrieval. Cambridge University Press.',
                'https://nlp.stanford.edu/IR-book/',
                'Textbook definitions of precision and recall at a cutoff k for ranked results.',
            ),
            PaperReference(
                'Yu et al. (2024). Evaluation of Retrieval-Augmented Generation: A Survey.',
                'https://arxiv.org/abs/2405.07437',
                'Surveys how the retrieval and generation parts of RAG systems are evaluated.',
            ),
        ),
    ),
    MetricInfo(
        identifier='mrr',
        name='MRR',
        formula='RR = 1 / rank of the first relevant context (0 if none in the first k);  MRR = mean RR',
        explanation=(
            'Retrieval metric that rewards finding a relevant context early: first place scores 1, second 0.5, third 0.33. The run average is the mean reciprocal rank. The cutoff defaults to 10.'
        ),
        papers=(
            PaperReference(
                'Voorhees (1999). The TREC-8 Question Answering Track Report. TREC-8, NIST SP 500-246.',
                'https://www.nist.gov/publications/trec-8-question-answering-track-report',
                'Scores each question by the reciprocal rank of the first correct answer: mean reciprocal rank.',
            ),
            PaperReference(
                'Manning, Raghavan & Schütze (2008). Introduction to Information Retrieval, ch. 8: Evaluation in information retrieval. Cambridge University Press.',
                'https://nlp.stanford.edu/IR-book/',
                'Textbook definitions of precision and recall at a cutoff k for ranked results.',
            ),
        ),
    ),
    MetricInfo(
        identifier='ndcg',
        name='nDCG@k',
        formula='DCG = Σ_i gain_i / log2(i + 1),  nDCG = DCG / ideal DCG',
        explanation=(
            'Retrieval metric for the whole ranking: every newly found relevant item adds its gain, discounted by its position. The ideal DCG puts all relevant items first. Only new relevant items gain, so duplicates do not inflate the score. With graded gain, a text match gains the share of the passage it covers.'
        ),
        papers=(
            PaperReference(
                'Järvelin & Kekäläinen (2002). Cumulated gain-based evaluation of IR techniques. ACM TOIS 20(4).',
                'https://doi.org/10.1145/582415.582418',
                'Defines (normalized) discounted cumulated gain over graded relevance.',
            ),
            PaperReference(
                'Manning, Raghavan & Schütze (2008). Introduction to Information Retrieval, ch. 8: Evaluation in information retrieval. Cambridge University Press.',
                'https://nlp.stanford.edu/IR-book/',
                'Textbook definitions of precision and recall at a cutoff k for ranked results.',
            ),
        ),
    ),
    MetricInfo(
        identifier='context_relevance',
        name='Context relevance',
        formula='score = mean_j rating(question, context_j) / N,  rating in 0..N',
        explanation=(
            "Retrieval metric without labels: the judge model rates each retrieved context for how useful it is to answer the question. With the default N = 1 it is the share of useful contexts. It costs one judge call per context (the first 5 by default) and inherits the judge's biases."
        ),
        papers=(
            PaperReference(
                'Es, James, Espinosa Anke & Schockaert (2024). RAGAs: Automated Evaluation of Retrieval Augmented Generation. EACL System Demonstrations.',
                'https://aclanthology.org/2024.eacl-demo.16/',
                'Defines LLM-based faithfulness, answer relevance and context relevance without reference answers.',
            ),
            PaperReference(
                'Saad-Falcon, Khattab, Potts & Zaharia (2024). ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems. NAACL.',
                'https://aclanthology.org/2024.naacl-long.20/',
                'Scores context relevance, answer faithfulness and answer relevance with trained LLM judges.',
            ),
        ),
    ),
    MetricInfo(
        identifier='k_precision',
        name='K-Precision',
        formula='score = |answer tokens found in the contexts| / |answer tokens|',
        explanation=(
            'Grounding metric: how much of the answer is backed by words that appear in the retrieved contexts. Low values point to content the model added on its own. It is lexical, so paraphrases count as unsupported and copied but wrong statements count as supported. An empty answer scores 0.'
        ),
        papers=(
            PaperReference(
                'Adlakha et al. (2024). Evaluating Correctness and Faithfulness of Instruction-Following Models for Question Answering. TACL.',
                'https://aclanthology.org/2024.tacl-1.38/',
                'Introduces K-Precision, the share of answer tokens found in the knowledge given to the model.',
            ),
            PaperReference(
                'Yu et al. (2024). Evaluation of Retrieval-Augmented Generation: A Survey.',
                'https://arxiv.org/abs/2405.07437',
                'Surveys how the retrieval and generation parts of RAG systems are evaluated.',
            ),
        ),
    ),
    MetricInfo(
        identifier='context_coverage',
        name='Context coverage',
        formula='score = |expected answer tokens found in the contexts| / |expected answer tokens|',
        explanation=(
            "Grounding metric on the retrieval side: did the contexts contain the words of the expected answer? Low coverage means the model could not have answered from the contexts alone. It is the token recall of the expected answer against the contexts, so it ignores the model's answer."
        ),
        papers=(
            PaperReference(
                'Adlakha et al. (2024). Evaluating Correctness and Faithfulness of Instruction-Following Models for Question Answering. TACL.',
                'https://aclanthology.org/2024.tacl-1.38/',
                'Introduces K-Precision, the share of answer tokens found in the knowledge given to the model.',
            ),
            PaperReference(
                'Yu et al. (2024). Evaluation of Retrieval-Augmented Generation: A Survey.',
                'https://arxiv.org/abs/2405.07437',
                'Surveys how the retrieval and generation parts of RAG systems are evaluated.',
            ),
        ),
    ),
    MetricInfo(
        identifier='faithfulness',
        name='Faithfulness',
        formula='score = |statements supported by the contexts| / |statements in the answer|',
        explanation=(
            'Grounding metric with a judge: one call splits the answer into short statements, a second call checks each statement against the contexts (yes or no). It flags made-up content even when it is correct, because only the contexts count. Answers that are empty or have no statements, and runs without contexts, score 0.'
        ),
        papers=(
            PaperReference(
                'Es, James, Espinosa Anke & Schockaert (2024). RAGAs: Automated Evaluation of Retrieval Augmented Generation. EACL System Demonstrations.',
                'https://aclanthology.org/2024.eacl-demo.16/',
                'Defines LLM-based faithfulness, answer relevance and context relevance without reference answers.',
            ),
            PaperReference(
                'Saad-Falcon, Khattab, Potts & Zaharia (2024). ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems. NAACL.',
                'https://aclanthology.org/2024.naacl-long.20/',
                'Scores context relevance, answer faithfulness and answer relevance with trained LLM judges.',
            ),
        ),
    ),
    MetricInfo(
        identifier='format_compliance',
        name='Format compliance',
        formula='score = passed format checks / total format checks (0 or 1 for JSON/regex)',
        explanation=(
            'Prompt structure metric: checks whether the output obeys an explicit structural format—valid JSON, a JSON object containing required keys, a regular expression or a Markdown list. Optionally strips outer Markdown code fences before checking. Runs offline without a reference answer.'
        ),
        papers=(
            PaperReference(
                'Tam et al. (2024). Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models. EMNLP.',
                'https://arxiv.org/abs/2408.02442',
                'Studies format compliance (JSON, XML, YAML) and the trade-off between strict format constraints and reasoning accuracy.',
            ),
            PaperReference(
                'Zhou et al. (2023). Instruction-Following Evaluation for Large Language Models (IFEval).',
                'https://arxiv.org/abs/2311.07911',
                'Defines programmatic, verifiable checks for formatting instructions such as JSON and structured lists.',
            ),
        ),
    ),
    MetricInfo(
        identifier='constraint_adherence',
        name='Constraint adherence',
        formula='score = |satisfied prompt constraints| / |active constraints|',
        explanation=(
            'Prompt rule metric: checks deterministic constraints you configure in Parameters—minimum/maximum word count, maximum characters, required terms and forbidden terms. Every active constraint has equal weight, giving an objective adherence ratio from 0 to 1.'
        ),
        papers=(
            PaperReference(
                'Zhou et al. (2023). Instruction-Following Evaluation for Large Language Models (IFEval).',
                'https://arxiv.org/abs/2311.07911',
                'Introduces verifiable instruction-level accuracy over length, keyword inclusion and forbidden-word constraints.',
            ),
        ),
    ),
    MetricInfo(
        identifier='output_consistency',
        name='Output consistency',
        formula='score = mean_{i < j} similarity(run_i, run_j)  over N >= 2 runs',
        explanation=(
            'Prompt stability metric: runs the same prompt multiple times per question (configure Runs per question > 1 in Configure prompt…) and averages the pairwise similarity across all run pairs using Token F1, Embedding similarity or Exact match. Highlights prompts that produce erratic outputs.'
        ),
        papers=(
            PaperReference(
                'Wang et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR.',
                'https://arxiv.org/abs/2203.11171',
                'Measures agreement across multiple sampled generations for the same prompt.',
            ),
        ),
    ),
    MetricInfo(
        identifier='instruction_following',
        name='Instruction following',
        formula='score = mean_c rating(question, answer, criterion_c) / N,  rating in 0..N',
        explanation=(
            'Rubric-based prompt metric with a judge: grades the answer independently against each instruction criterion (one per line in Parameters) and averages the normalized scores, following the Decomposed Requirements Following Ratio (DRFR). Costs one judge call per criterion and inherits the judge model biases.'
        ),
        papers=(
            PaperReference(
                'Qin et al. (2024). InFoBench: Evaluating Instruction Following Ability in Large Language Models. ACL.',
                'https://arxiv.org/abs/2401.03601',
                'Proposes DRFR, decomposing complex prompt instructions into atomic rubric criteria graded by an LLM judge.',
            ),
        ),
    ),
)
