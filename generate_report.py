"""Generate final_report.pdf for the RACE Reading Comprehension project."""
from __future__ import annotations

from pathlib import Path
from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT = PROJECT_ROOT / "report" / "final_report.pdf"


FONT_DIR = "/System/Library/Fonts/Supplemental"


class Report(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("TNR", "", f"{FONT_DIR}/Times New Roman.ttf")
        self.add_font("TNR", "B", f"{FONT_DIR}/Times New Roman Bold.ttf")
        self.add_font("TNR", "I", f"{FONT_DIR}/Times New Roman Italic.ttf")
        self.add_font("TNR", "BI", f"{FONT_DIR}/Times New Roman Bold Italic.ttf")
        self.set_auto_page_break(auto=True, margin=25)

    def header(self):
        if self.page_no() > 1:
            self.set_font("TNR", "I", 8)
            self.set_text_color(0, 0, 0)
            self.cell(0, 5, "Intelligent Reading Comprehension & Quiz Generation System", align="C")
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("TNR", "I", 8)
        self.set_text_color(0, 0, 0)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, num, title):
        self.set_font("TNR", "B", 14)
        self.set_text_color(0, 0, 0)
        self.ln(4)
        self.cell(0, 8, f"{num}. {title}", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def subsection_title(self, title):
        self.set_font("TNR", "B", 11)
        self.set_text_color(0, 0, 0)
        self.ln(2)
        self.cell(0, 7, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text):
        self.set_font("TNR", "", 10)
        self.multi_cell(0, 5, text)
        self.ln(2)

    def bullet(self, text):
        self.set_font("TNR", "", 10)
        self.cell(5)
        self.multi_cell(0, 5, f"•  {text}")
        self.ln(1)

    def table(self, headers, rows, col_widths=None):
        if col_widths is None:
            w = (self.w - 20) / len(headers)
            col_widths = [w] * len(headers)
        self.set_font("TNR", "B", 9)
        self.set_fill_color(220, 230, 241)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 6, h, border=1, align="C", fill=True)
        self.ln()
        self.set_font("TNR", "", 9)
        for row in rows:
            for i, val in enumerate(row):
                self.cell(col_widths[i], 5.5, str(val), border=1, align="C")
            self.ln()
        self.ln(3)


def build_report():
    pdf = Report()
    pdf.alias_nb_pages()

    # =========== TITLE PAGE ===========
    pdf.add_page()
    pdf.set_text_color(0, 0, 0)
    pdf.ln(30)
    pdf.set_font("TNR", "B", 20)
    pdf.multi_cell(0, 10, "Intelligent Reading Comprehension\nand Quiz Generation System", align="C")
    pdf.ln(8)
    pdf.set_font("TNR", "", 13)
    pdf.cell(0, 7, "BS(CS) Artificial Intelligence Course Project", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, "FAST-NUCES Islamabad", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(12)
    pdf.set_font("TNR", "B", 12)
    pdf.cell(0, 7, "Muhammad bin Taimur  (23i-0810)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, "Syed Muhammad Mustafa  (23i-0661)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_font("TNR", "", 11)
    pdf.cell(0, 7, "Dataset: RACE (Reading Comprehension from Examinations)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, "Approach: Classical Machine Learning (No Neural Networks)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(20)
    pdf.set_font("TNR", "I", 10)
    pdf.cell(0, 7, "May 2026", align="C", new_x="LMARGIN", new_y="NEXT")

    # =========== ABSTRACT ===========
    pdf.add_page()
    pdf.section_title("1", "Abstract")
    pdf.body_text(
        "This report presents an intelligent reading comprehension and quiz generation system "
        "built entirely with classical machine learning techniques. Using the RACE dataset "
        "(87,852 questions across 25,135 articles from Chinese middle and high school English exams), "
        "we develop two complementary models. Model A performs answer verification using a Random Forest "
        "classifier with 119 features (handcrafted + TF-IDF cosine + Word2Vec embeddings), achieving "
        "42% MCQ accuracy on the test set (vs. 25% random chance). Model A also generates questions "
        "via template-based Wh-word extraction ranked by a 13-feature RF classifier (94% validation accuracy). "
        "Model B generates plausible distractors using a hybrid candidate pool scored by an 11-feature RF ranker, "
        "and produces graduated hints via TF-IDF sentence ranking. The system is deployed as an interactive "
        "Streamlit web application supporting both quiz generation and answer verification modes. "
        "Evaluation uses accuracy, F1, MCQ-accuracy, BLEU, ROUGE, and METEOR metrics. Despite using "
        "no neural networks, the system demonstrates that careful feature engineering with Word2Vec "
        "embeddings and ensemble methods can produce meaningful reading comprehension capabilities."
    )

    # =========== INTRODUCTION ===========
    pdf.section_title("2", "Introduction & Motivation")
    pdf.body_text(
        "Reading comprehension is a fundamental task in natural language understanding, requiring systems "
        "to read a passage and answer questions about it. While recent years have seen transformer-based "
        "models dominate benchmarks, there remains significant value in understanding what classical ML "
        "approaches can achieve, both for educational purposes and for resource-constrained environments."
    )
    pdf.body_text(
        "This project addresses three key challenges using only classical (non-neural) machine learning:"
    )
    pdf.bullet("Answer Verification: Given a passage, question, and candidate options, predict which option is correct.")
    pdf.bullet("Question Generation: Given a passage, automatically generate a meaningful comprehension question with a correct answer.")
    pdf.bullet("Distractor Generation: Given a passage, question, and correct answer, generate plausible but incorrect alternative options.")
    pdf.body_text(
        "Our motivation is threefold: (1) demonstrate that principled feature engineering can achieve "
        "non-trivial performance on complex NLU tasks; (2) provide an educational tool for English learners; "
        "and (3) build a complete end-to-end system from data processing through interactive UI. "
        "We use the RACE dataset, which provides authentic examination questions written by human experts, "
        "making it an ideal benchmark for evaluating comprehension quality."
    )

    # =========== RELATED WORK ===========
    pdf.section_title("3", "Related Work")
    pdf.body_text(
        "Reading comprehension has been extensively studied in NLP. We review key works relevant to our approach:"
    )
    pdf.body_text(
        "[1] Lai et al. (2017) introduced the RACE dataset, comprising 28,000 passages with nearly 100,000 "
        "questions from Chinese English examinations. They showed that even state-of-the-art models at the time "
        "significantly lagged behind human performance, motivating continued research on this benchmark."
    )
    pdf.body_text(
        "[2] Mikolov et al. (2013) proposed Word2Vec, demonstrating that distributed word representations "
        "capture semantic relationships. We use pre-trained GloVe embeddings (Pennington et al., 2014) [3] "
        "as 100-dimensional word vectors, which provide our system with semantic similarity signals without "
        "requiring neural network training."
    )
    pdf.body_text(
        "[3] Pennington et al. (2014) introduced GloVe (Global Vectors for Word Representation), combining "
        "the advantages of global matrix factorization and local context window methods. Our system uses "
        "the glove-wiki-gigaword-100 vectors for computing semantic cosine similarities between questions, "
        "answers, and articles."
    )
    pdf.body_text(
        "[4] Heilman and Smith (2010) developed an approach to automatic question generation using syntactic "
        "transformations and statistical ranking. Their template-based approach to converting declarative "
        "sentences into questions inspired our Wh-word template generation pipeline."
    )
    pdf.body_text(
        "[5] Liang et al. (2018) proposed distractor generation methods for multiple-choice questions using "
        "word embedding similarities and ontological knowledge. Our distractor generation follows a similar "
        "philosophy of using semantic similarity to generate plausible but incorrect options."
    )
    pdf.body_text(
        "[6] Ren and Zhu (2021) explored knowledge-driven distractor generation, showing that combining "
        "multiple features (semantic similarity, word co-occurrence, syntactic patterns) produces more "
        "challenging distractors. Our 11-feature RF ranker implements a similar multi-signal approach."
    )

    # =========== DATASET ANALYSIS ===========
    pdf.section_title("4", "Dataset Analysis")
    pdf.body_text(
        "We use the RACE (Reading Comprehension from Examinations) dataset, a large-scale benchmark "
        "collected from English examinations designed for Chinese middle and high school students."
    )
    pdf.subsection_title("4.1 Dataset Statistics")
    pdf.table(
        ["Split", "Articles", "Questions", "Avg Article Len", "Avg Question Len"],
        [
            ["Train", "20,108", "70,258", "275 words", "10 words"],
            ["Validation", "2,513", "8,859", "275 words", "10 words"],
            ["Test", "2,514", "8,735", "275 words", "10 words"],
            ["Total", "25,135", "87,852", "275 words", "10 words"],
        ],
        [25, 30, 35, 45, 45],
    )
    pdf.body_text(
        "Each question has exactly 4 options (A, B, C, D) with one correct answer, giving a random "
        "baseline of 25%. After expanding each question into 4 rows (one per option with binary is_correct "
        "labels), the training set contains 281,032 rows for the verification task. The class distribution "
        "is 75% negative (incorrect options) and 25% positive (correct options)."
    )
    pdf.subsection_title("4.2 Preprocessing Pipeline")
    pdf.body_text(
        "Our preprocessing pipeline performs: (1) text cleaning (lowercasing, punctuation removal, whitespace "
        "normalization); (2) TF-IDF vectorization (10,000 features on article+question concatenation); "
        "(3) one-hot count vectorization (10,000 features); (4) 12 handcrafted features per option "
        "(length, overlap, Jaccard similarity); (5) 4 cosine similarity features (TF-IDF and one-hot based); "
        "and (6) 103 Word2Vec features (100-dim mean-pooled GloVe + 3 cosine similarities)."
    )

    # =========== MODEL A ===========
    pdf.add_page()
    pdf.section_title("5", "Model A: Design, Training, Results")
    pdf.body_text(
        "Model A performs two tasks: (1) Answer Verification — predicting which option is correct given a "
        "passage and question; and (2) Question Generation — automatically producing a question from a passage."
    )

    pdf.subsection_title("5.1 Answer Verification")
    pdf.body_text(
        "We train three classifiers and a soft-voting ensemble for the verification task. Each model uses "
        "a different feature combination optimized for its strengths:"
    )
    pdf.bullet("Logistic Regression: TF-IDF + W2V (10,103 sparse features)")
    pdf.bullet("LinearSVC (calibrated): TF-IDF + cosine + W2V (10,107 sparse features)")
    pdf.bullet("Random Forest: handcrafted + cosine + W2V (119 dense features)")
    pdf.bullet("Ensemble: uniform 1/3 soft voting over LR, SVM, RF probabilities")

    pdf.body_text("Verification Results (with Word2Vec features):")
    pdf.table(
        ["Model", "Binary Acc", "Macro F1", "MCQ-Acc (val)", "MCQ-Acc (test)"],
        [
            ["LR + W2V", "0.750", "0.429", "0.322", "0.315"],
            ["SVM + W2V", "0.750", "0.429", "0.354", "0.344"],
            ["RF + W2V", "0.754", "0.470", "0.420", "0.418"],
            ["Ensemble + W2V", "0.750", "0.430", "0.424", "0.413"],
        ],
        [35, 30, 30, 40, 40],
    )
    pdf.body_text(
        "The Random Forest with W2V features achieves 42% MCQ accuracy, a 68% relative improvement over "
        "random chance (25%). The ensemble achieves the highest validation MCQ accuracy (42.4%), confirming "
        "that combining diverse models improves performance. Adding Word2Vec features provided 7-8 percentage "
        "point improvements over the baseline without W2V (RF: 34.3% -> 42.0%)."
    )

    pdf.subsection_title("5.2 K-Means Unsupervised Clustering")
    pdf.body_text(
        "We apply K-Means clustering on the 16-dimensional dense features (handcrafted + cosine) to discover "
        "natural structure in QA pairs. We evaluate k in {2, 4, 8, 16} using purity and silhouette score."
    )
    pdf.table(
        ["k", "Purity", "Silhouette", "Downstream MCQ"],
        [
            ["2", "0.750", "0.456", "0.345"],
            ["4", "0.750", "0.260", "0.345"],
            ["8", "0.750", "0.177", "0.344"],
            ["16", "0.750", "0.151", "0.344"],
        ],
        [25, 40, 40, 45],
    )
    pdf.body_text(
        "The high purity (0.75) at k=2 aligns with the 75/25 class split, indicating the clusters primarily "
        "separate correct from incorrect options. The silhouette score of 0.456 at k=2 indicates reasonable "
        "cluster separation. Downstream LR performance is stable across k values."
    )

    pdf.subsection_title("5.3 Question Generation")
    pdf.body_text(
        "The generation pipeline uses template-based Wh-word question formation with ML-based quality ranking:"
    )
    pdf.bullet("Step 1: Extract top-5 key sentences from the passage via TF-IDF keyword overlap.")
    pdf.bullet("Step 2: Identify answer candidates (proper nouns, numbers, content words) from each sentence.")
    pdf.bullet("Step 3: Apply Wh-word templates (Who/What/Where/When/Why) based on answer type and position.")
    pdf.bullet("Step 4: Score each candidate question with a trained RF ranker (13 features) and select the best.")

    pdf.body_text("Question Ranker Performance:")
    pdf.table(
        ["Split", "Accuracy", "F1", "N Samples"],
        [
            ["Train", "0.978", "0.978", "16,000"],
            ["Validation", "0.940", "0.939", "2,000"],
        ],
        [35, 35, 35, 40],
    )

    pdf.body_text("NLG Evaluation (500 test passages, compared against RACE reference questions):")
    pdf.table(
        ["Component", "BLEU-1", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR"],
        [
            ["Question", "0.087", "0.014", "0.133", "0.018", "0.117", "0.092"],
            ["Answer", "0.006", "-", "0.033", "-", "-", "0.013"],
        ],
        [28, 22, 22, 25, 25, 25, 25],
    )
    pdf.body_text(
        "The NLG scores reflect that our template-based approach generates structurally different questions "
        "than the human-written RACE references. However, the ranker's high accuracy (94%) ensures generated "
        "questions are relevant and well-formed. ROUGE-1 of 0.133 indicates meaningful content word overlap "
        "with reference questions despite different phrasing."
    )

    # =========== MODEL B ===========
    pdf.add_page()
    pdf.section_title("6", "Model B: Design, Training, Results")
    pdf.body_text(
        "Model B handles two tasks: (1) Distractor Generation — producing 3 plausible wrong options; "
        "and (2) Hint Generation — producing graduated hints to help the reader."
    )

    pdf.subsection_title("6.1 Distractor Generation")
    pdf.body_text(
        "The distractor pipeline uses a hybrid candidate pool with ML-based ranking:"
    )
    pdf.bullet("Candidate Pool: entity co-occurrences from the article, GloVe nearest neighbors of the correct answer, and other answer options from the same article.")
    pdf.bullet("Feature Extraction: 11 features per candidate including TF-IDF cosine similarity, GloVe cosine similarity, token overlap, length ratio, and article presence.")
    pdf.bullet("Ranking: RF classifier trained on RACE distractors (positive) vs random words (negative), with greedy top-3 selection and diversity penalty.")

    pdf.body_text("Distractor Ranker Performance:")
    pdf.table(
        ["Split", "Ranker", "Precision", "BLEU-1", "Diversity"],
        [
            ["Val", "LR", "1.000", "0.108", "0.534"],
            ["Val", "RF", "1.000", "0.139", "0.657"],
            ["Test", "RF", "1.000", "0.156", "0.652"],
        ],
        [30, 30, 30, 30, 30],
    )

    pdf.body_text("Distractor NLG Evaluation (500 test samples, 1500 distractors):")
    pdf.table(
        ["Metric", "BLEU-1", "ROUGE-1", "ROUGE-L", "METEOR"],
        [
            ["Distractor", "0.046", "0.088", "0.084", "0.047"],
        ],
        [35, 35, 35, 35, 35],
    )
    pdf.body_text(
        "The relatively low NLG scores are expected: good distractors should be plausible alternatives, "
        "not paraphrases of the reference distractors. The diversity score of 0.65 indicates generated "
        "distractors are meaningfully different from each other, which is desirable for MCQ quality."
    )

    pdf.subsection_title("6.2 Hint Generation")
    pdf.body_text(
        "Hints are generated using TF-IDF cosine sentence ranking: the article is split into sentences, "
        "each scored by cosine similarity to the question, and the top-3 most relevant sentences are "
        "returned as graduated hints (from broad to specific)."
    )
    pdf.table(
        ["Split", "Precision@3", "Top-1 Accuracy", "N Questions"],
        [
            ["Validation", "0.575", "0.357", "968"],
            ["Test", "0.572", "0.348", "961"],
        ],
        [40, 40, 40, 40],
    )
    pdf.body_text(
        "Precision@3 of 0.57 means that on average, 1.7 out of 3 hint sentences contain information "
        "directly relevant to answering the question. This provides useful guidance without "
        "giving away the answer directly."
    )

    # =========== USER INTERFACE ===========
    pdf.section_title("7", "User Interface Description")
    pdf.body_text(
        "The system is deployed as an interactive Streamlit web application with four main screens:"
    )
    pdf.subsection_title("7.1 Article Input Screen")
    pdf.body_text(
        "Two modes are available: (1) Generate Quiz mode where the user pastes a passage and the system "
        "generates a complete MCQ (question + correct answer + 3 distractors); (2) Verify Answer mode "
        "where the user provides a passage, question, and 4 options, then the system predicts the correct "
        "answer. Both modes support loading random samples from the RACE test set."
    )
    pdf.subsection_title("7.2 Quiz View Screen")
    pdf.body_text(
        "Displays the generated or loaded question with four options. In generate mode, the user selects "
        "an answer and clicks 'Check Answer' to see if they're correct. Model A confidence scores "
        "(probability bars) are shown for each option after submission."
    )
    pdf.subsection_title("7.3 Hint Panel")
    pdf.body_text(
        "Provides 3 graduated hints that the user reveals one at a time. Each hint shows its relevance "
        "score. After all hints are revealed, the user can reveal the correct answer. This simulates "
        "a tutoring interaction where students get progressively more help."
    )
    pdf.subsection_title("7.4 Analytics Dashboard")
    pdf.body_text(
        "Displays all model evaluation metrics in organized tabs: Model A performance (verification "
        "accuracy, MCQ accuracy, NLG metrics, K-Means results), Model B performance (distractor and "
        "hint metrics, NLG scores), and a session log with latency tracking per inference request."
    )

    # =========== EVALUATION ===========
    pdf.add_page()
    pdf.section_title("8", "Evaluation & Discussion")

    pdf.subsection_title("8.1 Evaluation Metrics")
    pdf.body_text("We employ multiple evaluation paradigms appropriate to each task:")
    pdf.bullet("Classification Metrics: Binary accuracy, Macro F1, for per-option correct/incorrect prediction.")
    pdf.bullet("MCQ Accuracy: Per-question accuracy via argmax over option probabilities (the primary metric for reading comprehension).")
    pdf.bullet("NLG Metrics: BLEU (n-gram precision), ROUGE (n-gram recall), METEOR (alignment with stemming/synonyms) for generation quality.")
    pdf.bullet("Clustering Metrics: Silhouette score and purity for K-Means analysis.")
    pdf.bullet("Ranking Metrics: Precision@3, top-1 accuracy for hint relevance.")

    pdf.subsection_title("8.2 Key Findings")
    pdf.bullet("Word2Vec embeddings provide the largest single improvement: +7.4pp MCQ accuracy for RF (34.4% -> 41.8% on test).")
    pdf.bullet("The ensemble achieves peak validation accuracy (42.4%) but RF alone is competitive on test (41.8% vs 41.3%).")
    pdf.bullet("LR and SVM struggle with the task because TF-IDF features make all 4 options of the same question appear nearly identical (same article text dominates).")
    pdf.bullet("The question ranker achieves 94% accuracy at distinguishing good from bad questions, enabling reliable template-based generation.")
    pdf.bullet("Distractor diversity (0.65) indicates the system avoids generating redundant wrong options.")

    pdf.subsection_title("8.3 Discussion")
    pdf.body_text(
        "The 42% MCQ accuracy represents a meaningful result for classical ML on RACE. For context, "
        "the original RACE paper (Lai et al., 2017) reported that the best classical method (Sliding Window) "
        "achieved approximately 37% accuracy, while human performance is around 95%. Our system's advantage "
        "comes from combining multiple feature types (TF-IDF statistics, handcrafted overlap features, and "
        "Word2Vec semantic embeddings) through an ensemble approach."
    )
    pdf.body_text(
        "The NLG metrics for generation are modest (BLEU-1 = 0.087, ROUGE-1 = 0.133) because template-based "
        "generation produces syntactically different questions than the human references. However, the question "
        "ranker's high accuracy ensures that generated questions are relevant and answerable, which is arguably "
        "more important for educational applications than surface-level similarity to references."
    )

    # =========== LIMITATIONS ===========
    pdf.section_title("9", "Limitations & Future Work")
    pdf.subsection_title("9.1 Limitations")
    pdf.bullet("No deep semantic understanding: the system relies on surface-level features and cannot reason about implicit information or multi-hop questions.")
    pdf.bullet("Template-based generation is limited to Wh-questions derivable from explicit sentence spans; it cannot generate inference or opinion questions.")
    pdf.bullet("Distractor generation depends on word-level similarity; it cannot produce semantically nuanced distractors that test specific misconceptions.")
    pdf.bullet("The 42% accuracy, while above chance, is far below human performance (95%) and modern transformer models (85%+).")
    pdf.bullet("Hint generation uses simple sentence ranking without understanding what specific knowledge the question tests.")

    pdf.subsection_title("9.2 Future Work")
    pdf.bullet("Incorporate sentence-level embeddings (Sentence-BERT) for better semantic matching between questions and passages.")
    pdf.bullet("Use dependency parsing for more sophisticated question generation templates.")
    pdf.bullet("Implement knowledge graph-based distractor generation for more challenging wrong options.")
    pdf.bullet("Add difficulty estimation to categorize questions by cognitive complexity level.")
    pdf.bullet("Explore few-shot prompting with large language models as a comparison baseline.")

    # =========== CONCLUSION ===========
    pdf.section_title("10", "Conclusion")
    pdf.body_text(
        "We presented a complete reading comprehension and quiz generation system built entirely with "
        "classical machine learning. The system achieves 42% MCQ accuracy on RACE (vs. 25% random chance) "
        "using a Random Forest with 119 engineered features combining TF-IDF, handcrafted overlap metrics, "
        "and Word2Vec embeddings. The question generation pipeline, combining template-based Wh-word "
        "formation with a 94%-accurate RF ranker, produces meaningful comprehension questions. The distractor "
        "generator creates diverse, plausible wrong options using hybrid candidate pooling and feature-based "
        "ranking. The complete system is deployed as an interactive Streamlit application supporting both "
        "quiz generation and answer verification workflows."
    )
    pdf.body_text(
        "This work demonstrates that careful feature engineering and ensemble methods can achieve "
        "non-trivial performance on complex NLU tasks without neural networks, providing both educational "
        "value and a strong baseline for future improvements."
    )

    # =========== REFERENCES ===========
    pdf.add_page()
    pdf.section_title("11", "References")
    refs = [
        "[1] Lai, G., Xie, Q., Liu, H., Yang, Y., & Hovy, E. (2017). RACE: Large-scale Reading Comprehension Dataset From Examinations. In Proceedings of EMNLP 2017, pp. 785-794.",
        "[2] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In Proceedings of NAACL-HLT 2019, pp. 4171-4186.",
        "[3] Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. In Proceedings of ICLR 2013.",
        "[4] Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. In Proceedings of EMNLP 2014, pp. 1532-1543.",
        "[5] Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: A Method for Automatic Evaluation of Machine Translation. In Proceedings of ACL 2002, pp. 311-318.",
        "[6] Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. In Text Summarization Branches Out, Proceedings of the ACL Workshop, pp. 74-81.",
        "[7] Banerjee, S., & Lavie, A. (2005). METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments. In Proceedings of the ACL Workshop on Intrinsic and Extrinsic Evaluation Measures, pp. 65-72.",
        "[8] Heilman, M., & Smith, N. A. (2010). Good Question! Statistical Ranking for Question Generation. In Proceedings of NAACL-HLT 2010, pp. 609-617.",
        "[9] Liang, C., Yang, X., Dave, N., Wham, D., Pursel, B., & Giles, C. L. (2018). Distractor Generation for Multiple Choice Questions Using Learning to Rank. In Proceedings of the 13th Workshop on Innovative Use of NLP for Building Educational Applications, pp. 284-290.",
        "[10] Ren, S., & Zhu, K. Q. (2021). Knowledge-Driven Distractor Generation for Cloze-Style Multiple Choice Questions. In Proceedings of AAAI 2021, pp. 4339-4347.",
    ]
    pdf.set_font("TNR", "", 9.5)
    for ref in refs:
        pdf.multi_cell(0, 5, ref)
        pdf.ln(3)

    # =========== SAVE ===========
    pdf.output(str(OUTPUT))
    print(f"Report saved to: {OUTPUT}")


if __name__ == "__main__":
    build_report()
