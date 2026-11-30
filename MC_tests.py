"""
Multiple-Choice Exam Psychometric & Knowledge Tracing Pipeline
--------------------------------------------------------------
Adapts psychometrics, Knowledge Space Theory, Association Rule Mining,
Strongly Connected Components (SCCs), Student Clustering, and Collaborative
Filtering to static multiple-choice exam response matrices.
"""

from __future__ import annotations
import os
import sys
import re
import json
import hashlib
import argparse
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional, Any
from itertools import combinations

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# Import user's custom Strongly Connected Components algorithm from scc.py
try:
    from scc import find_sccs as user_find_sccs
except ImportError:
    user_find_sccs = None


# ============================================================================
# 1. DATA MODELS & INGESTION
# ============================================================================

@dataclass
class ExamDataset:
    student_ids: List[str]
    question_ids: List[str]
    response_matrix: pd.DataFrame       # Binary (0/1): students x questions
    choice_matrix: pd.DataFrame         # Raw choices ('A', 'B', etc.): students x questions
    answer_key: Dict[str, str]          # question_id -> correct_option
    topic_tags: Dict[str, str] = field(default_factory=dict) # question_id -> topic/concept
    question_texts: Dict[str, Dict[str, Any]] = field(default_factory=dict) # question_id -> {topic_tag, text, options, correct}


class ExamDataLoader:
    """Loads and standardizes responses.csv and answer_key.csv, or generates synthetic benchmarks."""

    @staticmethod
    def load_from_csv(responses_path: str, answer_key_path: str) -> ExamDataset:
        resp_df = pd.read_csv(responses_path)
        key_df = pd.read_csv(answer_key_path)

        # Normalize column names
        resp_df.columns = [c.strip().lower() for c in resp_df.columns]
        key_df.columns = [c.strip().lower() for c in key_df.columns]

        # Verify required columns
        for col in ["student_id", "question_id", "selected_option"]:
            if col not in resp_df.columns:
                raise ValueError(f"Missing required column '{col}' in responses CSV.")

        for col in ["question_id", "correct_option"]:
            if col not in key_df.columns:
                raise ValueError(f"Missing required column '{col}' in answer key CSV.")

        # Clean string formats
        resp_df["student_id"] = resp_df["student_id"].astype(str).str.strip()
        resp_df["question_id"] = resp_df["question_id"].astype(str).str.strip()
        resp_df["selected_option"] = resp_df["selected_option"].astype(str).str.strip().str.upper()

        key_df["question_id"] = key_df["question_id"].astype(str).str.strip()
        key_df["correct_option"] = key_df["correct_option"].astype(str).str.strip().str.upper()

        answer_key = dict(zip(key_df["question_id"], key_df["correct_option"]))
        topic_tags = {}
        if "topic_tag" in key_df.columns:
            topic_tags = dict(zip(key_df["question_id"], key_df["topic_tag"].astype(str).str.strip()))

        question_texts: Dict[str, Dict[str, Any]] = {}
        text_col = "question_text" if "question_text" in key_df.columns else ("question" if "question" in key_df.columns else None)
        has_options = "options" in key_df.columns
        opt_cols = [c for c in ["option_a", "option_b", "option_c", "option_d", "option_e"] if c in key_df.columns]
        for _, row in key_df.iterrows():
            qid = row["question_id"]
            info: Dict[str, Any] = {"correct": answer_key[qid]}
            if qid in topic_tags:
                info["topic_tag"] = topic_tags[qid]
            if text_col and pd.notna(row[text_col]):
                info["text"] = str(row[text_col]).strip()
            if has_options and pd.notna(row["options"]):
                info["options"] = str(row["options"]).strip()
            elif opt_cols:
                opts = [f"{c[-1].upper()}: {str(row[c]).strip()}" for c in opt_cols if pd.notna(row[c])]
                if opts:
                    info["options"] = " | ".join(opts)
            question_texts[qid] = info

        # Pivot to choice matrix
        choice_matrix = resp_df.pivot(index="student_id", columns="question_id", values="selected_option")

        # Ensure all questions in answer_key are present
        for q in key_df["question_id"]:
            if q not in choice_matrix.columns:
                choice_matrix[q] = np.nan

        # Sort columns according to answer_key order
        question_ids = list(key_df["question_id"])
        choice_matrix = choice_matrix[question_ids]
        student_ids = list(choice_matrix.index)

        # Compute 0/1 response matrix
        response_matrix = pd.DataFrame(index=student_ids, columns=question_ids, dtype=int)
        for q in question_ids:
            correct_opt = answer_key[q]
            response_matrix[q] = (choice_matrix[q] == correct_opt).astype(int)

        return ExamDataset(
            student_ids=student_ids,
            question_ids=question_ids,
            response_matrix=response_matrix,
            choice_matrix=choice_matrix,
            answer_key=answer_key,
            topic_tags=topic_tags,
            question_texts=question_texts
        )

    @staticmethod
    def load_from_canvas_csv(canvas_csv_path: str, answer_key_path: Optional[str] = None) -> ExamDataset:
        """
        Imports a Canvas Quiz 'Student Analysis' CSV export.
        Supports optional answer_key.csv; otherwise infers correct options from Canvas score columns.
        """
        df = pd.read_csv(canvas_csv_path)
        if df.empty:
            raise ValueError("Canvas CSV is empty.")

        # Identify student ID column
        id_col = next((c for c in ["sis_id", "id", "student_id", "name"] if c in [x.lower() for x in df.columns]), None)
        if id_col is None:
            student_ids = [f"Student_{i+1:03d}" for i in range(len(df))]
        else:
            actual_col = next(c for c in df.columns if c.lower() == id_col)
            student_ids = df[actual_col].astype(str).str.strip().tolist()

        # Canvas question columns typically match '<digits>: <question text>'
        q_cols = [c for c in df.columns if re.match(r"^\d+\s*:", str(c).strip())]
        if not q_cols:
            raise ValueError("No Canvas question columns found (expected '<id>: <question text>').")

        ext_key: Dict[str, str] = {}
        if answer_key_path and os.path.isfile(answer_key_path):
            kdf = pd.read_csv(answer_key_path)
            kdf.columns = [c.strip().lower() for c in kdf.columns]
            ext_key = dict(zip(kdf["question_id"].astype(str).str.strip(), kdf["correct_option"].astype(str).str.strip().str.upper()))

        question_ids: List[str] = []
        choice_data: Dict[str, List[str]] = {}
        resp_data: Dict[str, List[int]] = {}
        answer_key: Dict[str, str] = {}
        question_texts: Dict[str, Dict[str, Any]] = {}

        cols_list = list(df.columns)
        for idx, q_col in enumerate(q_cols):
            qid = f"Q{idx+1:02d}"
            question_ids.append(qid)
            q_text = str(q_col).split(":", 1)[1].strip()
            raw_vals = df[q_col].fillna("").astype(str).str.strip().tolist()

            # Map distinct text answers to A/B/C/D if they are not already single letters
            is_single_letter = all(v == "" or len(v) == 1 for v in raw_vals)
            if is_single_letter:
                mapped_vals = [v.upper() if v else "BLANK" for v in raw_vals]
            else:
                unique_opts = sorted(set(v for v in raw_vals if v))
                opt_map = {val: chr(65 + (i % 26)) for i, val in enumerate(unique_opts)}
                mapped_vals = [opt_map.get(v, "BLANK") for v in raw_vals]

            choice_data[qid] = mapped_vals

            # Check for adjacent Canvas score column
            col_pos = cols_list.index(q_col)
            score_vals: Optional[List[int]] = None
            if col_pos + 1 < len(cols_list):
                next_col = cols_list[col_pos + 1]
                if not re.match(r"^\d+\s*:", str(next_col).strip()):
                    numeric_next = pd.to_numeric(df[next_col], errors="coerce")
                    if numeric_next.notna().sum() > 0:
                        score_vals = (numeric_next.fillna(0) > 0).astype(int).tolist()

            if qid in ext_key:
                corr = ext_key[qid]
                resp_data[qid] = [1 if c == corr else 0 for c in mapped_vals]
            elif score_vals is not None:
                # Infer correct option as the most frequent choice among rows with score > 0
                corr_choices = [c for c, sc in zip(mapped_vals, score_vals) if sc == 1 and c != "BLANK"]
                corr = max(set(corr_choices), key=corr_choices.count) if corr_choices else "A"
                resp_data[qid] = score_vals
            else:
                corr = max(set(mapped_vals), key=mapped_vals.count)
                resp_data[qid] = [1 if c == corr else 0 for c in mapped_vals]

            answer_key[qid] = corr
            question_texts[qid] = {"text": q_text, "correct": corr}

        choice_matrix = pd.DataFrame(choice_data, index=student_ids)
        response_matrix = pd.DataFrame(resp_data, index=student_ids)
        return ExamDataset(
            student_ids=student_ids,
            question_ids=question_ids,
            response_matrix=response_matrix,
            choice_matrix=choice_matrix,
            answer_key=answer_key,
            topic_tags={},
            question_texts=question_texts,
        )

    @staticmethod
    def load_from_gradescope_csv(gradescope_csv_path: str, answer_key_path: Optional[str] = None) -> ExamDataset:
        """
        Imports a Gradescope Bubble Sheet / Exam CSV export.
        Detects Q1/Q2/... or 'Question 1' columns and optional 'Answer Key' row.
        """
        df = pd.read_csv(gradescope_csv_path)
        if df.empty:
            raise ValueError("Gradescope CSV is empty.")

        col_lower = {c.lower().strip(): c for c in df.columns}
        id_col = next((col_lower[k] for k in ["sid", "student id", "student_id", "email", "name"] if k in col_lower), None)

        # Find question response columns (Q1, Q2, Question 1, Question 1 Response, etc.)
        q_cols = [
            c for c in df.columns
            if re.match(r"^(q|question)\s*\d+(\s+response)?$", str(c).strip(), re.IGNORECASE)
        ]
        if not q_cols:
            raise ValueError("No Gradescope question columns found (expected Q1, Q2, or Question 1).")

        ext_key: Dict[str, str] = {}
        if answer_key_path and os.path.isfile(answer_key_path):
            kdf = pd.read_csv(answer_key_path)
            kdf.columns = [c.strip().lower() for c in kdf.columns]
            ext_key = dict(zip(kdf["question_id"].astype(str).str.strip(), kdf["correct_option"].astype(str).str.strip().str.upper()))

        # Check if a row is the Answer Key row
        key_row_idx = None
        if id_col:
            mask = df[id_col].astype(str).str.strip().str.lower().isin(["answer key", "key", "correct"])
            if mask.any():
                key_row_idx = df[mask].index[0]

        student_df = df.drop(index=[key_row_idx]) if key_row_idx is not None else df
        student_ids = (
            student_df[id_col].astype(str).str.strip().tolist()
            if id_col
            else [f"Student_{i+1:03d}" for i in range(len(student_df))]
        )

        question_ids: List[str] = []
        choice_data: Dict[str, List[str]] = {}
        resp_data: Dict[str, List[int]] = {}
        answer_key: Dict[str, str] = {}
        question_texts: Dict[str, Dict[str, Any]] = {}

        for idx, q_col in enumerate(q_cols):
            qid = f"Q{idx+1:02d}"
            question_ids.append(qid)
            vals = student_df[q_col].fillna("").astype(str).str.strip().str.upper().tolist()
            vals = [v[0] if v else "BLANK" for v in vals]
            choice_data[qid] = vals

            if qid in ext_key:
                corr = ext_key[qid]
            elif key_row_idx is not None:
                raw_k = str(df.loc[key_row_idx, q_col]).strip().upper()
                corr = raw_k[0] if raw_k else "A"
            else:
                non_blank = [v for v in vals if v != "BLANK"]
                corr = max(set(non_blank), key=non_blank.count) if non_blank else "A"

            answer_key[qid] = corr
            resp_data[qid] = [1 if v == corr else 0 for v in vals]
            question_texts[qid] = {"correct": corr}

        return ExamDataset(
            student_ids=student_ids,
            question_ids=question_ids,
            response_matrix=pd.DataFrame(resp_data, index=student_ids),
            choice_matrix=pd.DataFrame(choice_data, index=student_ids),
            answer_key=answer_key,
            topic_tags={},
            question_texts=question_texts,
        )

    @staticmethod
    def load_from_eedi_or_ednet(csv_path: str, format_type: str = "eedi") -> ExamDataset:
        """
        Loads real-world benchmark CSVs in Eedi (NeurIPS 2020) or EdNet-KT1 format.
        - Eedi: UserId, QuestionId, AnswerValue, CorrectAnswer
        - EdNet: user_id (or student_id), question_id, user_answer, correct_answer
        """
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        if format_type == "eedi":
            u_col, q_col, a_col, k_col = "userid", "questionid", "answervalue", "correctanswer"
        else:
            u_col = "user_id" if "user_id" in df.columns else "student_id"
            q_col, a_col, k_col = "question_id", "user_answer", "correct_answer"

        for col in [u_col, q_col, a_col, k_col]:
            if col not in df.columns:
                raise ValueError(f"Missing column '{col}' for {format_type} format.")

        df[u_col] = df[u_col].astype(str).str.strip()
        df[q_col] = df[q_col].astype(str).str.strip()
        df[a_col] = df[a_col].astype(str).str.strip().str.upper()
        df[k_col] = df[k_col].astype(str).str.strip().str.upper()

        answer_key = dict(zip(df[q_col], df[k_col]))
        question_ids = list(dict.fromkeys(df[q_col].tolist()))
        choice_matrix = df.pivot_table(index=u_col, columns=q_col, values=a_col, aggfunc="first")[question_ids]
        student_ids = list(choice_matrix.index)
        response_matrix = pd.DataFrame(index=student_ids, columns=question_ids, dtype=int)
        for q in question_ids:
            response_matrix[q] = (choice_matrix[q] == answer_key[q]).astype(int)

        return ExamDataset(
            student_ids=student_ids,
            question_ids=question_ids,
            response_matrix=response_matrix,
            choice_matrix=choice_matrix,
            answer_key=answer_key,
            topic_tags={},
            question_texts={q: {"correct": answer_key[q]} for q in question_ids},
        )

    @staticmethod
    def load_lsat6_benchmark() -> ExamDataset:
        """
        Loads the classic LSAT6 psychometric response matrix (1,000 examinees x 5 items)
        using the published Bock & Lieberman (1970) response pattern frequencies.
        """
        patterns = [
            ("00000", 3), ("00001", 6), ("00010", 2), ("00011", 11),
            ("00100", 1), ("00101", 1), ("00110", 3), ("00111", 4),
            ("01000", 1), ("01001", 8), ("01011", 16), ("01101", 3),
            ("01110", 2), ("01111", 15), ("10000", 10), ("10001", 29),
            ("10010", 14), ("10011", 81), ("10100", 3), ("10101", 28),
            ("10110", 15), ("10111", 80), ("11000", 16), ("11001", 56),
            ("11010", 21), ("11011", 173), ("11100", 11), ("11101", 61),
            ("11110", 28), ("11111", 298),
        ]
        # Remainder to total 1,000 examinees
        total_so_far = sum(cnt for _, cnt in patterns)
        if total_so_far < 1000:
            patterns.append(("01010", 1000 - total_so_far))

        question_ids = ["Q01", "Q02", "Q03", "Q04", "Q05"]
        answer_key = {q: "A" for q in question_ids}
        resp_rows = []
        choice_rows = []
        student_ids = []
        idx = 1
        for pat, count in patterns:
            for _ in range(count):
                student_ids.append(f"LSAT_{idx:04d}")
                bits = [int(ch) for ch in pat]
                resp_rows.append(bits)
                choice_rows.append(["A" if b == 1 else "B" for b in bits])
                idx += 1

        return ExamDataset(
            student_ids=student_ids,
            question_ids=question_ids,
            response_matrix=pd.DataFrame(resp_rows, index=student_ids, columns=question_ids),
            choice_matrix=pd.DataFrame(choice_rows, index=student_ids, columns=question_ids),
            answer_key=answer_key,
            topic_tags={},
            question_texts={
                q: {"text": f"LSAT Section Item {i+1}", "correct": "A"}
                for i, q in enumerate(question_ids)
            },
        )

    @staticmethod
    def generate_synthetic_exam(
        num_students: int = 350,
        num_questions: int = 24,
        seed: int = 42
    ) -> Tuple[ExamDataset, Dict[str, Any]]:
        """
        Generates realistic exam data with:
        - 4 distinct Concept Modules (Prerequisite chain: Mod1 -> Mod2 -> Mod4, Mod1 -> Mod3 -> Mod4)
        - Mutually implying questions within modules forming natural Strongly Connected Components (SCCs)
        - Specific distractor traps tied to classic misconceptions (e.g., sign reversal, formula confusion)
        """
        np.random.seed(seed)
        student_ids = [f"Student_{i+1:03d}" for i in range(num_students)]
        question_ids = [f"Q{i+1:02d}" for i in range(num_questions)]

        # Define 4 concept modules
        # Mod A (Basics): Q01 - Q06
        # Mod B (Intermediate Algebra): Q07 - Q12
        # Mod C (Intermediate Geometry/Logic): Q13 - Q18
        # Mod D (Advanced Multi-step Synthesis): Q19 - Q24
        topics = {}
        for i, q in enumerate(question_ids):
            if i < 6:
                topics[q] = "Foundations"
            elif i < 12:
                topics[q] = "Algebra"
            elif i < 18:
                topics[q] = "Geometry_Logic"
            else:
                topics[q] = "Advanced_Synthesis"

        # Correct answers
        options = ["A", "B", "C", "D"]
        answer_key = {q: options[i % 4] for i, q in enumerate(question_ids)}

        # Define student latent abilities: normal distribution + subgroup with specific distractor bias
        # theta_foundations, theta_algebra, theta_geom, theta_adv
        base_ability = np.random.normal(0.0, 1.0, num_students)
        has_sign_misconception = np.random.binomial(1, 0.35, num_students) # Trapped by Distractor B on Algebra/Adv
        has_formula_confusion = np.random.binomial(1, 0.30, num_students) # Trapped by Distractor C on Geometry

        resp_mat = np.zeros((num_students, num_questions), dtype=int)
        choice_mat = np.empty((num_students, num_questions), dtype=object)

        # Question difficulties
        q_difficulties = np.linspace(-1.5, 1.8, num_questions)

        for s_idx in range(num_students):
            # Mastery hierarchy:
            # Skill 1 (Foundations)
            m1 = base_ability[s_idx] + np.random.normal(0, 0.3)
            # Skill 2 depends on Skill 1
            m2 = 0.7 * m1 + np.random.normal(0, 0.4)
            # Skill 3 depends on Skill 1
            m3 = 0.65 * m1 + np.random.normal(0, 0.4)
            # Skill 4 depends on Skill 2 & Skill 3
            m4 = 0.5 * m2 + 0.5 * m3 + np.random.normal(0, 0.4) - 0.5

            mastery = [m1] * 6 + [m2] * 6 + [m3] * 6 + [m4] * 6

            for q_idx, q in enumerate(question_ids):
                b = q_difficulties[q_idx]
                prob = 1.0 / (1.0 + np.exp(-(mastery[q_idx] - b)))
                # Mutual implication within sub-clusters (e.g. Q01 & Q02; Q07 & Q08; Q13 & Q14; Q19 & Q20)
                if q_idx % 2 == 1:
                    prev_correct = resp_mat[s_idx, q_idx - 1]
                    # Strong coupling
                    prob = 0.88 * prev_correct + 0.12 * prob

                is_correct = np.random.binomial(1, np.clip(prob, 0.05, 0.98))
                resp_mat[s_idx, q_idx] = is_correct

                corr = answer_key[q]
                if is_correct:
                    choice_mat[s_idx, q_idx] = corr
                else:
                    # Distractor selection with systematic misconceptions
                    distractors = [opt for opt in options if opt != corr]
                    if (q_idx in [6, 7, 8, 18, 19]) and has_sign_misconception[s_idx]:
                        # Systematic distractor trap 'B' (or first available)
                        chosen = 'B' if 'B' in distractors else distractors[0]
                    elif (q_idx in [12, 13, 14, 20, 21]) and has_formula_confusion[s_idx]:
                        chosen = 'C' if 'C' in distractors else distractors[0]
                    else:
                        chosen = np.random.choice(distractors)
                    choice_mat[s_idx, q_idx] = chosen

        resp_df = pd.DataFrame(resp_mat, index=student_ids, columns=question_ids)
        choice_df = pd.DataFrame(choice_mat, index=student_ids, columns=question_ids)

        question_texts = {
            q: {
                "topic_tag": topics[q],
                "correct": answer_key[q],
            }
            for q in question_ids
        }

        dataset = ExamDataset(
            student_ids=student_ids,
            question_ids=question_ids,
            response_matrix=resp_df,
            choice_matrix=choice_df,
            answer_key=answer_key,
            topic_tags=topics,
            question_texts=question_texts
        )

        metadata = {
            "num_students": num_students,
            "num_questions": num_questions,
            "ground_truth_modules": ["Foundations", "Algebra", "Geometry_Logic", "Advanced_Synthesis"],
            "planted_misconceptions": [
                "Sign Misconception (Distractor B on Algebra/Synthesis)",
                "Formula Confusion (Distractor C on Geometry/Synthesis)"
            ]
        }
        return dataset, metadata


# ============================================================================
# 2. ASSOCIATION RULE MINING (QUESTION & DISTRACTOR LEVELS)
# ============================================================================

@dataclass
class AssociationRule:
    antecedent: Tuple[str, ...]
    consequent: Tuple[str, ...]
    support: float
    confidence: float
    lift: float
    conviction: float
    rule_type: str # 'question_mastery', 'question_error', or 'distractor_misconception'

    def __repr__(self) -> str:
        ante_str = ", ".join(self.antecedent)
        cons_str = ", ".join(self.consequent)
        return (f"[{self.rule_type}] {{{ante_str}}} => {{{cons_str}}} "
                f"(Supp: {self.support:.3f}, Conf: {self.confidence:.3f}, Lift: {self.lift:.2f})")


class AssociationRuleEngine:
    """
    Mines association rules for:
    1. Question-level co-mastery (getting Q_i right => getting Q_j right)
    2. Question-level co-errors (missing Q_i => missing Q_j)
    3. Distractor-level misconceptions ({Q4_B, Q9_A} => {Q15_D})
    """

    @staticmethod
    def _apriori_frequent_itemsets(
        transactions: List[Set[str]],
        min_support: float,
        max_len: int = 3
    ) -> Dict[Tuple[str, ...], float]:
        """Fast frequent itemset mining using prefix-join Apriori candidate generation."""
        n_trans = len(transactions)
        if n_trans == 0:
            return {}

        # 1-itemsets
        item_counts: Dict[str, int] = {}
        for t in transactions:
            for item in t:
                item_counts[item] = item_counts.get(item, 0) + 1

        frequent_itemsets: Dict[Tuple[str, ...], float] = {}
        current_level: List[Tuple[str, ...]] = []

        for item, count in item_counts.items():
            supp = count / n_trans
            if supp >= min_support:
                itemset = (item,)
                frequent_itemsets[itemset] = supp
                current_level.append(itemset)

        current_level.sort()
        k = 2

        while current_level and k <= max_len:
            candidates: Set[Tuple[str, ...]] = set()
            len_level = len(current_level)

            # Classic Apriori join: match itemsets sharing the first (k - 2) items
            for i in range(len_level):
                for j in range(i + 1, len_level):
                    itemset1 = current_level[i]
                    itemset2 = current_level[j]
                    if itemset1[: k - 2] == itemset2[: k - 2]:
                        cand = tuple(sorted(set(itemset1) | set(itemset2)))
                        # Pruning check: all (k-1) subsets must be frequent
                        all_subsets_freq = True
                        for sub in combinations(cand, k - 1):
                            if sub not in frequent_itemsets:
                                all_subsets_freq = False
                                break
                        if all_subsets_freq:
                            candidates.add(cand)
                    else:
                        break

            if not candidates:
                break

            # Count support across transactions
            candidate_counts: Dict[Tuple[str, ...], int] = {c: 0 for c in candidates}
            for t in transactions:
                for cand in candidates:
                    if set(cand).issubset(t):
                        candidate_counts[cand] += 1

            next_level: List[Tuple[str, ...]] = []
            for cand, count in candidate_counts.items():
                supp = count / n_trans
                if supp >= min_support:
                    frequent_itemsets[cand] = supp
                    next_level.append(cand)

            next_level.sort()
            current_level = next_level
            k += 1

        return frequent_itemsets

    @classmethod
    def mine_rules(
        cls,
        transactions: List[Set[str]],
        min_support: float = 0.08,
        min_confidence: float = 0.60,
        min_lift: float = 1.15,
        max_len: int = 3,
        rule_type: str = "general"
    ) -> List[AssociationRule]:
        """Extracts association rules from transactions with lift & conviction metrics."""
        frequent_itemsets = cls._apriori_frequent_itemsets(transactions, min_support, max_len=max_len)
        rules: List[AssociationRule] = []
        n_trans = len(transactions)
        if n_trans == 0:
            return rules

        for itemset, supp_both in frequent_itemsets.items():
            if len(itemset) < 2:
                continue

            # Evaluate each non-empty proper antecedent
            for r in range(1, len(itemset)):
                for ante in combinations(itemset, r):
                    cons = tuple(sorted(set(itemset) - set(ante)))
                    supp_ante = frequent_itemsets.get(ante)
                    supp_cons = frequent_itemsets.get(cons)

                    if not supp_ante or not supp_cons:
                        continue

                    conf = supp_both / supp_ante
                    if conf < min_confidence:
                        continue

                    lift = conf / supp_cons
                    if lift < min_lift:
                        continue

                    # Conviction: (1 - supp_cons) / (1 - conf)
                    if conf >= 0.9999:
                        conviction = float("inf")
                    else:
                        conviction = (1.0 - supp_cons) / (1.0 - conf)

                    rules.append(AssociationRule(
                        antecedent=ante,
                        consequent=cons,
                        support=supp_both,
                        confidence=conf,
                        lift=lift,
                        conviction=conviction,
                        rule_type=rule_type
                    ))

        # Sort rules descending by lift, then confidence
        rules.sort(key=lambda r: (r.lift, r.confidence), reverse=True)
        return rules

    @classmethod
    def mine_question_rules(
        cls,
        dataset: ExamDataset,
        mode: str = "mastery", # 'mastery' (1) or 'error' (0)
        min_support: float = 0.15,
        min_confidence: float = 0.65,
        min_lift: float = 1.15
    ) -> List[AssociationRule]:
        """Mines rules across questions (e.g. Q1 right => Q2 right, or Q5 wrong => Q8 wrong)."""
        transactions: List[Set[str]] = []
        for s in dataset.student_ids:
            row = dataset.response_matrix.loc[s]
            if mode == "mastery":
                t = {f"{q}_Correct" for q in dataset.question_ids if row[q] == 1}
            else:
                t = {f"{q}_Missed" for q in dataset.question_ids if row[q] == 0}
            transactions.append(t)

        return cls.mine_rules(
            transactions=transactions,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            rule_type=f"question_{mode}"
        )

    @classmethod
    def mine_distractor_misconceptions(
        cls,
        dataset: ExamDataset,
        min_support: float = 0.05,
        min_confidence: float = 0.50,
        min_lift: float = 1.30
    ) -> List[AssociationRule]:
        """
        Mines transactions of specific distractors picked by students.
        E.g. Q4_Option_B, Q9_Option_A => Q15_Option_D.
        Filters out correct answers so only true distractors / misconceptions are mined.
        """
        transactions: List[Set[str]] = []
        for s in dataset.student_ids:
            t = set()
            for q in dataset.question_ids:
                chosen = dataset.choice_matrix.loc[s, q]
                correct = dataset.answer_key[q]
                if pd.notna(chosen) and chosen != correct:
                    t.add(f"{q}_Opt_{chosen}")
            transactions.append(t)

        return cls.mine_rules(
            transactions=transactions,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            rule_type="distractor_misconception"
        )


# ============================================================================
# 3. DIRECTED IMPLICATION GRAPH & STRONGLY CONNECTED COMPONENTS (SCCs)
# ============================================================================

@dataclass
class MicroSkillSCC:
    scc_id: str
    questions: List[str]
    topic_summary: str
    difficulty_mean: float
    mastery_rate: float
    dag_tier: int = 1
    inferred_misconception: Optional[str] = None


class SCCTopicAutoLabeler:
    """
    Infers topics and misconceptions for SCCs when human-provided topic tags are absent.
    Uses:
    1. Graph Prerequisite Depth (DAG tiers: Foundations -> Intermediate -> Advanced Synthesis)
    2. Empirical Distractor Association Rules (identifying systematic traps)
    3. LLM Prompt Synthesis (ready to send to GPT/Claude/Gemini to label the exact micro-skill)
    """

    @staticmethod
    def infer_heuristic_label(
        scc_id: str,
        questions: List[str],
        mastery_rate: float,
        dag_tier: int,
        dominant_distractor_rule: Optional[AssociationRule] = None
    ) -> Tuple[str, str]:
        """Infers a descriptive topic label and misconception profile without manual tags."""
        if dag_tier == 1:
            tier_name = "Core Foundations"
        elif dag_tier == 2:
            tier_name = "Intermediate Application"
        elif dag_tier == 3:
            tier_name = "Advanced Analysis"
        else:
            tier_name = f"Tier-{dag_tier} Synthesis"

        diff_str = "High Mastery" if mastery_rate > 0.70 else ("Moderate" if mastery_rate > 0.40 else "High Difficulty")
        topic_summary = f"{tier_name} ({diff_str}) [{', '.join(questions)}]"

        if dominant_distractor_rule:
            ante = ", ".join(dominant_distractor_rule.antecedent)
            cons = ", ".join(dominant_distractor_rule.consequent)
            misconception = (f"Dominant Misconception Trap: {{{ante}}} => {{{cons}}} "
                             f"(Lift: {dominant_distractor_rule.lift:.2f}x)")
        else:
            misconception = "Independent error distribution (no dominant systematic distractor trap)."

        return topic_summary, misconception

    @staticmethod
    def generate_llm_prompt(
        scc: MicroSkillSCC,
        questions_text: Optional[Dict[str, Dict[str, Any]]] = None,
        distractor_rules: Optional[List[AssociationRule]] = None
    ) -> str:
        """
        Generates an optimized prompt for an LLM (GPT-4, Claude, Gemini) to auto-label the SCC
        and explain the exact cognitive micro-skill and distractor misconception.
        """
        prompt = [
            "You are an expert psychometrician and curriculum designer.",
            f"An empirical statistical analysis (implication, lift, and association) grouped the following exam questions into a Strongly Connected Component ({scc.scc_id}) without relying on pre-labeled topics:",
            f"Questions: {', '.join(scc.questions)}",
            f"Prerequisite Hierarchy Tier: Tier {scc.dag_tier}",
            f"Student Mastery Rate: {scc.mastery_rate*100:.1f}% (Difficulty: {scc.difficulty_mean:.2f})",
            "",
            "Because these questions mutually imply each other with positive statistical association,",
            "they measure a shared underlying concept or micro-skill. Read the question wording and options below and summarize that shared skill as a concise topic title."
        ]

        if questions_text:
            prompt.append("\nQuestion Context:")
            for q in scc.questions:
                q_info = questions_text.get(q, {})
                parts = [f"Question {q}"]
                if q_info.get("topic_tag"):
                    parts.append(f"Topic Tag: {q_info['topic_tag']}")
                if q_info.get("text"):
                    parts.append(f"Prompt: {q_info['text']}")
                if q_info.get("options"):
                    parts.append(f"Options: {q_info['options']}")
                if q_info.get("correct"):
                    parts.append(f"Correct Answer: {q_info['correct']}")
                prompt.append("- " + " | ".join(parts))

        if distractor_rules:
            relevant_rules = [
                r for r in distractor_rules
                if any(q in str(r.antecedent) or q in str(r.consequent) for q in scc.questions)
            ]
            if relevant_rules:
                prompt.append("\nMined Distractor Association Rules for this SCC:")
                for r in relevant_rules[:3]:
                    prompt.append(f"- {{{', '.join(r.antecedent)}}} => {{{', '.join(r.consequent)}}} (Lift: {r.lift:.2f}x)")

        prompt.append("\nPlease output a JSON response with:")
        prompt.append('{\n  "micro_skill_name": "Concise 3-5 word concept title",')
        prompt.append('  "cognitive_depth": "Recall / Application / Multi-step Synthesis",')
        prompt.append('  "diagnosed_misconception": "Explanation of the root mental bug causing wrong distractor choices",')
        prompt.append('  "remediation_guidance": "1-2 sentence recommendation for the student to resolve it"\n}')
        return "\n".join(prompt)

    @classmethod
    def call_llm(
        cls,
        prompt: str,
        api_key: Optional[str] = None,
        provider: str = "auto"
    ) -> Dict[str, Any]:
        """
        Executes the prompt against an LLM (Gemini, OpenAI, or local/offline synthesizer).
        Uses Python urllib for zero extra dependencies.
        """
        import urllib.request
        import urllib.error

        # Load .env from workspace if present
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        if os.path.isfile(env_path):
            with open(env_path, "r") as ef:
                for line in ef:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

        openai_key = api_key or os.environ.get("OPENAI_API_KEY")
        gemini_key = api_key or os.environ.get("GEMINI_API_KEY")

        # 1. Gemini API
        if (provider in ["gemini", "auto"]) and gemini_key:
            import time as _time
            for _attempt in range(4):
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={gemini_key}"
                    headers = {"Content-Type": "application/json"}
                    data = json.dumps({
                        "contents": [{"parts": [{"text": prompt + "\nRespond with valid JSON only."}]}],
                        "generationConfig": {"response_mime_type": "application/json"}
                    }).encode("utf-8")
                    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=20) as response:
                        res = json.loads(response.read().decode("utf-8"))
                        text = res["candidates"][0]["content"]["parts"][0]["text"]
                        return json.loads(text)
                except urllib.error.HTTPError as e:
                    if e.code == 429 and _attempt < 3:
                        wait = 2 ** (_attempt + 1)
                        print(f"  [Notice] Gemini 429 rate-limit; retrying in {wait}s (attempt {_attempt+1}/4)...")
                        _time.sleep(wait)
                        continue
                    print(f"  [Notice] Gemini API call skipped/failed ({e}), using embedded semantic synthesizer.")
                    break
                except Exception as e:
                    print(f"  [Notice] Gemini API call skipped/failed ({e}), using embedded semantic synthesizer.")
                    break

        # 2. OpenAI API
        if (provider in ["openai", "auto"]) and openai_key:
            try:
                url = "https://api.openai.com/v1/chat/completions"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}"
                }
                data = json.dumps({
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "You are a psychometric curriculum expert. Output valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    "response_format": {"type": "json_object"}
                }).encode("utf-8")
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=12) as response:
                    res = json.loads(response.read().decode("utf-8"))
                    text = res["choices"][0]["message"]["content"]
                    return json.loads(text)
            except Exception as e:
                print(f"  [Notice] OpenAI API call skipped/failed ({e}), using embedded semantic synthesizer.")

        # 3. Content-Aware Offline Fallback (Zero-API Key Mode)
        if not gemini_key and not openai_key:
            print("  [Notice] No GEMINI_API_KEY or OPENAI_API_KEY found; using offline content-aware fallback.")
        lines = prompt.splitlines()
        tier_line = next((l for l in lines if "Tier:" in l or "Hierarchy Tier:" in l), "Tier 1")
        tier_num = 1
        for ch in tier_line:
            if ch.isdigit():
                tier_num = int(ch)
                break

        # Extract actual question prompts / topic tags if present
        q_prompts = []
        q_tags = []
        for l in lines:
            m_p = re.search(r"Prompt:\s*([^|]+)", l)
            if m_p:
                q_prompts.append(m_p.group(1).strip())
            m_t = re.search(r"Topic Tag:\s*([^|]+)", l)
            if m_t:
                q_tags.append(m_t.group(1).strip())

        rule_lines = [l.strip("- ").strip() for l in lines if "=>" in l]
        if q_tags:
            skill = f"{q_tags[0]} (Tier {tier_num})"
        elif q_prompts:
            snippet = re.sub(r"\s*\(tags:.*?\)", "", q_prompts[0]).strip()
            skill = snippet[:36] + ("…" if len(snippet) > 36 else "")
        else:
            skill = f"Tier {tier_num} Skill"

        depth = "Foundational" if tier_num == 1 else ("Intermediate Application" if tier_num == 2 else "Advanced Synthesis")
        misc = f"Dominant distractor pattern: {rule_lines[0]}" if rule_lines else "No dominant distractor rule detected (offline fallback; set GEMINI_API_KEY for LLM diagnosis)."
        remed = f"Review the underlying concept for Tier {tier_num} items before advancing."

        return {
            "micro_skill_name": skill,
            "cognitive_depth": depth,
            "diagnosed_misconception": misc,
            "remediation_guidance": remed
        }

    @classmethod
    def label_all_sccs(
        cls,
        scc_list: List[MicroSkillSCC],
        distractor_rules: List[AssociationRule],
        questions_text: Optional[Dict[str, Dict[str, Any]]] = None,
        api_key: Optional[str] = None,
        provider: str = "auto"
    ) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
        """
        Runs the LLM prompt for every SCC in the exam.
        Returns:
          1. scc_titles: dict[scc_id -> title]
          2. scc_metadata: dict[scc_id -> {micro_skill_name, cognitive_depth, diagnosed_misconception, remediation_guidance}]
        """
        scc_titles: Dict[str, str] = {}
        scc_metadata: Dict[str, Dict[str, Any]] = {}

        import time as _time
        for _scc_i, scc in enumerate(scc_list):
            if _scc_i > 0:
                _time.sleep(0.5)  # Rate-limit guard: avoid 429 Too Many Requests
            prompt = cls.generate_llm_prompt(scc, questions_text=questions_text, distractor_rules=distractor_rules)
            llm_res = cls.call_llm(prompt, api_key=api_key, provider=provider)

            title = llm_res.get("micro_skill_name", f"Micro-Skill ({', '.join(scc.questions)})")
            scc_titles[scc.scc_id] = title
            scc_metadata[scc.scc_id] = llm_res

            # Update the SCC in place
            scc.topic_summary = f"{title} [{', '.join(scc.questions)}]"
            scc.inferred_misconception = llm_res.get("diagnosed_misconception")

        return scc_titles, scc_metadata


@dataclass
class ImplicationGraphResult:
    tau: float
    implication_matrix: pd.DataFrame
    raw_graph: nx.DiGraph
    scc_list: List[MicroSkillSCC]
    condensed_dag: nx.DiGraph
    topological_order: List[str] # List of scc_ids
    mermaid_diagram: str


class ImplicationGraphEngine:
    """
    Constructs the prerequisite graph from static exam responses via Knowledge Space Theory.
    Identifies Strongly Connected Components (SCCs) representing tightly coupled micro-skills,
    and condenses them into a clean Directed Acyclic Graph (DAG).
    """

    @staticmethod
    def auto_tune_tau(response_matrix: pd.DataFrame) -> float:
        """
        Dynamically adjusts tau (implication threshold) based on overall test score and variance.
        If test is easy/high scoring, tau needs to be higher (e.g. 0.88-0.92) to avoid false prerequisite edges.
        If test is hard, tau can be calibrated around 0.78-0.85.
        """
        mean_score = response_matrix.values.mean()
        if mean_score > 0.75:
            return 0.88
        elif mean_score > 0.60:
            return 0.84
        elif mean_score > 0.40:
            return 0.80
        else:
            return 0.76

    @classmethod
    def build_implication_graph(
        cls,
        dataset: ExamDataset,
        tau: Optional[float] = None,
        asymmetry_delta: float = 0.08,
        min_lift: float = 1.05,
        min_association: float = 0.05
    ) -> ImplicationGraphResult:
        """
        Calculates P(Q_i = 1 | Q_j = 1), Lift, and Phi association for all question pairs.
        Q_i is considered a prerequisite of Q_j (Q_i -> Q_j) if:
          - P(Q_i = 1 | Q_j = 1) >= tau
          - Lift(Q_i, Q_j) = P(Q_i = 1 | Q_j = 1) / P(Q_i = 1) >= min_lift
          - Phi association(Q_i, Q_j) >= min_association
          - and P(Q_i = 1 | Q_j = 1) > P(Q_j = 1 | Q_i = 1) + asymmetry_delta
        Mutual implications (where both >= tau with positive lift/association) form SCCs.
        """
        R = dataset.response_matrix.values # N x M
        N, M = R.shape
        q_ids = dataset.question_ids

        if tau is None:
            tau = cls.auto_tune_tau(dataset.response_matrix)

        # Count individual correct answers & base rates P(Q_i = 1)
        correct_counts = R.sum(axis=0) # shape (M,)
        base_rates = correct_counts / max(N, 1)

        # Compute pairwise co-occurrence matrix: C[i, j] = count(Q_i=1 and Q_j=1)
        co_counts = R.T @ R # M x M

        # Conditional probability matrix: P[i, j] = P(Q_i = 1 | Q_j = 1) = C[i, j] / count(Q_j)
        cond_prob = np.zeros((M, M), dtype=float)
        lift_mat = np.zeros((M, M), dtype=float)
        phi_mat = np.zeros((M, M), dtype=float)
        for i in range(M):
            for j in range(M):
                if correct_counts[j] > 0:
                    p_ij_cond = co_counts[i, j] / correct_counts[j]
                    cond_prob[i, j] = p_ij_cond
                    if base_rates[i] > 0:
                        lift_mat[i, j] = p_ij_cond / base_rates[i]
                # Phi correlation (statistical association between binary items)
                p_joint = co_counts[i, j] / max(N, 1)
                denom = np.sqrt(base_rates[i] * (1.0 - base_rates[i]) * base_rates[j] * (1.0 - base_rates[j]))
                if denom > 0:
                    phi_mat[i, j] = (p_joint - base_rates[i] * base_rates[j]) / denom

        prob_df = pd.DataFrame(cond_prob, index=q_ids, columns=q_ids)

        # Build directed graph
        G = nx.DiGraph()
        for q in q_ids:
            G.add_node(q)

        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                p_i_given_j = cond_prob[i, j] # P(Q_i=1 | Q_j=1)
                p_j_given_i = cond_prob[j, i] # P(Q_j=1 | Q_i=1)
                lift_ij = lift_mat[i, j]
                phi_ij = phi_mat[i, j]

                # Require both high conditional mastery AND positive statistical lift/association
                if p_i_given_j >= tau and lift_ij >= min_lift and phi_ij >= min_association:
                    # If mutual implication (both high with positive association) -> mutual edge to trigger SCC
                    if p_j_given_i >= tau and lift_mat[j, i] >= min_lift:
                        G.add_edge(q_ids[i], q_ids[j], weight=float(p_i_given_j), lift=float(lift_ij), phi=float(phi_ij), type="mutual")
                        G.add_edge(q_ids[j], q_ids[i], weight=float(p_j_given_i), lift=float(lift_mat[j, i]), phi=float(phi_ij), type="mutual")
                    # If directional implication with sufficient asymmetry
                    elif (p_i_given_j - p_j_given_i) >= asymmetry_delta:
                        G.add_edge(q_ids[i], q_ids[j], weight=float(p_i_given_j), lift=float(lift_ij), phi=float(phi_ij), type="prerequisite")

        # Extract Strongly Connected Components (SCCs) using user's algorithm from scc.py
        adj_dict: Dict[str, List[str]] = {q: list(G.successors(q)) for q in q_ids}
        if user_find_sccs is not None:
            scc_components = user_find_sccs(adj_dict)
        else:
            scc_components = list(nx.strongly_connected_components(G))

        # Sort components by average question index for consistent exam layout ordering
        scc_components.sort(key=lambda s: min(q_ids.index(q) for q in s))

        # Build SCC metadata
        scc_map: Dict[str, str] = {} # question_id -> scc_id
        scc_list: List[MicroSkillSCC] = []

        for idx, comp in enumerate(scc_components):
            scc_id = f"SCC_{idx+1}"
            comp_questions = sorted(list(comp), key=lambda q: q_ids.index(q))
            for q in comp_questions:
                scc_map[q] = scc_id

            # Check if user provided meaningful topic tags
            tags = [dataset.topic_tags.get(q) for q in comp_questions if dataset.topic_tags.get(q) and dataset.topic_tags.get(q) != "General"]
            user_tag = max(set(tags), key=tags.count) if tags else None
            sub_scores = dataset.response_matrix[comp_questions].values
            mean_mastery = float(sub_scores.mean())
            mean_difficulty = 1.0 - mean_mastery

            summary_title = f"{user_tag} ({', '.join(comp_questions)})" if user_tag else f"Pending_Tier_Label ({', '.join(comp_questions)})"

            scc_list.append(MicroSkillSCC(
                scc_id=scc_id,
                questions=comp_questions,
                topic_summary=summary_title,
                difficulty_mean=mean_difficulty,
                mastery_rate=mean_mastery
            ))

        # Build condensed DAG of SCCs
        condensed_dag = nx.DiGraph()
        for scc in scc_list:
            condensed_dag.add_node(scc.scc_id, label=scc.topic_summary, questions=scc.questions)

        for u, v in G.edges():
            scc_u = scc_map[u]
            scc_v = scc_map[v]
            if scc_u != scc_v:
                condensed_dag.add_edge(scc_u, scc_v)

        # Transitive reduction to get clean prerequisite backbone without redundant bypasses
        if nx.is_directed_acyclic_graph(condensed_dag):
            clean_dag = nx.transitive_reduction(condensed_dag)
            # Reattach node attributes
            for n in condensed_dag.nodes:
                clean_dag.add_node(n, **condensed_dag.nodes[n])
            condensed_dag = clean_dag
            # Deterministic pedagogical ordering: by topological generation depth, then mastery rate
            generations = list(nx.topological_generations(condensed_dag))
            scc_mastery_dict = {s.scc_id: s.mastery_rate for s in scc_list}
            topological_order = []

            # Assign DAG tiers & auto-label untagged topics
            for tier_idx, gen in enumerate(generations):
                sorted_gen = sorted(gen, key=lambda s_id: (-scc_mastery_dict.get(s_id, 0.0), s_id))
                topological_order.extend(sorted_gen)
                for s_id in gen:
                    scc_obj = next(s for s in scc_list if s.scc_id == s_id)
                    scc_obj.dag_tier = tier_idx + 1
                    if "Pending_Tier_Label" in scc_obj.topic_summary:
                        auto_label, auto_misc = SCCTopicAutoLabeler.infer_heuristic_label(
                            scc_obj.scc_id, scc_obj.questions, scc_obj.mastery_rate, scc_obj.dag_tier
                        )
                        scc_obj.topic_summary = auto_label
                        scc_obj.inferred_misconception = auto_misc
                        condensed_dag.nodes[scc_obj.scc_id]["label"] = auto_label
        else:
            # Fallback if any residual cycles remain
            topological_order = [s.scc_id for s in scc_list]

        # Generate Mermaid flowchart diagram
        mermaid_diagram = cls.render_mermaid(scc_list, condensed_dag)

        return ImplicationGraphResult(
            tau=tau,
            implication_matrix=prob_df,
            raw_graph=G,
            scc_list=scc_list,
            condensed_dag=condensed_dag,
            topological_order=topological_order,
            mermaid_diagram=mermaid_diagram
        )

    @staticmethod
    def render_mermaid(scc_list: List[MicroSkillSCC], condensed_dag: nx.DiGraph) -> str:
        """Renders the condensed SCC prerequisite DAG as a Mermaid flowchart."""
        mermaid_lines = ["flowchart TD"]
        for scc in scc_list:
            label = f'"{scc.scc_id}: {scc.topic_summary}\\n(Mastery: {scc.mastery_rate*100:.1f}%)"'
            mermaid_lines.append(f"    {scc.scc_id}[{label}]")

        for u, v in condensed_dag.edges():
            mermaid_lines.append(f"    {u} --> {v}")

        return "\n".join(mermaid_lines)


# ============================================================================
# 4. PSYCHOMETRICS & STUDENT CLUSTERING (ARCHETYPING TEST-TAKERS)
# ============================================================================

@dataclass
class StudentProfile:
    student_id: str
    total_score: int
    accuracy: float
    theta_ability: float
    scc_masteries: Dict[str, float] # scc_id -> mastery fraction
    distractor_count: int
    cluster_id: int
    cluster_name: str


class PsychometricsAndClusteringEngine:
    """
    Computes Rasch IRT ability parameters (theta), SCC mastery scores, and clusters
    students into actionable learning cohorts/archetypes.
    """

    @staticmethod
    def estimate_rasch_theta(response_matrix: pd.DataFrame) -> pd.Series:
        """
        Estimates Item Response Theory (1-PL / Rasch Model) ability parameters theta
        for each student using bounded log-odds transformation.
        """
        raw_scores = response_matrix.sum(axis=1).values
        M = response_matrix.shape[1]
        # Smooth boundaries to avoid infinite log-odds
        p_adj = (raw_scores + 0.5) / (M + 1.0)
        theta = np.log(p_adj / (1.0 - p_adj))
        return pd.Series(theta, index=response_matrix.index, name="theta")

    @classmethod
    def profile_and_cluster_students(
        cls,
        dataset: ExamDataset,
        graph_result: ImplicationGraphResult,
        n_clusters: int = 4,
        random_state: int = 42
    ) -> Tuple[List[StudentProfile], pd.DataFrame, Dict[int, str]]:
        """
        Maps students into feature space: [theta, SCC_1_mastery, ..., SCC_k_mastery, distractor_error_rate]
        and clusters into interpretable archetypes.
        """
        thetas = cls.estimate_rasch_theta(dataset.response_matrix)
        scc_features = pd.DataFrame(index=dataset.student_ids)

        for scc in graph_result.scc_list:
            scc_cols = dataset.response_matrix[scc.questions]
            scc_features[scc.scc_id] = scc_cols.mean(axis=1)

        # Distractor rate
        total_questions = len(dataset.question_ids)
        correct_counts = dataset.response_matrix.sum(axis=1)
        error_counts = total_questions - correct_counts
        distractor_rate = error_counts / total_questions

        # Combined feature matrix for clustering
        feature_df = scc_features.copy()
        feature_df["theta_norm"] = (thetas - thetas.mean()) / (thetas.std() + 1e-6)
        feature_df["error_rate"] = distractor_rate

        # K-Means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(feature_df)
        feature_df["cluster"] = cluster_labels

        # Label cluster archetypes based on centroid characteristics
        cluster_names = {}
        for c in range(n_clusters):
            c_mask = (cluster_labels == c)
            mean_theta = thetas[c_mask].mean()
            mean_acc = correct_counts[c_mask].mean() / total_questions
            scc_means = scc_features[c_mask].mean()

            # Inspect profile
            if mean_acc >= 0.82:
                name = "High Mastery / Advanced Cohort"
            elif mean_acc <= 0.38:
                name = "Foundational Deficit / At-Risk Cohort"
            else:
                # Differentiate based on earliest unmastered SCC
                earliest_low = None
                for scc_id in graph_result.topological_order:
                    if scc_means.get(scc_id, 1.0) < 0.55:
                        earliest_low = scc_id
                        break
                if earliest_low:
                    scc_meta = next(s for s in graph_result.scc_list if s.scc_id == earliest_low)
                    name = f"Mid-Tier (Bottleneck: {scc_meta.topic_summary.split('(')[0].strip()})"
                else:
                    name = "Moderate Proficiency / Systematic Distractor Vulnerable"
            cluster_names[c] = name

        # Assemble profiles
        profiles: List[StudentProfile] = []
        for s_id in dataset.student_ids:
            score = int(correct_counts[s_id])
            acc = float(score / total_questions)
            th = float(thetas[s_id])
            scc_dict = {scc_id: float(scc_features.loc[s_id, scc_id]) for scc_id in scc_features.columns}
            c_id = int(cluster_labels[dataset.student_ids.index(s_id)])

            profiles.append(StudentProfile(
                student_id=s_id,
                total_score=score,
                accuracy=acc,
                theta_ability=th,
                scc_masteries=scc_dict,
                distractor_count=int(error_counts[s_id]),
                cluster_id=c_id,
                cluster_name=cluster_names[c_id]
            ))

        return profiles, feature_df, cluster_names


# ============================================================================
# 5. COLLABORATIVE FILTERING & PERSONALIZED NEXT-STEP RECOMMENDATIONS
# ============================================================================

@dataclass
class RecommendationStep:
    priority: int
    target_scc: str
    target_skill_name: str
    rationale: str
    focus_questions: List[str]
    identified_distractor_misconceptions: List[str]


@dataclass
class StudentStudyPlan:
    student_id: str
    cluster_archetype: str
    estimated_ability: float
    recommended_path: List[RecommendationStep]


class RecommendationEngine:
    """
    Applies Collaborative Filtering (User-Based & Matrix Factorization)
    constrained by the DAG prerequisite hierarchy to prescribe the exact
    next concepts and remediation steps for each student.
    """

    def __init__(
        self,
        dataset: ExamDataset,
        graph_result: ImplicationGraphResult,
        distractor_rules: List[AssociationRule],
        profiles: List[StudentProfile],
        scc_metadata: Optional[Dict[str, Dict[str, Any]]] = None
    ):
        self.dataset = dataset
        self.graph = graph_result
        self.distractor_rules = distractor_rules
        self.profiles = {p.student_id: p for p in profiles}
        self.scc_metadata = scc_metadata or {}

        # Build deficiency matrix: 1 if student missed the question, 0 if correct
        self.deficiency_matrix = (1 - dataset.response_matrix).astype(float)

        # Compute cosine similarity between students based on deficiency patterns
        self.student_similarity = pd.DataFrame(
            cosine_similarity(self.deficiency_matrix.values),
            index=dataset.student_ids,
            columns=dataset.student_ids
        )

    def generate_study_plan(self, student_id: str, max_steps: int = 3) -> StudentStudyPlan:
        student = self.profiles[student_id]
        resp = self.dataset.response_matrix.loc[student_id]
        choices = self.dataset.choice_matrix.loc[student_id]

        recommendations: List[RecommendationStep] = []
        priority = 1

        # Evaluate SCCs in DAG topological prerequisite order
        for scc_id in self.graph.topological_order:
            scc_meta = next(s for s in self.graph.scc_list if s.scc_id == scc_id)
            mastery = student.scc_masteries.get(scc_id, 1.0)

            # If student has not mastered this SCC (< 0.70)
            if mastery < 0.70:
                missed_in_scc = [q for q in scc_meta.questions if resp[q] == 0]

                # Identify specific distractor traps this student fell into
                misconceptions_found = []
                for q in missed_in_scc:
                    opt = choices[q]
                    corr = self.dataset.answer_key[q]
                    item_str = f"{q}_Opt_{opt}"
                    # Match with mined rules
                    matching_rules = [
                        r for r in self.distractor_rules
                        if item_str in r.antecedent or item_str in r.consequent
                    ]
                    if matching_rules:
                        top_rule = matching_rules[0]
                        misconceptions_found.append(
                            f"Chosen Distractor '{opt}' on {q} (Matches Rule Lift: {top_rule.lift:.2f})"
                        )
                    else:
                        misconceptions_found.append(f"Missed {q} (Selected '{opt}', Correct '{corr}')")

                # Collaborative Filtering: Find nearest peer students who also struggled here
                sim_peers = self.student_similarity[student_id].sort_values(ascending=False).iloc[1:11].index
                peer_success_rates = self.dataset.response_matrix.loc[sim_peers, missed_in_scc].mean()
                most_resolvable_q = peer_success_rates.sort_values(ascending=False).index.tolist()

                # Build rationale including LLM guidance if available
                llm_meta = self.scc_metadata.get(scc_id, {})
                remed_guide = llm_meta.get("remediation_guidance")
                rationale = (
                    f"Prerequisite Micro-Skill: {scc_meta.topic_summary}. "
                    f"Current mastery is {mastery*100:.0f}%. "
                    f"Addressing this unlocks downstream concepts in the Exam DAG."
                )
                if remed_guide:
                    rationale += f" Next Step: {remed_guide}"

                recommendations.append(RecommendationStep(
                    priority=priority,
                    target_scc=scc_id,
                    target_skill_name=scc_meta.topic_summary,
                    rationale=rationale,
                    focus_questions=most_resolvable_q if most_resolvable_q else missed_in_scc,
                    identified_distractor_misconceptions=misconceptions_found
                ))
                priority += 1

                if priority > max_steps:
                    break

        if not recommendations:
            recommendations.append(RecommendationStep(
                priority=1,
                target_scc="All_Mastered",
                target_skill_name="Full Curriculum Mastery",
                rationale="The student demonstrated high proficiency across all examined SCC micro-skills.",
                focus_questions=[],
                identified_distractor_misconceptions=[]
            ))

        return StudentStudyPlan(
            student_id=student_id,
            cluster_archetype=student.cluster_name,
            estimated_ability=student.theta_ability,
            recommended_path=recommendations
        )

    def generate_all_study_plans(self) -> Dict[str, Dict[str, Any]]:
        """
        Creates a complete dictionary mapping every student_id to their
        individualized recommended study topics, diagnosed misconceptions,
        and targeted practice questions.
        """
        all_plans: Dict[str, Dict[str, Any]] = {}
        for s_id in self.dataset.student_ids:
            plan = self.generate_study_plan(s_id)
            all_plans[s_id] = {
                "student_id": plan.student_id,
                "cluster_archetype": plan.cluster_archetype,
                "estimated_ability": plan.estimated_ability,
                "study_path": [
                    {
                        "step": step.priority,
                        "scc_id": step.target_scc,
                        "topic_title": step.target_skill_name,
                        "rationale": step.rationale,
                        "focus_questions": step.focus_questions,
                        "diagnosed_misconceptions": step.identified_distractor_misconceptions
                    }
                    for step in plan.recommended_path
                ]
            }
        return all_plans


# ============================================================================
# 6. PIPELINE ORCHESTRATOR & DIAGNOSTIC REPORT GENERATOR
# ============================================================================

class ExamDiagnosticPipeline:
    """Orchestrates the entire end-to-end exam analysis pipeline."""

    def __init__(self, dataset: ExamDataset):
        self.dataset = dataset
        self.graph_result: Optional[ImplicationGraphResult] = None
        self.question_mastery_rules: List[AssociationRule] = []
        self.question_error_rules: List[AssociationRule] = []
        self.distractor_rules: List[AssociationRule] = []
        self.student_profiles: List[StudentProfile] = []
        self.cluster_names: Dict[int, str] = {}
        self.scc_titles: Dict[str, str] = {}
        self.scc_metadata: Dict[str, Dict[str, Any]] = {}
        self.recommender: Optional[RecommendationEngine] = None

    def run(
        self,
        tau: Optional[float] = None,
        min_rule_support: float = 0.05,
        min_rule_confidence: float = 0.50,
        n_clusters: int = 4,
        use_llm_labeling: bool = False,
        llm_api_key: Optional[str] = None,
        llm_provider: str = "auto"
    ) -> "ExamDiagnosticPipeline":
        print("▶ Running Implication Graph & SCC Detection (Knowledge Space Theory)...")
        self.graph_result = ImplicationGraphEngine.build_implication_graph(self.dataset, tau=tau)
        print(f"  ✓ Calibrated Tau: {self.graph_result.tau:.2f}")
        print(f"  ✓ Discovered {len(self.graph_result.scc_list)} Strongly Connected Components (Micro-Skills)")

        print("▶ Mining Question-Level & Distractor Misconception Association Rules...")
        self.question_mastery_rules = AssociationRuleEngine.mine_question_rules(
            self.dataset, mode="mastery", min_support=min_rule_support, min_confidence=min_rule_confidence
        )
        self.question_error_rules = AssociationRuleEngine.mine_question_rules(
            self.dataset, mode="error", min_support=min_rule_support, min_confidence=min_rule_confidence
        )
        self.distractor_rules = AssociationRuleEngine.mine_distractor_misconceptions(
            self.dataset, min_support=min_rule_support, min_confidence=min_rule_confidence
        )
        print(f"  ✓ Discovered {len(self.question_mastery_rules)} Question Co-Mastery Rules")
        print(f"  ✓ Discovered {len(self.question_error_rules)} Question Co-Error Rules")
        print(f"  ✓ Discovered {len(self.distractor_rules)} Distractor Misconception Rules")

        if use_llm_labeling:
            print("▶ Synthesizing LLM Topic Titles & Misconception Diagnoses for SCCs...")
            questions_text = dict(self.dataset.question_texts)
            for q in self.dataset.question_ids:
                if q not in questions_text:
                    questions_text[q] = {"correct": self.dataset.answer_key.get(q, "")}
                    if q in self.dataset.topic_tags:
                        questions_text[q]["topic_tag"] = self.dataset.topic_tags[q]
            self.scc_titles, self.scc_metadata = SCCTopicAutoLabeler.label_all_sccs(
                self.graph_result.scc_list,
                self.distractor_rules,
                questions_text=questions_text,
                api_key=llm_api_key,
                provider=llm_provider
            )
            self.graph_result.mermaid_diagram = ImplicationGraphEngine.render_mermaid(
                self.graph_result.scc_list,
                self.graph_result.condensed_dag,
            )
            print(f"  ✓ Generated {len(self.scc_titles)} LLM Micro-Skill Titles")

        print("▶ Performing Student IRT Ability Estimation & Archetype Clustering...")
        self.student_profiles, _, self.cluster_names = PsychometricsAndClusteringEngine.profile_and_cluster_students(
            self.dataset, self.graph_result, n_clusters=n_clusters
        )
        print(f"  ✓ Segmented {len(self.dataset.student_ids)} students into {n_clusters} Archetypes")

        print("▶ Initializing Collaborative Filtering Recommendation Engine...")
        self.recommender = RecommendationEngine(
            self.dataset,
            self.graph_result,
            self.distractor_rules,
            self.student_profiles,
            scc_metadata=self.scc_metadata
        )
        print("  ✓ Ready.")
        return self

    def get_scc_title_dictionary(self) -> Dict[str, str]:
        """Returns the dictionary mapping SCC IDs to their topic titles."""
        return {scc.scc_id: scc.topic_summary for scc in self.graph_result.scc_list}

    def get_student_recommendations_dictionary(self) -> Dict[str, Dict[str, Any]]:
        """Returns the dictionary of personalized study topic recommendations for all students."""
        if not self.recommender:
            raise RuntimeError("Pipeline must be run first.")
        return self.recommender.generate_all_study_plans()

    def build_teaching_sequence(self) -> List[Dict[str, Any]]:
        """
        Builds a prerequisite-ordered curriculum and teaching sequence across all SCCs,
        including direct prerequisites, unlocked downstream skills, total downstream impact,
        and bottleneck priority flags.
        """
        if not self.graph_result:
            raise RuntimeError("Pipeline must be run first.")

        dag = self.graph_result.condensed_dag
        scc_by_id = {s.scc_id: s for s in self.graph_result.scc_list}
        phase_labels = {
            1: "Phase 1: Foundational Prerequisites",
            2: "Phase 2: Core Building Blocks",
            3: "Phase 3: Intermediate Application",
            4: "Phase 4: Advanced Synthesis",
        }

        sequence: List[Dict[str, Any]] = []
        for idx, scc_id in enumerate(self.graph_result.topological_order, start=1):
            scc = scc_by_id.get(scc_id)
            if not scc:
                continue
            prereq_ids = list(dag.predecessors(scc_id)) if scc_id in dag else []
            unlock_ids = list(dag.successors(scc_id)) if scc_id in dag else []
            downstream_count = len(nx.descendants(dag, scc_id)) if scc_id in dag else 0

            if scc.mastery_rate < 0.70 and downstream_count >= 2:
                priority = "High-Priority Bottleneck"
            elif scc.mastery_rate < 0.70:
                priority = "Needs Reinforcement"
            else:
                priority = "Class Ready (Mastered)"

            llm_meta = self.scc_metadata.get(scc_id, {})
            remediation = llm_meta.get("remediation_guidance")
            if not remediation and scc.inferred_misconception:
                remediation = scc.inferred_misconception

            sequence.append({
                "order": idx,
                "scc_id": scc_id,
                "phase_tier": scc.dag_tier,
                "phase_label": phase_labels.get(scc.dag_tier, f"Phase {scc.dag_tier}: Advanced Extension"),
                "skill_title": scc.topic_summary,
                "questions": scc.questions,
                "mastery_rate": scc.mastery_rate,
                "difficulty": scc.difficulty_mean,
                "prerequisites": [
                    {"scc_id": pid, "skill_title": scc_by_id[pid].topic_summary}
                    for pid in prereq_ids if pid in scc_by_id
                ],
                "unlocks": [
                    {"scc_id": uid, "skill_title": scc_by_id[uid].topic_summary}
                    for uid in unlock_ids if uid in scc_by_id
                ],
                "downstream_impact": downstream_count,
                "teaching_priority": priority,
                "teaching_guidance": remediation or "Teach/verify mastery before advancing to dependent skills."
            })

        return sequence

    def generate_summary_text(self) -> str:
        if not self.graph_result or not self.recommender:
            raise RuntimeError("Pipeline must be run before generating summary.")

        lines = []
        lines.append("=" * 80)
        lines.append("  MULTIPLE-CHOICE EXAM PSYCHOMETRIC & KNOWLEDGE TRACING REPORT")
        lines.append("=" * 80)

        # Overview
        mean_acc = self.dataset.response_matrix.values.mean() * 100
        lines.append(f"Students Analyzed : {len(self.dataset.student_ids)}")
        lines.append(f"Questions in Exam : {len(self.dataset.question_ids)}")
        lines.append(f"Overall Class Mean: {mean_acc:.1f}%")
        lines.append(f"Implication Tau   : {self.graph_result.tau:.2f}")
        lines.append("")

        # 1. SCC Micro-Skills & Prerequisite DAG
        lines.append("-" * 80)
        lines.append("1. STRONGLY CONNECTED COMPONENTS (SCCs) & EXAM PREREQUISITE DAG")
        lines.append("-" * 80)
        for scc in self.graph_result.scc_list:
            lines.append(
                f"  [{scc.scc_id}] {scc.topic_summary:<35} | "
                f"Mastery: {scc.mastery_rate*100:5.1f}% | Diff: {scc.difficulty_mean:.2f}"
            )
        lines.append(f"\n  Topological Prerequisite Learning Order: {' -> '.join(self.graph_result.topological_order)}")

        # 1b. Curriculum & Teaching Order Evaluation
        teaching_seq = self.build_teaching_sequence()
        lines.append("")
        lines.append("-" * 80)
        lines.append("1B. RECOMMENDED TEACHING & LEARNING SEQUENCE (BY PREREQUISITE PHASE)")
        lines.append("-" * 80)
        current_phase = None
        for item in teaching_seq:
            if item["phase_label"] != current_phase:
                current_phase = item["phase_label"]
                lines.append(f"\n  [{current_phase}]")
            prereq_str = ", ".join(p["scc_id"] for p in item["prerequisites"]) or "None (Entry Foundation)"
            unlock_str = ", ".join(u["scc_id"] for u in item["unlocks"]) or "None (Terminal Skill)"
            lines.append(
                f"    {item['order']:2d}. {item['scc_id']} | {item['skill_title']} | "
                f"Mastery: {item['mastery_rate']*100:5.1f}% | Status: {item['teaching_priority']}"
            )
            lines.append(
                f"        Requires: {prereq_str}  -->  Unlocks: {unlock_str} "
                f"(Total downstream skills: {item['downstream_impact']})"
            )
            lines.append(f"        Teaching Focus: {item['teaching_guidance']}")

        # 2. Association Rules
        lines.append("")
        lines.append("-" * 80)
        lines.append("2. TOP DISTRACTOR MISCONCEPTION ASSOCIATION RULES")
        lines.append("-" * 80)
        if self.distractor_rules:
            for rule in self.distractor_rules[:8]:
                ante = ", ".join(rule.antecedent)
                cons = ", ".join(rule.consequent)
                lines.append(f"  {{{ante}}} => {{{cons}}}")
                lines.append(f"     Support: {rule.support:.3f} | Confidence: {rule.confidence:.2f} | Lift: {rule.lift:.2f}x")
        else:
            lines.append("  (No distractor rules met the current support/confidence threshold)")

        # 3. Question Co-Mastery Rules
        lines.append("")
        lines.append("-" * 80)
        lines.append("3. TOP QUESTION CO-MASTERY ASSOCIATION RULES")
        lines.append("-" * 80)
        if self.question_mastery_rules:
            for rule in self.question_mastery_rules[:6]:
                ante = ", ".join(rule.antecedent)
                cons = ", ".join(rule.consequent)
                lines.append(f"  {{{ante}}} => {{{cons}}}")
                lines.append(f"     Support: {rule.support:.3f} | Confidence: {rule.confidence:.2f} | Lift: {rule.lift:.2f}x")
        else:
            lines.append("  (No question co-mastery rules met the threshold)")

        # 4. Question Co-Error Rules
        lines.append("")
        lines.append("-" * 80)
        lines.append("4. TOP QUESTION CO-ERROR ASSOCIATION RULES (SHARED BLINDSPOTS)")
        lines.append("-" * 80)
        if self.question_error_rules:
            for rule in self.question_error_rules[:6]:
                ante = ", ".join(rule.antecedent)
                cons = ", ".join(rule.consequent)
                lines.append(f"  {{{ante}}} => {{{cons}}}")
                lines.append(f"     Support: {rule.support:.3f} | Confidence: {rule.confidence:.2f} | Lift: {rule.lift:.2f}x")
        else:
            lines.append("  (No question co-error rules met the threshold)")

        # 5. Student Cluster Archetypes
        lines.append("")
        lines.append("-" * 80)
        lines.append("5. STUDENT COHORT CLUSTERS & ARCHETYPES")
        lines.append("-" * 80)
        cluster_counts = pd.Series([p.cluster_id for p in self.student_profiles]).value_counts()
        for c_id, name in self.cluster_names.items():
            count = cluster_counts.get(c_id, 0)
            c_students = [p for p in self.student_profiles if p.cluster_id == c_id]
            avg_acc = np.mean([p.accuracy for p in c_students]) * 100 if c_students else 0.0
            avg_th = np.mean([p.theta_ability for p in c_students]) if c_students else 0.0
            lines.append(f"  Cluster {c_id}: {name}")
            lines.append(f"    Size: {count} students ({count/len(self.dataset.student_ids)*100:.1f}%) | Mean Score: {avg_acc:.1f}% | Ability (θ): {avg_th:+.2f}")

        # 6. Sample Personalized Recommendations
        lines.append("")
        lines.append("-" * 80)
        lines.append("6. SAMPLE INDIVIDUAL STUDENT DIAGNOSTIC & NEXT-STEP STUDY PLANS")
        lines.append("-" * 80)
        sample_students = self.dataset.student_ids[:3]
        for s_id in sample_students:
            plan = self.recommender.generate_study_plan(s_id)
            lines.append(f"  • Student: {s_id} | Archetype: {plan.cluster_archetype} | Ability (θ): {plan.estimated_ability:+.2f}")
            for step in plan.recommended_path:
                lines.append(f"     Step {step.priority}: [{step.target_scc}] {step.target_skill_name}")
                lines.append(f"       Rationale: {step.rationale}")
                if step.identified_distractor_misconceptions:
                    lines.append(f"       Misconceptions: {'; '.join(step.identified_distractor_misconceptions[:2])}")
                if step.focus_questions:
                    lines.append(f"       Target Questions: {', '.join(step.focus_questions)}")
            lines.append("")

        lines.append("=" * 80)
        return "\n".join(lines)

    def to_markdown_report(self) -> str:
        """Generates comprehensive markdown report including embedded Mermaid diagrams."""
        if not self.graph_result or not self.recommender:
            raise RuntimeError("Pipeline must be run before generating report.")

        md = []
        md.append("# Multiple-Choice Exam Psychometric & Knowledge Tracing Analysis")
        md.append("")
        md.append("## Executive Summary")
        md.append(f"- **Students Evaluated**: {len(self.dataset.student_ids)}")
        md.append(f"- **Exam Questions**: {len(self.dataset.question_ids)}")
        md.append(f"- **Class Mean Accuracy**: {self.dataset.response_matrix.values.mean()*100:.1f}%")
        md.append(f"- **Calibrated Mastery Implication Threshold ($\\tau$)**: `{self.graph_result.tau:.2f}`")
        md.append(f"- **Identified Strongly Connected Micro-Skills**: `{len(self.graph_result.scc_list)}`")
        md.append("")

        md.append("## 1. Exam Concept DAG (Knowledge Space Prerequisite Chain)")
        md.append("Mutually implying questions form **Strongly Connected Components (SCCs)**.")
        md.append("Condensing these SCCs reveals the strict prerequisite hierarchy of the exam:")
        md.append("")
        md.append("```mermaid")
        md.append(self.graph_result.mermaid_diagram)
        md.append("```")
        md.append("")

        md.append("### Micro-Skill SCC Breakdown")
        md.append("| SCC ID | Questions | Concept Topic | Class Mastery | Item Difficulty |")
        md.append("| :--- | :--- | :--- | :---: | :---: |")
        for scc in self.graph_result.scc_list:
            q_list = ", ".join(scc.questions)
            md.append(f"| **{scc.scc_id}** | `{q_list}` | {scc.topic_summary} | {scc.mastery_rate*100:.1f}% | {scc.difficulty_mean:.2f} |")
        md.append("")

        md.append("### Recommended Teaching & Learning Sequence")
        md.append("Concepts are ordered so foundational prerequisites are mastered before dependent skills:")
        md.append("")
        md.append("| Order | Phase | Skill | Mastery | Prerequisites | Unlocks | Priority |")
        md.append("| :---: | :--- | :--- | :---: | :--- | :--- | :--- |")
        for item in self.build_teaching_sequence():
            prereqs = ", ".join(f"`{p['scc_id']}`" for p in item["prerequisites"]) or "*None (Foundation)*"
            unlocks = ", ".join(f"`{u['scc_id']}`" for u in item["unlocks"]) or "*Terminal*"
            md.append(
                f"| {item['order']} | {item['phase_label']} | **{item['scc_id']}**: {item['skill_title']} | "
                f"{item['mastery_rate']*100:.1f}% | {prereqs} | {unlocks} | {item['teaching_priority']} |"
            )
        md.append("")

        md.append("## 2. Distractor-Level Misconception Association Rules")
        md.append("Mining distractor co-occurrences isolates root mental misconceptions across questions:")
        md.append("")
        md.append("| Antecedent Distractor(s) | Consequent Distractor | Support | Confidence | Lift |")
        md.append("| :--- | :--- | :---: | :---: | :---: |")
        for r in self.distractor_rules[:10]:
            ante = ", ".join(f"`{a}`" for a in r.antecedent)
            cons = ", ".join(f"`{c}`" for c in r.consequent)
            md.append(f"| {ante} | {cons} | {r.support:.3f} | {r.confidence*100:.1f}% | **{r.lift:.2f}x** |")
        md.append("")

        md.append("## 3. Question Co-Mastery Association Rules")
        md.append("| Antecedent Question(s) Correct | Consequent Question Correct | Support | Confidence | Lift |")
        md.append("| :--- | :--- | :---: | :---: | :---: |")
        for r in self.question_mastery_rules[:8]:
            ante = ", ".join(f"`{a}`" for a in r.antecedent)
            cons = ", ".join(f"`{c}`" for c in r.consequent)
            md.append(f"| {ante} | {cons} | {r.support:.3f} | {r.confidence*100:.1f}% | **{r.lift:.2f}x** |")
        md.append("")

        md.append("## 4. Question Co-Error Association Rules (Shared Pitfalls)")
        md.append("| Antecedent Question(s) Missed | Consequent Question Missed | Support | Confidence | Lift |")
        md.append("| :--- | :--- | :---: | :---: | :---: |")
        for r in self.question_error_rules[:8]:
            ante = ", ".join(f"`{a}`" for a in r.antecedent)
            cons = ", ".join(f"`{c}`" for c in r.consequent)
            md.append(f"| {ante} | {cons} | {r.support:.3f} | {r.confidence*100:.1f}% | **{r.lift:.2f}x** |")
        md.append("")

        md.append("## 5. Student Cohort Archetypes")
        md.append("| Cluster | Archetype Name | Student Count | Cohort % | Mean Score | IRT Latent Ability ($\\theta$) |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        cluster_counts = pd.Series([p.cluster_id for p in self.student_profiles]).value_counts()
        for c_id, name in self.cluster_names.items():
            count = cluster_counts.get(c_id, 0)
            c_students = [p for p in self.student_profiles if p.cluster_id == c_id]
            avg_acc = np.mean([p.accuracy for p in c_students]) * 100 if c_students else 0.0
            avg_th = np.mean([p.theta_ability for p in c_students]) if c_students else 0.0
            pct = count / len(self.dataset.student_ids) * 100
            md.append(f"| {c_id} | **{name}** | {count} | {pct:.1f}% | {avg_acc:.1f}% | `{avg_th:+.2f}` |")
        md.append("")

        md.append("## 6. Sample Collaborative Filtering Study Plans")
        for s_id in self.dataset.student_ids[:3]:
            plan = self.recommender.generate_study_plan(s_id)
            md.append(f"### Student `{s_id}` ({plan.cluster_archetype})")
            md.append(f"- **Estimated Ability ($\\theta$)**: `{plan.estimated_ability:+.2f}`")
            for step in plan.recommended_path:
                md.append(f"1. **Step {step.priority}**: Focus on `{step.target_scc}` ({step.target_skill_name})")
                md.append(f"   - *Rationale*: {step.rationale}")
                if step.focus_questions:
                    md.append(f"   - *Recommended Focus Items*: {', '.join(f'`{q}`' for q in step.focus_questions)}")
                if step.identified_distractor_misconceptions:
                    md.append(f"   - *Diagnosed Misconceptions*: {', '.join(step.identified_distractor_misconceptions)}")
            md.append("")

        return "\n".join(md)

    def compute_item_analysis(self) -> List[Dict[str, Any]]:
        """Computes per-question distractor distribution, pass rate, and point-biserial correlation."""
        if not self.graph_result:
            return []
        q_to_scc: Dict[str, MicroSkillSCC] = {}
        for scc in self.graph_result.scc_list:
            for q in scc.questions:
                q_to_scc[q] = scc

        total_scores = self.dataset.response_matrix.sum(axis=1).values.astype(float)
        n_students = max(len(self.dataset.student_ids), 1)
        items: List[Dict[str, Any]] = []

        for q in self.dataset.question_ids:
            resp_col = self.dataset.response_matrix[q].values.astype(float)
            correct_rate = float(resp_col.mean()) if len(resp_col) else 0.0

            # Point-biserial correlation with total score
            pb_corr = 0.0
            if np.std(resp_col) > 0 and np.std(total_scores) > 0:
                pb_corr = float(np.corrcoef(resp_col, total_scores)[0, 1])

            choices = self.dataset.choice_matrix[q].fillna("BLANK").astype(str).tolist()
            counts: Dict[str, int] = {}
            for ch in choices:
                counts[ch] = counts.get(ch, 0) + 1
            option_dist = {
                opt: round(cnt / n_students, 4)
                for opt, cnt in sorted(counts.items())
            }

            scc = q_to_scc.get(q)
            q_info = self.dataset.question_texts.get(q, {})
            items.append({
                "question_id": q,
                "correct_option": self.dataset.answer_key.get(q, ""),
                "question_text": q_info.get("text", ""),
                "scc_id": scc.scc_id if scc else "",
                "skill_title": scc.topic_summary if scc else "",
                "correct_rate": round(correct_rate, 4),
                "point_biserial": round(pb_corr, 4),
                "option_distribution": option_dist,
            })
        return items

    def to_dict(self) -> Dict[str, Any]:
        """Serializes complete diagnostic results to JSON-compatible dictionary."""
        if not self.graph_result or not self.recommender:
            raise RuntimeError("Pipeline must be run before serializing.")

        return {
            "meta": {
                "num_students": len(self.dataset.student_ids),
                "num_questions": len(self.dataset.question_ids),
                "mean_accuracy": float(self.dataset.response_matrix.values.mean()),
                "tau": float(self.graph_result.tau)
            },
            "scc_micro_skills": [
                {
                    "scc_id": scc.scc_id,
                    "questions": scc.questions,
                    "topic_summary": scc.topic_summary,
                    "mastery_rate": scc.mastery_rate,
                    "difficulty": scc.difficulty_mean,
                    "dag_tier": scc.dag_tier,
                    "inferred_misconception": scc.inferred_misconception
                }
                for scc in self.graph_result.scc_list
            ],
            "scc_titles": self.get_scc_title_dictionary(),
            "item_analysis": self.compute_item_analysis(),
            "student_recommendations": self.get_student_recommendations_dictionary() if self.recommender else {},
            "student_metrics": {
                p.student_id: {
                    "display_name": generate_student_name(p.student_id),
                    "total_score": int(p.total_score),
                    "accuracy": float(p.accuracy),
                    "theta_ability": float(p.theta_ability),
                    "cluster_id": int(p.cluster_id),
                    "cluster_name": p.cluster_name,
                    "scc_masteries": {k: round(float(v), 4) for k, v in p.scc_masteries.items()},
                }
                for p in self.student_profiles
            },
            "prerequisite_dag_edges": list(self.graph_result.condensed_dag.edges()),
            "topological_order": self.graph_result.topological_order,
            "teaching_sequence": self.build_teaching_sequence(),
            "distractor_rules": [
                {
                    "antecedent": list(r.antecedent),
                    "consequent": list(r.consequent),
                    "support": r.support,
                    "confidence": r.confidence,
                    "lift": r.lift
                }
                for r in self.distractor_rules[:20]
            ],
            "question_mastery_rules": [
                {
                    "antecedent": list(r.antecedent),
                    "consequent": list(r.consequent),
                    "support": r.support,
                    "confidence": r.confidence,
                    "lift": r.lift
                }
                for r in self.question_mastery_rules[:20]
            ],
            "question_error_rules": [
                {
                    "antecedent": list(r.antecedent),
                    "consequent": list(r.consequent),
                    "support": r.support,
                    "confidence": r.confidence,
                    "lift": r.lift
                }
                for r in self.question_error_rules[:20]
            ],
            "clusters": {
                str(c_id): {
                    "name": name,
                    "count": int(sum(1 for p in self.student_profiles if p.cluster_id == c_id))
                }
                for c_id, name in self.cluster_names.items()
            }
        }


# ============================================================================
# 7. ANONYMOUS NAME GENERATOR & PERSISTENT EXAM WEB SERVER
# ============================================================================

_FIRST_NAMES = [
    "Maya", "Liam", "Sofia", "Noah", "Avery", "Ethan", "Chloe", "Lucas",
    "Zoe", "Mason", "Aria", "Logan", "Nora", "Caleb", "Elena", "Owen",
    "Hannah", "Julian", "Layla", "Isaac", "Grace", "Leo", "Ruby", "Ezra",
    "Claire", "Nathan", "Stella", "Adrian", "Hazel", "Eli", "Violet", "Miles",
    "Audrey", "Theo", "Lucy", "Wyatt", "Savannah", "Henry", "Naomi", "Jack"
]
_LAST_NAMES = [
    "Lin", "Patel", "Rivera", "Kim", "Brooks", "Chen", "Foster", "Garcia",
    "Hayes", "Jensen", "Keller", "Lopez", "Morgan", "Nguyen", "Ortiz", "parker",
    "Quinn", "Reed", "Santos", "Taylor", "Upton", "Vance", "Walsh", "Xu",
    "Young", "Zimmerman", "Alvarez", "Bennett", "Carter", "Diaz", "Ellis", "Flores",
    "Grant", "Howard", "Ibarra", "James", "Knight", "Lawson", "Mitchell", "Nelson"
]


def generate_student_name(student_id: str) -> str:
    """Returns the canonical student identifier."""
    return str(student_id).strip()


class ExamStore:
    """Manages saved exams and cross-exam student progress under exams/."""

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.exams_dir = os.path.join(base_dir, "exams")
        os.makedirs(self.exams_dir, exist_ok=True)
        self._seed_default_exam()

    def _seed_default_exam(self) -> None:
        if os.listdir(self.exams_dir):
            return
        default_json = os.path.join(self.base_dir, "diagnostic_report.json")
        if not os.path.exists(default_json):
            return
        try:
            with open(default_json, "r") as f:
                report = json.load(f)
            exam_dir = os.path.join(self.exams_dir, "sample_exam")
            os.makedirs(exam_dir, exist_ok=True)
            self._ensure_student_metrics(report)
            meta = {
                "id": "sample_exam",
                "name": "Sample Diagnostic Exam",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "num_students": report.get("meta", {}).get("num_students", 0),
                "num_questions": report.get("meta", {}).get("num_questions", 0),
                "mean_accuracy": report.get("meta", {}).get("mean_accuracy", 0.0),
                "tau": report.get("meta", {}).get("tau", 0.0),
            }
            with open(os.path.join(exam_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            with open(os.path.join(exam_dir, "diagnostic_report.json"), "w") as f:
                json.dump(report, f, indent=2)
        except Exception:
            pass

    @staticmethod
    def _ensure_student_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
        metrics = report.get("student_metrics") or {}
        recs = report.get("student_recommendations") or {}
        if not metrics and recs:
            for sid, rec in recs.items():
                metrics[sid] = {
                    "display_name": generate_student_name(sid),
                    "total_score": None,
                    "accuracy": None,
                    "theta_ability": float(rec.get("estimated_ability", 0.0)),
                    "cluster_id": None,
                    "cluster_name": rec.get("cluster_archetype", ""),
                }
            report["student_metrics"] = metrics
        else:
            for sid, m in metrics.items():
                if not m.get("display_name"):
                    m["display_name"] = generate_student_name(sid)
        return report

    def list_exams(self) -> List[Dict[str, Any]]:
        os.makedirs(self.exams_dir, exist_ok=True)
        exams = []
        for entry in os.listdir(self.exams_dir):
            meta_path = os.path.join(self.exams_dir, entry, "meta.json")
            if os.path.isfile(meta_path):
                with open(meta_path, "r") as f:
                    exams.append(json.load(f))
        exams.sort(key=lambda x: x.get("created_at", ""))
        return exams

    def get_exam_report(self, exam_id: str) -> Optional[Dict[str, Any]]:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", exam_id)
        report_path = os.path.join(self.exams_dir, safe_id, "diagnostic_report.json")
        if not os.path.isfile(report_path):
            return None
        with open(report_path, "r") as f:
            report = json.load(f)
        return self._ensure_student_metrics(report)

    def delete_exam(self, exam_id: str) -> bool:
        import shutil
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", exam_id)
        if not safe_id:
            return False
        exam_dir = os.path.join(self.exams_dir, safe_id)
        if not os.path.isdir(exam_dir):
            return False
        shutil.rmtree(exam_dir)
        return True

    def create_exam(
        self,
        name: str,
        responses_csv: str,
        answer_key_csv: str = "",
        use_llm: bool = False,
        source_format: str = "standard",
        llm_api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "exam"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        exam_id = f"{slug}_{stamp}"
        exam_dir = os.path.join(self.exams_dir, exam_id)
        os.makedirs(exam_dir, exist_ok=True)

        resp_path = os.path.join(exam_dir, "responses.csv")
        key_path = os.path.join(exam_dir, "answer_key.csv")
        with open(resp_path, "w", encoding="utf-8") as f:
            f.write(responses_csv)
        has_key = bool(answer_key_csv and answer_key_csv.strip())
        if has_key:
            with open(key_path, "w", encoding="utf-8") as f:
                f.write(answer_key_csv)

        fmt = (source_format or "standard").lower()
        if fmt == "canvas":
            dataset = ExamDataLoader.load_from_canvas_csv(resp_path, key_path if has_key else None)
        elif fmt == "gradescope":
            dataset = ExamDataLoader.load_from_gradescope_csv(resp_path, key_path if has_key else None)
        elif fmt in ("eedi", "ednet"):
            dataset = ExamDataLoader.load_from_eedi_or_ednet(resp_path, format_type=fmt)
        else:
            if not has_key:
                raise ValueError("Standard format requires both responses.csv and answer_key.csv.")
            dataset = ExamDataLoader.load_from_csv(resp_path, key_path)

        pipeline = ExamDiagnosticPipeline(dataset).run(use_llm_labeling=use_llm, llm_api_key=llm_api_key)
        report = self._ensure_student_metrics(pipeline.to_dict())

        meta = {
            "id": exam_id,
            "name": name.strip() or exam_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_students": report["meta"]["num_students"],
            "num_questions": report["meta"]["num_questions"],
            "mean_accuracy": report["meta"]["mean_accuracy"],
            "tau": report["meta"]["tau"],
        }
        with open(os.path.join(exam_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        with open(os.path.join(exam_dir, "diagnostic_report.json"), "w") as f:
            json.dump(report, f, indent=2)

        return {"exam": meta, "report": report}

    def get_overall_student_progress(self) -> Dict[str, Any]:
        exams = self.list_exams()
        students: Dict[str, Dict[str, Any]] = {}

        for exam in exams:
            report = self.get_exam_report(exam["id"])
            if not report:
                continue
            metrics = report.get("student_metrics") or {}
            recs = report.get("student_recommendations") or {}
            scc_titles = report.get("scc_titles") or {}
            all_sids = set(metrics.keys()) | set(recs.keys())

            for sid in all_sids:
                m = metrics.get(sid, {})
                rec = recs.get(sid, {})
                display_name = m.get("display_name") or generate_student_name(sid)
                acc = m.get("accuracy")
                theta = m.get("theta_ability", rec.get("estimated_ability", 0.0))
                archetype = m.get("cluster_name") or rec.get("cluster_archetype", "")
                scc_mast = m.get("scc_masteries") or {}
                if sid not in students:
                    students[sid] = {
                        "student_id": sid,
                        "display_name": display_name,
                        "history": [],
                        "skill_history": [],
                    }
                students[sid]["history"].append({
                    "exam_id": exam["id"],
                    "exam_name": exam["name"],
                    "created_at": exam.get("created_at", ""),
                    "accuracy": acc,
                    "theta_ability": theta,
                    "archetype": archetype,
                    "study_steps_count": len(rec.get("study_path", [])),
                })
                if scc_mast:
                    students[sid]["skill_history"].append({
                        "exam_id": exam["id"],
                        "exam_name": exam["name"],
                        "skills": [
                            {
                                "scc_id": scc_id,
                                "skill_title": scc_titles.get(scc_id, scc_id),
                                "mastery": val,
                            }
                            for scc_id, val in scc_mast.items()
                        ],
                    })

        for s in students.values():
            hist = s["history"]
            accs = [h["accuracy"] for h in hist if h["accuracy"] is not None]
            thetas = [h["theta_ability"] for h in hist if h["theta_ability"] is not None]
            s["exams_taken"] = len(hist)
            s["avg_accuracy"] = sum(accs) / len(accs) if accs else None
            s["latest_accuracy"] = accs[-1] if accs else None
            s["accuracy_delta"] = (accs[-1] - accs[0]) if len(accs) >= 2 else None
            s["avg_theta"] = sum(thetas) / len(thetas) if thetas else 0.0
            s["latest_theta"] = thetas[-1] if thetas else 0.0

        return {"students": students, "exam_count": len(exams)}


def serve_dashboard(port: int = 8080) -> None:
    import http.server
    import socketserver

    base_dir = os.path.dirname(os.path.abspath(__file__))
    store = ExamStore(base_dir)

    class DashboardHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=base_dir, **kwargs)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/exams":
                return self._send_json({"exams": store.list_exams()})
            if path.startswith("/api/exams/"):
                exam_id = path[len("/api/exams/"):].strip("/")
                report = store.get_exam_report(exam_id)
                if report is None:
                    return self._send_json({"error": "Exam not found"}, status=404)
                return self._send_json(report)
            if path == "/api/students":
                return self._send_json(store.get_overall_student_progress())
            return super().do_GET()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/exams":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw)
                    name = body.get("name", "Uploaded Exam")
                    responses_csv = body.get("responses_csv", "")
                    answer_key_csv = body.get("answer_key_csv", "")
                    use_llm = bool(body.get("use_llm", False))
                    source_format = body.get("source_format", "standard")
                    llm_api_key = (body.get("llm_api_key") or "").strip() or None
                    if not responses_csv.strip():
                        return self._send_json({"error": "Response CSV is required."}, status=400)
                    if source_format == "standard" and not answer_key_csv.strip():
                        return self._send_json({"error": "Both responses.csv and answer_key.csv are required for standard format."}, status=400)
                    result = store.create_exam(name, responses_csv, answer_key_csv, use_llm=use_llm, source_format=source_format, llm_api_key=llm_api_key)
                    return self._send_json(result, status=201)
                except Exception as e:
                    return self._send_json({"error": str(e)}, status=500)
            return self._send_json({"error": "Not found"}, status=404)

        def do_DELETE(self):
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/exams/"):
                exam_id = path[len("/api/exams/"):].strip("/")
                if store.delete_exam(exam_id):
                    return self._send_json({"deleted": exam_id})
                return self._send_json({"error": "Exam not found"}, status=404)
            return self._send_json({"error": "Not found"}, status=404)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), DashboardHandler) as httpd:
        print(f"Serving Exam Dashboard at http://127.0.0.1:{port}/dashboard.html")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


# ============================================================================
# 8. COMMAND-LINE INTERFACE
# ============================================================================

_FIRST_NAMES = [
    "Maya", "Liam", "Sofia", "Noah", "Avery", "Ethan", "Chloe", "Lucas",
    "Zoe", "Mason", "Aria", "Logan", "Nora", "Caleb", "Elena", "Owen",
    "Hannah", "Julian", "Layla", "Isaac", "Grace", "Leo", "Ruby", "Ezra",
    "Claire", "Nathan", "Stella", "Adrian", "Hazel", "Eli", "Violet", "Miles",
    "Audrey", "Theo", "Lucy", "Wyatt", "Savannah", "Henry", "Naomi", "Jack"
]
_LAST_NAMES = [
    "Lin", "Patel", "Rivera", "Kim", "Brooks", "Chen", "Foster", "Garcia",
    "Hayes", "Jensen", "Keller", "Lopez", "Morgan", "Nguyen", "Ortiz", "parker",
    "Quinn", "Reed", "Santos", "Taylor", "Upton", "Vance", "Walsh", "Xu",
    "Young", "Zimmerman", "Alvarez", "Bennett", "Carter", "Diaz", "Ellis", "Flores",
    "Grant", "Howard", "Ibarra", "James", "Knight", "Lawson", "Mitchell", "Nelson"
]


def generate_student_name(student_id: str) -> str:
    """Returns the canonical student identifier."""
    return str(student_id).strip()


class ExamStore:
    """Manages saved exams and cross-exam student progress under exams/."""

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.exams_dir = os.path.join(base_dir, "exams")
        os.makedirs(self.exams_dir, exist_ok=True)
        self._seed_default_exam()

    def _seed_default_exam(self) -> None:
        if os.listdir(self.exams_dir):
            return
        default_json = os.path.join(self.base_dir, "diagnostic_report.json")
        if not os.path.exists(default_json):
            return
        try:
            with open(default_json, "r") as f:
                report = json.load(f)
            exam_dir = os.path.join(self.exams_dir, "sample_exam")
            os.makedirs(exam_dir, exist_ok=True)
            self._ensure_student_metrics(report)
            meta = {
                "id": "sample_exam",
                "name": "Sample Diagnostic Exam",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "num_students": report.get("meta", {}).get("num_students", 0),
                "num_questions": report.get("meta", {}).get("num_questions", 0),
                "mean_accuracy": report.get("meta", {}).get("mean_accuracy", 0.0),
                "tau": report.get("meta", {}).get("tau", 0.0),
            }
            with open(os.path.join(exam_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            with open(os.path.join(exam_dir, "diagnostic_report.json"), "w") as f:
                json.dump(report, f, indent=2)
        except Exception:
            pass

    @staticmethod
    def _ensure_student_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
        metrics = report.get("student_metrics") or {}
        recs = report.get("student_recommendations") or {}
        if not metrics and recs:
            for sid, rec in recs.items():
                metrics[sid] = {
                    "display_name": generate_student_name(sid),
                    "total_score": None,
                    "accuracy": None,
                    "theta_ability": float(rec.get("estimated_ability", 0.0)),
                    "cluster_id": None,
                    "cluster_name": rec.get("cluster_archetype", ""),
                }
            report["student_metrics"] = metrics
        else:
            for sid, m in metrics.items():
                if not m.get("display_name"):
                    m["display_name"] = generate_student_name(sid)
        return report

    def list_exams(self) -> List[Dict[str, Any]]:
        os.makedirs(self.exams_dir, exist_ok=True)
        exams = []
        for entry in os.listdir(self.exams_dir):
            meta_path = os.path.join(self.exams_dir, entry, "meta.json")
            if os.path.isfile(meta_path):
                with open(meta_path, "r") as f:
                    exams.append(json.load(f))
        exams.sort(key=lambda x: x.get("created_at", ""))
        return exams

    def get_exam_report(self, exam_id: str) -> Optional[Dict[str, Any]]:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", exam_id)
        report_path = os.path.join(self.exams_dir, safe_id, "diagnostic_report.json")
        if not os.path.isfile(report_path):
            return None
        with open(report_path, "r") as f:
            report = json.load(f)
        return self._ensure_student_metrics(report)

    def delete_exam(self, exam_id: str) -> bool:
        import shutil
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", exam_id)
        if not safe_id:
            return False
        exam_dir = os.path.join(self.exams_dir, safe_id)
        if not os.path.isdir(exam_dir):
            return False
        shutil.rmtree(exam_dir)
        return True

    def create_exam(
        self,
        name: str,
        responses_csv: str,
        answer_key_csv: str = "",
        use_llm: bool = False,
        source_format: str = "standard",
        llm_api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "exam"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        exam_id = f"{slug}_{stamp}"
        exam_dir = os.path.join(self.exams_dir, exam_id)
        os.makedirs(exam_dir, exist_ok=True)

        resp_path = os.path.join(exam_dir, "responses.csv")
        key_path = os.path.join(exam_dir, "answer_key.csv")
        with open(resp_path, "w", encoding="utf-8") as f:
            f.write(responses_csv)
        has_key = bool(answer_key_csv and answer_key_csv.strip())
        if has_key:
            with open(key_path, "w", encoding="utf-8") as f:
                f.write(answer_key_csv)

        fmt = (source_format or "standard").lower()
        if fmt == "canvas":
            dataset = ExamDataLoader.load_from_canvas_csv(resp_path, key_path if has_key else None)
        elif fmt == "gradescope":
            dataset = ExamDataLoader.load_from_gradescope_csv(resp_path, key_path if has_key else None)
        elif fmt in ("eedi", "ednet"):
            dataset = ExamDataLoader.load_from_eedi_or_ednet(resp_path, format_type=fmt)
        else:
            if not has_key:
                raise ValueError("Standard format requires both responses.csv and answer_key.csv.")
            dataset = ExamDataLoader.load_from_csv(resp_path, key_path)

        pipeline = ExamDiagnosticPipeline(dataset).run(use_llm_labeling=use_llm, llm_api_key=llm_api_key)
        report = self._ensure_student_metrics(pipeline.to_dict())

        meta = {
            "id": exam_id,
            "name": name.strip() or exam_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_students": report["meta"]["num_students"],
            "num_questions": report["meta"]["num_questions"],
            "mean_accuracy": report["meta"]["mean_accuracy"],
            "tau": report["meta"]["tau"],
        }
        with open(os.path.join(exam_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        with open(os.path.join(exam_dir, "diagnostic_report.json"), "w") as f:
            json.dump(report, f, indent=2)

        return {"exam": meta, "report": report}

    def get_overall_student_progress(self) -> Dict[str, Any]:
        exams = self.list_exams()
        students: Dict[str, Dict[str, Any]] = {}

        for exam in exams:
            report = self.get_exam_report(exam["id"])
            if not report:
                continue
            metrics = report.get("student_metrics") or {}
            recs = report.get("student_recommendations") or {}
            scc_titles = report.get("scc_titles") or {}
            all_sids = set(metrics.keys()) | set(recs.keys())

            for sid in all_sids:
                m = metrics.get(sid, {})
                rec = recs.get(sid, {})
                display_name = m.get("display_name") or generate_student_name(sid)
                acc = m.get("accuracy")
                theta = m.get("theta_ability", rec.get("estimated_ability", 0.0))
                archetype = m.get("cluster_name") or rec.get("cluster_archetype", "")
                scc_mast = m.get("scc_masteries") or {}
                if sid not in students:
                    students[sid] = {
                        "student_id": sid,
                        "display_name": display_name,
                        "history": [],
                        "skill_history": [],
                    }
                students[sid]["history"].append({
                    "exam_id": exam["id"],
                    "exam_name": exam["name"],
                    "created_at": exam.get("created_at", ""),
                    "accuracy": acc,
                    "theta_ability": theta,
                    "archetype": archetype,
                    "study_steps_count": len(rec.get("study_path", [])),
                })
                if scc_mast:
                    students[sid]["skill_history"].append({
                        "exam_id": exam["id"],
                        "exam_name": exam["name"],
                        "skills": [
                            {
                                "scc_id": scc_id,
                                "skill_title": scc_titles.get(scc_id, scc_id),
                                "mastery": val,
                            }
                            for scc_id, val in scc_mast.items()
                        ],
                    })

        for s in students.values():
            hist = s["history"]
            accs = [h["accuracy"] for h in hist if h["accuracy"] is not None]
            thetas = [h["theta_ability"] for h in hist if h["theta_ability"] is not None]
            s["exams_taken"] = len(hist)
            s["avg_accuracy"] = sum(accs) / len(accs) if accs else None
            s["latest_accuracy"] = accs[-1] if accs else None
            s["accuracy_delta"] = (accs[-1] - accs[0]) if len(accs) >= 2 else None
            s["avg_theta"] = sum(thetas) / len(thetas) if thetas else 0.0
            s["latest_theta"] = thetas[-1] if thetas else 0.0

        return {"students": students, "exam_count": len(exams)}


def serve_dashboard(port: int = 8080) -> None:
    import http.server
    import socketserver

    base_dir = os.path.dirname(os.path.abspath(__file__))
    store = ExamStore(base_dir)

    class DashboardHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=base_dir, **kwargs)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/exams":
                return self._send_json({"exams": store.list_exams()})
            if path.startswith("/api/exams/"):
                exam_id = path[len("/api/exams/"):].strip("/")
                report = store.get_exam_report(exam_id)
                if report is None:
                    return self._send_json({"error": "Exam not found"}, status=404)
                return self._send_json(report)
            if path == "/api/students":
                return self._send_json(store.get_overall_student_progress())
            return super().do_GET()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/exams":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw)
                    name = body.get("name", "Uploaded Exam")
                    responses_csv = body.get("responses_csv", "")
                    answer_key_csv = body.get("answer_key_csv", "")
                    use_llm = bool(body.get("use_llm", False))
                    source_format = body.get("source_format", "standard")
                    llm_api_key = (body.get("llm_api_key") or "").strip() or None
                    if not responses_csv.strip():
                        return self._send_json({"error": "Response CSV is required."}, status=400)
                    if source_format == "standard" and not answer_key_csv.strip():
                        return self._send_json({"error": "Both responses.csv and answer_key.csv are required for standard format."}, status=400)
                    result = store.create_exam(name, responses_csv, answer_key_csv, use_llm=use_llm, source_format=source_format, llm_api_key=llm_api_key)
                    return self._send_json(result, status=201)
                except Exception as e:
                    return self._send_json({"error": str(e)}, status=500)
            return self._send_json({"error": "Not found"}, status=404)

        def do_DELETE(self):
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/exams/"):
                exam_id = path[len("/api/exams/"):].strip("/")
                if store.delete_exam(exam_id):
                    return self._send_json({"deleted": exam_id})
                return self._send_json({"error": "Exam not found"}, status=404)
            return self._send_json({"error": "Not found"}, status=404)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), DashboardHandler) as httpd:
        print(f"Serving Exam Dashboard at http://127.0.0.1:{port}/dashboard.html")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


# ============================================================================
# 8. COMMAND-LINE INTERFACE
# ============================================================================

def export_synthetic_sample(output_dir: str = ".") -> Tuple[str, str]:
    """Generates sample responses.csv and answer_key.csv files for demonstration."""
    os.makedirs(output_dir, exist_ok=True)
    dataset, _ = ExamDataLoader.generate_synthetic_exam()

    # Reconstruct raw responses table
    records = []
    for s in dataset.student_ids:
        for q in dataset.question_ids:
            records.append({
                "student_id": s,
                "question_id": q,
                "selected_option": dataset.choice_matrix.loc[s, q]
            })
    resp_df = pd.DataFrame(records)
    resp_path = os.path.join(output_dir, "sample_responses.csv")
    resp_df.to_csv(resp_path, index=False)

    key_records = []
    for q in dataset.question_ids:
        key_records.append({
            "question_id": q,
            "correct_option": dataset.answer_key[q],
            "topic_tag": dataset.topic_tags.get(q, "General")
        })
    key_df = pd.DataFrame(key_records)
    key_path = os.path.join(output_dir, "sample_answer_key.csv")
    key_df.to_csv(key_path, index=False)

    return resp_path, key_path


def main():
    parser = argparse.ArgumentParser(
        description="Multiple-Choice Exam Psychometric & Knowledge Tracing Pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run full pipeline on synthetic benchmark exam")
    demo_parser.add_argument("--students", type=int, default=350, help="Number of students")
    demo_parser.add_argument("--questions", type=int, default=24, help="Number of questions")
    demo_parser.add_argument("--output-md", type=str, default="diagnostic_report.md", help="Output Markdown report path")
    demo_parser.add_argument("--output-json", type=str, default="diagnostic_report.json", help="Output JSON report path")
    demo_parser.add_argument("--output-recommendations", type=str, default="student_recommendations.json", help="Output path for student recommendations dictionary")
    demo_parser.add_argument("--llm-label", action="store_true", help="Execute LLM / semantic synthesis to label SCC topics")
    demo_parser.add_argument("--export-csv", action="store_true", help="Export synthetic CSV files")

    # Analyze custom exam command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze responses CSV (standard, canvas, gradescope, eedi, ednet)")
    analyze_parser.add_argument("--responses", type=str, required=True, help="Path to responses/export CSV")
    analyze_parser.add_argument("--key", type=str, default=None, help="Path to answer_key.csv (optional for canvas/gradescope/eedi/ednet)")
    analyze_parser.add_argument("--format", type=str, default="standard", choices=["standard", "canvas", "gradescope", "eedi", "ednet"], help="Input CSV format")
    analyze_parser.add_argument("--tau", type=float, default=None, help="Implication threshold (default: auto-tuned)")
    analyze_parser.add_argument("--output-md", type=str, default="diagnostic_report.md", help="Output Markdown report path")
    analyze_parser.add_argument("--output-json", type=str, default="diagnostic_report.json", help="Output JSON report path")
    analyze_parser.add_argument("--output-recommendations", type=str, default="student_recommendations.json", help="Output path for student recommendations dictionary")
    analyze_parser.add_argument("--llm-label", action="store_true", help="Execute LLM / semantic synthesis to label SCC topics")

    # Benchmark real-world dataset command
    bench_parser = subparsers.add_parser("benchmark", help="Run pipeline on a real-world psychometric benchmark (e.g. lsat6, eedi, ednet)")
    bench_parser.add_argument("--dataset", type=str, default="lsat6", choices=["lsat6", "eedi", "ednet"], help="Benchmark dataset")
    bench_parser.add_argument("--csv", type=str, default=None, help="Path to CSV for eedi or ednet benchmark")
    bench_parser.add_argument("--llm-label", action="store_true", help="Execute LLM / semantic synthesis to label SCC topics")
    bench_parser.add_argument("--output-json", type=str, default="benchmark_report.json", help="Output JSON report path")

    # Serve web dashboard command
    serve_parser = subparsers.add_parser("serve", help="Start a local web server to view dashboard.html")
    serve_parser.add_argument("--port", type=int, default=8080, help="Port to serve on (default: 8080)")

    args = parser.parse_args()

    if args.command == "demo" or args.command is None:
        print("======================================================================")
        print("  GENERATING SYNTHETIC BENCHMARK MULTIPLE-CHOICE EXAM DATASET")
        print("======================================================================")
        students = getattr(args, "students", 350)
        questions = getattr(args, "questions", 24)
        dataset, meta = ExamDataLoader.generate_synthetic_exam(num_students=students, num_questions=questions)
        print(f"Generated {students} student response sheets for {questions} questions.")
        print(f"Planted Misconceptions: {meta['planted_misconceptions']}")

        if getattr(args, "export_csv", False):
            resp_p, key_p = export_synthetic_sample(".")
            print(f"Exported sample CSVs to: {resp_p}, {key_p}")

        use_llm = getattr(args, "llm_label", False)
        pipeline = ExamDiagnosticPipeline(dataset).run(use_llm_labeling=use_llm, llm_api_key=llm_api_key)
        print("\n" + pipeline.generate_summary_text())

        out_md = getattr(args, "output_md", "diagnostic_report.md")
        with open(out_md, "w") as f:
            f.write(pipeline.to_markdown_report())
        print(f"\n[✓] Diagnostic Markdown report with Mermaid DAG written to: {out_md}")

        out_json = getattr(args, "output_json", "diagnostic_report.json")
        with open(out_json, "w") as f:
            json.dump(pipeline.to_dict(), f, indent=2)
        print(f"[✓] Diagnostic JSON data written to: {out_json}")

        out_rec = getattr(args, "output_recommendations", "student_recommendations.json")
        rec_dict = pipeline.get_student_recommendations_dictionary()
        with open(out_rec, "w") as f:
            json.dump(rec_dict, f, indent=2)
        print(f"[✓] Individual student study recommendations ({len(rec_dict)} students) written to: {out_rec}")

        print("\n[✓] Extracted SCC Title Dictionary:")
        for scc_id, title in pipeline.get_scc_title_dictionary().items():
            print(f"    '{scc_id}': '{title}'")

    elif args.command == "analyze":
        fmt = getattr(args, "format", "standard")
        print(f"Loading exam responses ({fmt} format) from: {args.responses}")
        if fmt == "canvas":
            dataset = ExamDataLoader.load_from_canvas_csv(args.responses, args.key)
        elif fmt == "gradescope":
            dataset = ExamDataLoader.load_from_gradescope_csv(args.responses, args.key)
        elif fmt in ("eedi", "ednet"):
            dataset = ExamDataLoader.load_from_eedi_or_ednet(args.responses, format_type=fmt)
        else:
            if not args.key:
                raise ValueError("--key is required for standard CSV format.")
            dataset = ExamDataLoader.load_from_csv(args.responses, args.key)
        use_llm = getattr(args, "llm_label", False)
        pipeline = ExamDiagnosticPipeline(dataset).run(tau=args.tau, use_llm_labeling=use_llm)
        print("\n" + pipeline.generate_summary_text())

        with open(args.output_md, "w") as f:
            f.write(pipeline.to_markdown_report())
        print(f"\n[✓] Diagnostic Markdown report written to: {args.output_md}")

        if hasattr(args, "output_json") and args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(pipeline.to_dict(), f, indent=2)
            print(f"[✓] Diagnostic JSON data written to: {args.output_json}")

        out_rec = getattr(args, "output_recommendations", "student_recommendations.json")
        rec_dict = pipeline.get_student_recommendations_dictionary()
        with open(out_rec, "w") as f:
            json.dump(rec_dict, f, indent=2)
        print(f"[✓] Individual student study recommendations ({len(rec_dict)} students) written to: {out_rec}")

    elif args.command == "benchmark":
        ds_name = args.dataset
        print(f"Running real-world psychometric benchmark: {ds_name.upper()}")
        if ds_name == "lsat6":
            dataset = ExamDataLoader.load_lsat6_benchmark()
        else:
            if not args.csv:
                raise ValueError(f"--csv is required for {ds_name} benchmark.")
            dataset = ExamDataLoader.load_from_eedi_or_ednet(args.csv, format_type=ds_name)
        pipeline = ExamDiagnosticPipeline(dataset).run(use_llm_labeling=getattr(args, "llm_label", False))
        print("\n" + pipeline.generate_summary_text())
        if args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(pipeline.to_dict(), f, indent=2)
            print(f"[✓] Benchmark JSON report written to: {args.output_json}")

    elif args.command == "serve":
        port = getattr(args, "port", 8080)
        serve_dashboard(port=port)


if __name__ == "__main__":
    main()
