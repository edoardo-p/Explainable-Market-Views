from enum import Enum

import numpy as np


class Relation(Enum):
    EQUAL = "="
    MIN = ">"
    MAX = "<"


Constraint = tuple[list[int], Relation, float]


class Constraints:
    def __init__(self, num_assets):
        self.num_assets = num_assets
        self.constraints_list: list[Constraint] = []

    def add_constraint(self, indices: list[int], relation: str, threshold: float):
        if relation == "=":
            rel = Relation.EQUAL
        elif relation == ">":
            rel = Relation.MIN
        elif relation == "<":
            rel = Relation.MAX
        else:
            raise ValueError(f"Invalid relation type: {relation}")

        self.constraints_list.append((indices, rel, threshold))

    def generate_constraint_matrix(self) -> np.ndarray:
        def create_row(indices, selector):
            row = np.zeros(self.num_assets)
            row[indices] = selector
            return row

        rows = []
        for indices, relation, _ in self.constraints_list:
            if relation == Relation.EQUAL:
                rows.append(create_row(indices, -1))
                rows.append(create_row(indices, 1))
            elif relation == Relation.MIN:
                rows.append(create_row(indices, -1))
            elif relation == Relation.MAX:
                rows.append(create_row(indices, 1))

        return np.array(rows, dtype=np.float32)

    def generate_background_thresholds(self) -> np.ndarray:
        thresholds = []
        for _, relation, _ in self.constraints_list:
            if relation == Relation.EQUAL:
                thresholds.append(0.0)
                thresholds.append(1.0)
            if relation == Relation.MIN:
                thresholds.append(0.0)
            if relation == Relation.MAX:
                thresholds.append(1.0)
        return np.array(thresholds, dtype=np.float32)

    def get_thresholds(self) -> np.ndarray:
        thresholds = []
        for _, relation, threshold in self.constraints_list:
            if relation == Relation.EQUAL:
                thresholds.append(-threshold)
                thresholds.append(threshold)
            if relation == Relation.MIN:
                thresholds.append(-threshold)
            if relation == Relation.MAX:
                thresholds.append(threshold)
        return np.array(thresholds, dtype=np.float32)

    def clear(self):
        self.constraints_list.clear()
