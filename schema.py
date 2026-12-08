"""Controlled vocabulary and validation for extracted assertions (design spec v0.1)."""
from typing import List, Literal
from pydantic import BaseModel, model_validator

Predicate = Literal["LEVEL_CHANGE_IN", "MODULATED_BY", "SECRETED_BY", "ASSOCIATED_WITH_OUTCOME"]
Polarity = Literal["increased", "decreased", "no_change", "positive", "negative", "none"]
Comparator = Literal["healthy_controls", "other_disease_controls", "disease_phase_comparison",
                     "pre_vs_post_treatment", "other", "not_reported"]
SampleMatrix = Literal["CSF", "serum", "plasma", "other", "not_reported"]
AssayPlatform = Literal["ELISA", "multiplex", "SIMOA", "other", "not_reported"]
DiseasePhase = Literal["relapse", "remission", "acute", "progressive", "stable", "not_reported"]

# predicate -> (allowed subject types, allowed object types, allowed polarities)
RULES = {
    "LEVEL_CHANGE_IN": ({"Cytokine", "Biomarker"}, {"Disease"}, {"increased", "decreased", "no_change"}),
    "MODULATED_BY": ({"Cytokine", "Biomarker"}, {"Treatment"}, {"increased", "decreased", "no_change"}),
    "SECRETED_BY": ({"Cytokine"}, {"CellType"}, {"none"}),
    "ASSOCIATED_WITH_OUTCOME": ({"Cytokine", "Biomarker"}, {"Disease"}, {"positive", "negative", "none"}),
}

class Assertion(BaseModel):
    subject: str
    subject_type: Literal["Cytokine", "Biomarker"]
    predicate: Predicate
    object: str
    object_type: Literal["Disease", "Treatment", "CellType"]
    polarity: Polarity
    comparator: Comparator = "not_reported"
    sample_matrix: SampleMatrix = "not_reported"
    assay_platform: AssayPlatform = "not_reported"
    disease_phase: DiseasePhase = "not_reported"
    disease_subtype: str = "not_reported"
    evidence_sentence: str

    @model_validator(mode="after")
    def _consistent(self):
        subj, obj, pol = RULES[self.predicate]
        if self.subject_type not in subj: raise ValueError(f"{self.predicate}: bad subject_type")
        if self.object_type not in obj: raise ValueError(f"{self.predicate}: bad object_type")
        if self.polarity not in pol: raise ValueError(f"{self.predicate}: bad polarity {self.polarity}")
        return self

class Extraction(BaseModel):
    assertions: List[Assertion]
