# Comprehension and reasoning path

Choose one task that the supplied evidence can answer, such as comprehension, causal analysis, prediction, character perspective, decision reasoning, counterfactual reasoning, emotion recognition, critique, or synthesis. Do not generate a Cartesian product of all task labels.

Mark the input as `closed_book` or `context_conditioned`. In a closed-book task, omit source text from the model-visible prompt while retaining source lineage in metadata. In a context-conditioned task, include only the excerpt required to test reading and reasoning. Preserve ambiguity and request evidence limits when the supplied information supports several explanations.
