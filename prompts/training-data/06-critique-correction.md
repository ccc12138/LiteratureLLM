# Critique and correction path

Create an explicitly labeled flawed candidate and a corrected response that addresses the named error. The flawed response is never the desired SFT target. For a DPO pair, both responses must answer the same prompt and be comparable in scope. The chosen response should be better for a stated, reviewable reason.

Useful error types include unsupported factual claims, missing evidence, overconfident motive inference, timeline conflict, inconsistent character knowledge, logical contradiction, unnatural dialogue, repetition, and instruction failure. Keep the error label and preference rationale in metadata. Do not train the flawed answer as accepted output.
