from llm_guard.input_scanners import InvisibleText, PromptInjection, TokenLimit
from llm_guard.output_scanners import Regex, Sensitive, Toxicity

output_scanners = [
    Sensitive(redact=True, use_onnx=True),
    Regex(patterns=[r"sk-[a-zA-Z0-9]{32,}"], is_blocked=True),
    Toxicity(threshold=0.7, use_onnx=True),
]


input_scanners = [
    TokenLimit(limit=4096),
    InvisibleText(),  # Strips hidden Unicode characters
    PromptInjection(threshold=0.5, use_onnx=True),
]
